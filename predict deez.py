#!/usr/bin/env python3
# predict_deez_full.py
# Full, single-file CVAE + surrogate + encoder-proposal pipeline for toric data.
# Drop in and run. Back up your DB before running.

import os
import sys
import time
import json
import math
import random
import hashlib
import sqlite3
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# ---------------- CONFIG ----------------
DB_PATH = "toric_data.db"
SOURCE_TABLE = "toric_runs"
GENERATED_TABLE = "generated_candidates"
RUN_STATE_TABLE = "run_state"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

SIG_FIGS = 10
USE_FLOAT64 = False
DTYPE = torch.float64 if USE_FLOAT64 else torch.float32
NP_DTYPE = np.float64 if USE_FLOAT64 else np.float32

MAX_KAHLER = 6
MAX_KAPPA_DIAG = 6
MORI_STATS = True

LATENT_DIM = 20
HIDDEN_DIM = 256

BETA_START = 0.0
BETA_END = 1.0
BETA_WARMUP_EPOCHS = 8

EPOCHS_INITIAL = 12
EPOCHS_PER_RETRAIN = 4
BATCH_SIZE = 512
NUM_WORKERS = max(0, (os.cpu_count() or 2) - 1)
LR = 1e-3
CLIP_NORM = 1.0
ALPHA_OVERSAMPLE = 4.0

NUM_GENERATE_SURR = 50000
SURR_PREFILTER = 2000
SURR_OPTIMIZE = 500
DECODE_TOP_K = 200
SURR_TRAIN_SAMPLES = 8000
SURR_HIDDEN = 128
SURR_EPOCHS = 40
SURR_BATCH = 256
SURR_LR = 1e-3
Z_TEMP_SURR = 1.2
Z_OPT_STEPS = 12
Z_OPT_LR = 0.08

TOP_K_PER_ITER = 20
DESIRED_SCORE = 1.0

RETRAIN_ITERS = 200
RETRAIN_EVERY = 5
REAL_BUFFER = 2000
TOP_GEN_FOR_RETRAIN = 500
SAVE_EVERY = 5
MIN_IMPROVE_MARGIN = 0.02

PROPOSAL_NUM_SEEDS = 200
PROPOSAL_SAMPLES_PER_SEED = 25
PROPOSAL_NOISE_SCALE = 0.35
GUIDANCE_SCALE = 3.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
TRY_TORCH_COMPILE = False  # keep False to avoid torchinductor errors on macOS

SEED = 999
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ---------------- utils ----------------
def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def fmt_sig(x: float) -> str:
    if math.isfinite(x):
        return f"{float(x):.{SIG_FIGS}g}"
    return str(x)

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()

def sqlite_wal(conn: sqlite3.Connection):
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA wal_autocheckpoint=1000")
    except Exception:
        pass

# ---------------- DB ----------------
def ensure_tables(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute(f"""
    CREATE TABLE IF NOT EXISTS {SOURCE_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_index INTEGER,
        seed_used INTEGER,
        raw_json TEXT,
        formatted_json TEXT,
        score REAL,
        is_generated INTEGER DEFAULT 0,
        gen_score REAL DEFAULT NULL
    )""")
    cur.execute(f"""
    CREATE TABLE IF NOT EXISTS {GENERATED_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_ts REAL,
        source_seed TEXT,
        generated_json TEXT,
        formatted_json TEXT,
        score REAL,
        gen_hash TEXT UNIQUE
    )""")
    cur.execute(f"""
    CREATE TABLE IF NOT EXISTS {RUN_STATE_TABLE} (
        k TEXT PRIMARY KEY,
        v TEXT
    )""")
    conn.commit()
    sqlite_wal(conn)

def set_run_state(conn: sqlite3.Connection, key: str, value: str):
    cur = conn.cursor()
    cur.execute(f"INSERT OR REPLACE INTO {RUN_STATE_TABLE} (k, v) VALUES (?, ?)", (key, str(value)))
    conn.commit()

def get_run_state(conn: sqlite3.Connection, key: str) -> Optional[str]:
    cur = conn.cursor()
    cur.execute(f"SELECT v FROM {RUN_STATE_TABLE} WHERE k = ?", (key,))
    row = cur.fetchone()
    return row[0] if row else None

def next_run_index(conn: sqlite3.Connection) -> int:
    cur = conn.cursor()
    cur.execute(f"SELECT MAX(run_index) FROM {SOURCE_TABLE}")
    r = cur.fetchone()
    if r is None or r[0] is None:
        return 1
    return int(r[0]) + 1

# ---------------- data vectorize ----------------
def vectorize_run(raw: Dict[str,Any]) -> np.ndarray:
    sp0 = 0.0; sp1 = 0.0
    if "seed_pair" in raw and isinstance(raw["seed_pair"], (list,tuple)):
        try:
            sp0 = float(raw["seed_pair"][0]); sp1 = float(raw["seed_pair"][1])
        except Exception:
            sp0 = 0.0; sp1 = 0.0
    kah = []
    if "kahler_moduli" in raw and isinstance(raw["kahler_moduli"], dict):
        keys = sorted(list(raw["kahler_moduli"].keys()))
        if all(k.startswith("t") for k in keys):
            keys = sorted(keys, key=lambda s: int(s[1:]) if s[1:].isdigit() else s)
        for k in keys:
            try:
                kah.append(float(raw["kahler_moduli"][k]))
            except Exception:
                try:
                    kah.append(float(str(raw["kahler_moduli"][k])))
                except Exception:
                    kah.append(0.0)
    if len(kah) < MAX_KAHLER:
        kah += [0.0] * (MAX_KAHLER - len(kah))
    else:
        kah = kah[:MAX_KAHLER]
    c2 = []
    if "c2J" in raw and isinstance(raw["c2J"], (list,tuple)):
        for v in raw["c2J"]:
            try:
                c2.append(float(v))
            except Exception:
                c2.append(0.0)
    if len(c2) < MAX_KAHLER:
        c2 += [0.0] * (MAX_KAHLER - len(c2))
    else:
        c2 = c2[:MAX_KAHLER]
    kappa_diag = []
    if "kappa" in raw and isinstance(raw["kappa"], (list,tuple)):
        n_k = len(raw["kappa"])
        for i in range(min(n_k, MAX_KAPPA_DIAG)):
            try:
                kappa_diag.append(float(raw["kappa"][i][i][i]))
            except Exception:
                kappa_diag.append(0.0)
    if len(kappa_diag) < MAX_KAPPA_DIAG:
        kappa_diag += [0.0] * (MAX_KAPPA_DIAG - len(kappa_diag))
    else:
        kappa_diag = kappa_diag[:MAX_KAPPA_DIAG]
    mori_stats = [0.0,0.0,0.0,0.0]
    if MORI_STATS and "mori" in raw and isinstance(raw["mori"], (list,tuple)):
        try:
            mori_arr = np.array(raw["mori"], dtype=float).flatten()
            if mori_arr.size > 0:
                mori_stats = [float(mori_arr.mean()), float(mori_arr.std()), float(mori_arr.min()), float(mori_arr.max())]
        except Exception:
            mori_stats = [0.0,0.0,0.0,0.0]
    vec = np.concatenate([
        np.array([sp0, sp1], dtype=NP_DTYPE),
        np.array(kah, dtype=NP_DTYPE),
        np.array(c2, dtype=NP_DTYPE),
        np.array(kappa_diag, dtype=NP_DTYPE),
        np.array(mori_stats, dtype=NP_DTYPE)
    ]).astype(NP_DTYPE)
    return vec

def load_source_dataset(conn: sqlite3.Connection) -> Tuple[np.ndarray, np.ndarray, List[Dict[str,Any]]]:
    cur = conn.cursor()
    cur.execute(f"SELECT raw_json, score FROM {SOURCE_TABLE} WHERE raw_json IS NOT NULL")
    rows = cur.fetchall()
    vecs = []; conds = []; raws = []
    for raw_json, score in rows:
        try:
            raw = json.loads(raw_json)
        except Exception:
            raw = {}
        v = vectorize_run(raw)
        vecs.append(v)
        conds.append([float(score) if score is not None else 0.0])
        raws.append(raw)
    if not vecs:
        return np.empty((0,)), np.empty((0,)), []
    X = np.stack(vecs).astype(NP_DTYPE)
    C = np.stack(conds).astype(NP_DTYPE)
    return X, C, raws

# ---------------- CVAE model ----------------
class CVAE(nn.Module):
    def __init__(self, x_dim: int, cond_dim: int=1, hidden_dim: int=HIDDEN_DIM, z_dim: int=LATENT_DIM):
        super().__init__()
        enc_in = x_dim + cond_dim
        h1 = hidden_dim
        h2 = max(16, hidden_dim // 2)
        self.encoder = nn.Sequential(nn.Linear(enc_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.fc_mu = nn.Linear(h2, z_dim)
        self.fc_logvar = nn.Linear(h2, z_dim)
        dec_in = z_dim + cond_dim
        self.decoder = nn.Sequential(nn.Linear(dec_in, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, x_dim))

    def encode(self, x, c):
        xin = torch.cat([x, c], dim=1)
        h = self.encoder(xin)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        zin = torch.cat([z, c], dim=1)
        return self.decoder(zin)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z, c)
        return x_recon, mu, logvar

# ---------------- training utils ----------------
def get_beta(epoch: int, total_epochs: int) -> float:
    if total_epochs <= 0:
        return float(BETA_END)
    if epoch < BETA_WARMUP_EPOCHS:
        return float(BETA_START + (BETA_END - BETA_START) * (epoch / max(1, BETA_WARMUP_EPOCHS)))
    return float(BETA_END)

def make_weighted_loader(X: np.ndarray, C: np.ndarray, batch_size: int, num_workers: int = 0):
    scores = C.flatten()
    mean_s = max(1e-6, float(scores.mean()))
    weights = 1.0 + ALPHA_OVERSAMPLE * (scores / mean_s)
    weights = np.clip(weights, 0.1, 100.0)
    sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(weights), replacement=True)
    tensor_x = torch.from_numpy(X).to(dtype=DTYPE)
    tensor_c = torch.from_numpy(C).to(dtype=DTYPE)
    ds = TensorDataset(tensor_x, tensor_c)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(DEVICE.type=="cuda"))
    return loader

def train_cvae(model: nn.Module, X: np.ndarray, C: np.ndarray, epochs: int, batch_size: int, lr: float, device: torch.device,
               X_val: Optional[np.ndarray]=None, C_val: Optional[np.ndarray]=None, resume_optimizer_state: Optional[Dict[str,Any]]=None,
               clip_norm: float = 1.0, lr_reduce_patience: int = 3, lr_factor: float = 0.5, early_stop_patience: int = 8):
    model = model.to(device).to(dtype=DTYPE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    if resume_optimizer_state is not None:
        try:
            optimizer.load_state_dict(resume_optimizer_state)
        except Exception:
            pass
    loader = make_weighted_loader(X, C, batch_size, NUM_WORKERS)
    val_loader = None
    if X_val is not None and C_val is not None and len(X_val) > 0:
        val_dataset = TensorDataset(torch.from_numpy(X_val).to(dtype=DTYPE), torch.from_numpy(C_val).to(dtype=DTYPE))
        val_loader = DataLoader(val_dataset, batch_size=max(64, batch_size//2), shuffle=False, num_workers=0)
    scaler = torch.cuda.amp.GradScaler() if (USE_AMP and device.type == "cuda") else None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=lr_factor, patience=lr_reduce_patience)
    best_val = float("inf")
    epochs_no_improve = 0
    best_state = None
    model.train()
    for ep in range(epochs):
        total_loss = 0.0; total_recon = 0.0; total_kl = 0.0; n_samples = 0
        for xb, cb in loader:
            xb = xb.to(device); cb = cb.to(device)
            optimizer.zero_grad()
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    x_recon, mu, logvar = model(xb, cb)
                    recon_loss = nn.MSELoss(reduction="mean")(x_recon, xb)
                    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = recon_loss + get_beta(ep, epochs) * kl
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                x_recon, mu, logvar = model(xb, cb)
                recon_loss = nn.MSELoss(reduction="mean")(x_recon, xb)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + get_beta(ep, epochs) * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
            bs = xb.shape[0]
            total_loss += float(loss.item()) * bs
            total_recon += float(recon_loss.item()) * bs
            total_kl += float(kl.item()) * bs
            n_samples += bs
        train_loss = total_loss / n_samples if n_samples else 0.0
        val_loss = None
        if val_loader is not None:
            model.eval()
            v_total = 0.0; v_n = 0
            with torch.no_grad():
                for xb, cb in val_loader:
                    xb = xb.to(device); cb = cb.to(device)
                    if scaler is not None:
                        with torch.cuda.amp.autocast():
                            x_recon, mu, logvar = model(xb, cb)
                    else:
                        x_recon, mu, logvar = model(xb, cb)
                    recon_loss = nn.MSELoss(reduction="mean")(x_recon, xb)
                    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = float(recon_loss.item() + get_beta(0,1) * float(kl.item()))
                    v_total += loss * xb.shape[0]
                    v_n += xb.shape[0]
            if v_n:
                val_loss = v_total / v_n
            model.train()
        sched_val = val_loss if val_loss is not None else train_loss
        scheduler.step(sched_val)
        print(f"[{now_str()}] Epoch {ep+1}/{epochs} train_loss={train_loss:.6e}", end="")
        if val_loss is not None:
            print(f" | val_loss={val_loss:.6e}")
        else:
            print("")
        if val_loss is not None:
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                epochs_no_improve = 0
                best_state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"[{now_str()}] early stop after {ep+1} epochs")
                break
    if best_state is not None:
        try:
            model.load_state_dict(best_state["model"])
            optimizer.load_state_dict(best_state["optimizer"])
            print(f"[{now_str()}] restored best model from validation")
        except Exception:
            pass
    return model, optimizer, (best_val if best_state is not None else None)

# ---------------- decode / score ----------------
def decode_batch_and_denorm(model: nn.Module, z_batch: torch.Tensor, desired_score: float, X_mean: np.ndarray, X_std: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    n = z_batch.shape[0]
    cond = torch.full((n,1), float(desired_score), dtype=DTYPE, device=device)
    with torch.no_grad():
        if USE_AMP and device.type == "cuda":
            with torch.cuda.amp.autocast():
                x_dec = model.decode(z_batch.to(device), cond)
        else:
            x_dec = model.decode(z_batch.to(device), cond)
        x_np = x_dec.cpu().numpy().astype(np.float64)
    x_den = x_np * X_std + X_mean
    return x_den

def decode_with_guidance(model: nn.Module, z_batch: torch.Tensor, cond_val: float, guidance_scale: float, X_mean: np.ndarray, X_std: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    B = z_batch.shape[0]
    cond = torch.full((B,1), float(cond_val), dtype=DTYPE, device=device)
    cond_zero = torch.full((B,1), 0.0, dtype=DTYPE, device=device)
    with torch.no_grad():
        x_cond = model.decode(z_batch.to(device), cond)
        x_uncond = model.decode(z_batch.to(device), cond_zero)
    x_guided = x_uncond + guidance_scale * (x_cond - x_uncond)
    x_np = x_guided.cpu().numpy().astype(np.float64)
    x_den = x_np * X_std + X_mean
    return x_den

def score_realism_vectorized(kahler_arr: np.ndarray, kappa_diag_arr: np.ndarray, c2_arr: np.ndarray) -> np.ndarray:
    kahler_vals = np.maximum(kahler_arr, 1e-12)
    kp = np.abs(np.log10(kahler_vals) / 3.0)
    kahler_penalty = np.mean(np.minimum(1.0, kp), axis=1)
    kd = np.abs(kappa_diag_arr)
    kappa_penalty = np.mean(np.minimum(1.0, kd / 1000.0), axis=1)
    euler_proxy = np.sum(c2_arr * kahler_arr, axis=1)
    euler_penalty = np.minimum(1.0, np.abs(euler_proxy) / 10000.0)
    penalty = (kahler_penalty + kappa_penalty + euler_penalty) / 3.0
    return np.maximum(0.0, 1.0 - penalty)

def compute_scores_for_decoded(decoded_arr: np.ndarray) -> np.ndarray:
    off = 2
    kah = decoded_arr[:, off: off + MAX_KAHLER]
    off += MAX_KAHLER
    c2 = decoded_arr[:, off: off + MAX_KAHLER]
    off += MAX_KAHLER
    kappa_diag = decoded_arr[:, off: off + MAX_KAPPA_DIAG]
    return score_realism_vectorized(kah, kappa_diag, c2)

# ---------------- surrogate ----------------
class Surrogate(nn.Module):
    def __init__(self, z_dim: int, hidden: int = SURR_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max(16, hidden//2)),
            nn.ReLU(),
            nn.Linear(max(16, hidden//2), 1)
        )
    def forward(self, z):
        return self.net(z).squeeze(-1)

def build_surrogate_dataset(model: nn.Module, Xn: np.ndarray, C: np.ndarray, X_mean: np.ndarray, X_std: np.ndarray, device: torch.device,
                            n_prior:int = 4000, n_post_encode:int = 4000, batch_decode:int = 1024):
    z_dim = LATENT_DIM
    z_prior = np.random.normal(size=(n_prior, z_dim)).astype(np.float32)
    dec_blocks = []
    for i in range(0, n_prior, batch_decode):
        zb = torch.from_numpy(z_prior[i:i+batch_decode]).to(dtype=DTYPE)
        dec = decode_batch_and_denorm(model, zb, DESIRED_SCORE, X_mean, X_std, device)
        dec_blocks.append(dec)
    prior_decoded = np.vstack(dec_blocks)
    prior_scores = compute_scores_for_decoded(prior_decoded).astype(np.float32)
    n_post = min(n_post_encode, Xn.shape[0])
    idx = np.random.choice(Xn.shape[0], n_post, replace=False)
    X_sub = torch.from_numpy(Xn[idx]).to(dtype=DTYPE, device=device)
    C_sub = torch.from_numpy(C[idx]).to(dtype=DTYPE, device=device)
    with torch.no_grad():
        mu, logvar = model.encode(X_sub, C_sub)
        z_post = (mu + torch.exp(0.5*logvar) * torch.randn_like(mu)).cpu().numpy().astype(np.float32)
    dec_blocks2 = []
    for i in range(0, z_post.shape[0], batch_decode):
        zb = torch.from_numpy(z_post[i:i+batch_decode]).to(dtype=DTYPE)
        dec = decode_batch_and_denorm(model, zb, DESIRED_SCORE, X_mean, X_std, device)
        dec_blocks2.append(dec)
    post_decoded = np.vstack(dec_blocks2)
    post_scores = compute_scores_for_decoded(post_decoded).astype(np.float32)
    z_all = np.vstack([z_prior, z_post])
    y_all = np.concatenate([prior_scores, post_scores], axis=0).astype(np.float32)
    return z_all, y_all

def train_surrogate_mixed(model: nn.Module, Xn: np.ndarray, C: np.ndarray, X_mean: np.ndarray, X_std: np.ndarray, device: torch.device,
                          n_samples: int = SURR_TRAIN_SAMPLES):
    n_prior = int(n_samples * 0.5)
    n_post = n_samples - n_prior
    z_all, y_all = build_surrogate_dataset(model, Xn, C, X_mean, X_std, device, n_prior=n_prior, n_post_encode=n_post)
    sur = Surrogate(LATENT_DIM).to(device).to(DTYPE)
    opt = torch.optim.Adam(sur.parameters(), lr=SURR_LR)
    ds_z = torch.from_numpy(z_all).to(dtype=DTYPE)
    ds_y = torch.from_numpy(y_all).to(dtype=DTYPE)
    dataset = torch.utils.data.TensorDataset(ds_z, ds_y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=SURR_BATCH, shuffle=True, num_workers=0)
    sur.train()
    for ep in range(SURR_EPOCHS):
        tot_loss = 0.0; n_s = 0
        for zb, yb in loader:
            zb = zb.to(device); yb = yb.to(device)
            opt.zero_grad()
            yp = sur(zb)
            loss = nn.MSELoss()(yp, yb)
            loss.backward(); opt.step()
            tot_loss += float(loss.item()) * zb.shape[0]; n_s += zb.shape[0]
        avg = tot_loss / n_s if n_s else 0.0
        if (ep % 10) == 0:
            print(f"[surrogate] epoch {ep+1}/{SURR_EPOCHS} loss={avg:.6e}")
    sur.eval()
    return sur

def optimize_z_with_surrogate(sur: Surrogate, z_init: np.ndarray, steps: int = Z_OPT_STEPS, lr: float = Z_OPT_LR, device: torch.device = DEVICE):
    sur = sur.to(device).to(DTYPE)
    z = torch.tensor(z_init, dtype=DTYPE, device=device, requires_grad=True)
    opt = torch.optim.SGD([z], lr=lr)
    for it in range(steps):
        opt.zero_grad()
        pred = sur(z)
        loss = -pred.mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            z.clamp_(-8.0, 8.0)
    return z.detach().cpu().numpy().astype(np.float32)

def surrogate_prefilter_and_decode(model: nn.Module, surrogate: Surrogate, X_mean: np.ndarray, X_std: np.ndarray, device: torch.device,
                                   n_z_try: int = NUM_GENERATE_SURR, k_prefilter: int = SURR_PREFILTER,
                                   k_opt: int = SURR_OPTIMIZE, k_decode: int = DECODE_TOP_K, z_temp: float = Z_TEMP_SURR,
                                   guidance_scale: float = 2.5):
    z_dim = LATENT_DIM
    z_try = np.random.normal(scale=z_temp, size=(n_z_try, z_dim)).astype(np.float32)
    preds = []
    sur = surrogate.to(device).to(DTYPE)
    sur.eval()
    batch_pred = 4096
    for i in range(0, n_z_try, batch_pred):
        zb = torch.from_numpy(z_try[i:i+batch_pred]).to(dtype=DTYPE, device=device)
        with torch.no_grad():
            p = sur(zb).cpu().numpy()
        preds.append(p)
    preds = np.concatenate(preds, axis=0)
    k1 = min(k_prefilter, len(preds))
    idx_pref = np.argpartition(-preds, k1-1)[:k1]
    k2 = min(k_opt, len(idx_pref))
    idx_for_opt = idx_pref[:k2]
    z_for_opt = z_try[idx_for_opt]
    if z_for_opt.shape[0] > 0:
        z_opt = optimize_z_with_surrogate(sur, z_for_opt, steps=Z_OPT_STEPS, lr=Z_OPT_LR, device=device)
        z_pref_final = z_try[idx_pref].copy()
        z_pref_final[:k2] = z_opt
    else:
        z_pref_final = z_try[idx_pref].copy()
    with torch.no_grad():
        z_pf_t = torch.from_numpy(z_pref_final).to(dtype=DTYPE, device=device)
        s_pf = sur(z_pf_t).cpu().numpy()
    k3 = min(k_decode, z_pref_final.shape[0])
    idx_decode_order = np.argsort(-s_pf)[:k3]
    z_decode = z_pref_final[idx_decode_order]
    dec_blocks = []
    batch_dec = 512
    for i in range(0, z_decode.shape[0], batch_dec):
        zb = torch.from_numpy(z_decode[i:i+batch_dec]).to(dtype=DTYPE)
        dec = decode_with_guidance(model, zb, DESIRED_SCORE, guidance_scale, X_mean, X_std, device)
        dec_blocks.append(dec)
    if dec_blocks:
        decoded_final = np.vstack(dec_blocks)
    else:
        decoded_final = np.empty((0, model.decoder[-1].out_features if hasattr(model.decoder[-1], 'out_features') else LATENT_DIM*2))
    if decoded_final.size == 0:
        return []
    scores = compute_scores_for_decoded(decoded_final)
    candidates = []
    for i in range(decoded_final.shape[0]):
        vec = decoded_final[i]
        sc = float(scores[i])
        raw_candidate = {
            "seed_pair": [float(vec[0]), float(vec[1])],
            "kahler_moduli": {f"t{j+1}": float(vec[2 + j]) for j in range(MAX_KAHLER)},
            "c2J": [float(x) for x in vec[2 + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER].tolist()],
            "kappa": [[[float(vec[2 + MAX_KAHLER + MAX_KAHLER + b]) if a==b==c else 0.0 for c in range(MAX_KAPPA_DIAG)] for b in range(MAX_KAPPA_DIAG)] for a in range(MAX_KAPPA_DIAG)],
            "mori": vec[-4:].tolist() if MORI_STATS else []
        }
        formatted = {
            "seed_pair": [fmt_sig(float(vec[0])), fmt_sig(float(vec[1]))],
            "kahler_moduli": {f"t{j+1}": fmt_sig(float(vec[2 + j])) for j in range(MAX_KAHLER)},
            "kappa_diag": [fmt_sig(float(x)) for x in vec[2 + MAX_KAHLER + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER + MAX_KAPPA_DIAG]],
            "c2J": [fmt_sig(float(x)) for x in vec[2 + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER][:min(10, MAX_KAHLER)]],
            "score": fmt_sig(sc)
        }
        candidates.append((sc, raw_candidate, formatted))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates

# ---------------- encoder-proposal ----------------
def sample_from_encoder_proposals(model, Xn_all, C_all, top_k=PROPOSAL_NUM_SEEDS, per_seed=PROPOSAL_SAMPLES_PER_SEED, noise_scale=PROPOSAL_NOISE_SCALE):
    conn_tmp = sqlite3.connect(DB_PATH)
    cur_tmp = conn_tmp.cursor()
    cur_tmp.execute(f"SELECT raw_json, score FROM {SOURCE_TABLE} WHERE score IS NOT NULL ORDER BY score DESC LIMIT ?", (top_k,))
    rows = cur_tmp.fetchall()
    conn_tmp.close()
    z_list = []
    if not rows:
        z_list = np.random.normal(size=(top_k * per_seed, LATENT_DIM)).astype(np.float32)
        return z_list, None
    model_eval = model
    model_eval.eval()
    with torch.no_grad():
        for raw_json, sc in rows:
            try:
                raw_obj = json.loads(raw_json)
            except Exception:
                raw_obj = {}
            v = vectorize_run(raw_obj)
            # Must normalize with current X_mean/X_std — caller must supply correctly normalized Xn_all and also X_mean/X_std if needed
            # Here Xn_all is unused other than to check shape; pass-only for compatibility
            vt = torch.from_numpy(((v - Xn_all.mean(axis=0)) / (Xn_all.std(axis=0) + 1e-12)).reshape(1, -1)).to(dtype=DTYPE, device=DEVICE)
            ct = torch.tensor([[float(sc)]], dtype=DTYPE, device=DEVICE)
            try:
                mu, logvar = model_eval.encode(vt, ct)
            except Exception:
                mu, logvar = model.encode(vt, ct)
            mu_np = mu.cpu().numpy().reshape(-1)
            logvar_np = logvar.cpu().numpy().reshape(-1)
            std_np = np.exp(0.5 * logvar_np)
            for _ in range(per_seed):
                eps = np.random.normal(size=mu_np.shape).astype(np.float32)
                z = mu_np + eps * std_np + np.random.normal(scale=noise_scale, size=mu_np.shape).astype(np.float32)
                z_list.append(z)
    z_arr = np.stack(z_list).astype(np.float32)
    return z_arr, None

# ---------------- main ----------------
def main():
    print(f"[{now_str()}] START device={DEVICE} amp={USE_AMP}")
    conn = sqlite3.connect(DB_PATH)
    ensure_tables(conn)
    sqlite_wal(conn)
    last_iter = None
    last_ck = None
    try:
        last_iter = get_run_state(conn, "last_iteration")
        last_iter = int(last_iter) if last_iter is not None else None
    except Exception:
        last_iter = None
    try:
        last_ck = get_run_state(conn, "last_checkpoint")
    except Exception:
        last_ck = None
    print(f"[{now_str()}] run_state last_iteration={last_iter} last_checkpoint={last_ck}")

    X_raw, C_raw, _ = load_source_dataset(conn)
    if X_raw.size == 0:
        print(f"[{now_str()}] no source rows found. Exiting.")
        return
    X_mean = X_raw.mean(axis=0, keepdims=True)
    X_std = X_raw.std(axis=0, keepdims=True) + 1e-12
    feat_dim = X_raw.shape[1]
    print(f"[{now_str()}] loaded rows={X_raw.shape[0]} feat_dim={feat_dim}")
    Xn = ((X_raw - X_mean) / X_std).astype(NP_DTYPE)
    C = C_raw.astype(NP_DTYPE)

    N = Xn.shape[0]
    idx = np.random.permutation(N)
    split = int(max(1, 0.9 * N))
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, C_train = Xn[train_idx], C[train_idx]
    X_val, C_val = Xn[val_idx], C[val_idx]

    x_dim = feat_dim
    model_base = CVAE(x_dim=x_dim, cond_dim=C.shape[1], hidden_dim=HIDDEN_DIM, z_dim=LATENT_DIM)

    optimizer_state = None
    if last_ck:
        ck_path = os.path.join(CHECKPOINT_DIR, last_ck)
        if os.path.isfile(ck_path):
            try:
                ck = torch.load(ck_path, map_location="cpu")
                sd = ck.get("model", ck)
                if isinstance(sd, dict):
                    sd2 = {k.split("_orig_mod.")[-1] if "_orig_mod." in k else k: v for k, v in sd.items()}
                    try:
                        model_base.load_state_dict(sd2)
                        optimizer_state = ck.get("optimizer", None)
                        print(f"[{now_str()}] loaded checkpoint {ck_path}")
                    except Exception:
                        print(f"[{now_str()}] checkpoint load failed, continuing")
            except Exception:
                print(f"[{now_str()}] failed to open checkpoint, continuing")

    model = model_base
    if TRY_TORCH_COMPILE:
        try:
            model = torch.compile(model_base)
            print(f"[{now_str()}] torch.compile active")
        except Exception as e:
            model = model_base
            print(f"[{now_str()}] torch.compile failed, using base: {e}")

    print(f"[{now_str()}] initial training epochs={EPOCHS_INITIAL} batch={BATCH_SIZE}")
    model, optimizer, _ = train_cvae(model, X_train, C_train, epochs=EPOCHS_INITIAL, batch_size=BATCH_SIZE, lr=LR, device=DEVICE, X_val=X_val, C_val=C_val, resume_optimizer_state=optimizer_state, clip_norm=CLIP_NORM)

    try:
        ck_init = f"ck_iter_init_{int(time.time())}.pt"
        torch.save({"model": model_base.state_dict(), "optimizer": optimizer.state_dict()}, os.path.join(CHECKPOINT_DIR, ck_init))
        set_run_state(conn, "last_checkpoint", ck_init)
        set_run_state(conn, "last_iteration", str(last_iter) if last_iter is not None else "-1")
        print(f"[{now_str()}] saved init checkpoint {ck_init}")
    except Exception:
        print(f"[{now_str()}] failed saving init checkpoint")

    print(f"[{now_str()}] training surrogate samples={SURR_TRAIN_SAMPLES}")
    surrogate = train_surrogate_mixed(model, Xn, C, X_mean, X_std, DEVICE, n_samples=SURR_TRAIN_SAMPLES)
    print(f"[{now_str()}] surrogate trained")

    start_iter = (int(last_iter) + 1) if last_iter is not None else 0
    for iter_idx in range(RETRAIN_ITERS):
        iter_no = start_iter + iter_idx
        t0 = time.time()

        # --- compute dynamic desired score and training p99 ---
        cur_db = sqlite3.connect(DB_PATH)
        curd = cur_db.cursor()
        curd.execute(f"SELECT score FROM {SOURCE_TABLE} WHERE score IS NOT NULL")
        train_scores_list = [r[0] for r in curd.fetchall()]
        cur_db.close()
        if len(train_scores_list) > 0:
            train_scores_arr = np.array(train_scores_list, dtype=float)
            train_max = float(train_scores_arr.max())
            train_p99 = float(np.percentile(train_scores_arr, 99))
            DESIRED_SCORE_DYNAMIC = min(0.99, max(train_max * 1.05, train_p99 * 1.02))
        else:
            train_max = 0.0; train_p99 = 0.0; DESIRED_SCORE_DYNAMIC = 0.95

        print(f"[{now_str()}] iter={iter_no} desired_score={fmt_sig(DESIRED_SCORE_DYNAMIC)} train_p99={fmt_sig(train_p99)} train_max={fmt_sig(train_max)}")

        # 1) encoder proposals
        z_proposals, _ = sample_from_encoder_proposals(model, Xn, C, top_k=PROPOSAL_NUM_SEEDS, per_seed=PROPOSAL_SAMPLES_PER_SEED, noise_scale=PROPOSAL_NOISE_SCALE)
        print(f"[{now_str()}] proposal z count={z_proposals.shape[0]}")

        proposals_decoded = []
        BATCH_DEC = 512
        for i in range(0, z_proposals.shape[0], BATCH_DEC):
            zb = torch.from_numpy(z_proposals[i:i+BATCH_DEC]).to(dtype=DTYPE)
            dec = decode_with_guidance(model, zb, DESIRED_SCORE_DYNAMIC, GUIDANCE_SCALE, X_mean, X_std, DEVICE)
            proposals_decoded.append(dec)
        if proposals_decoded:
            proposals_decoded = np.vstack(proposals_decoded)
            proposal_scores = compute_scores_for_decoded(proposals_decoded)
        else:
            proposals_decoded = np.empty((0, feat_dim)); proposal_scores = np.array([])

        k_best_prop = min(200, proposals_decoded.shape[0])
        idx_best_prop = np.argsort(-proposal_scores)[:k_best_prop] if proposal_scores.size else np.array([], dtype=int)
        proposal_candidates = []
        for j in idx_best_prop:
            vec = proposals_decoded[j]
            sc = float(proposal_scores[j])
            raw_candidate = {
                "seed_pair": [float(vec[0]), float(vec[1])],
                "kahler_moduli": {f"t{a+1}": float(vec[2 + a]) for a in range(MAX_KAHLER)},
                "c2J": [float(x) for x in vec[2 + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER].tolist()],
                "kappa": [[[float(vec[2 + MAX_KAHLER + MAX_KAHLER + b]) if a==b==c else 0.0 for c in range(MAX_KAPPA_DIAG)] for b in range(MAX_KAPPA_DIAG)] for a in range(MAX_KAPPA_DIAG)],
                "mori": vec[-4:].tolist() if MORI_STATS else []
            }
            formatted = {
                "seed_pair": [fmt_sig(float(vec[0])), fmt_sig(float(vec[1]))],
                "kahler_moduli": {f"t{a+1}": fmt_sig(float(vec[2 + a])) for a in range(MAX_KAHLER)},
                "kappa_diag": [fmt_sig(float(x)) for x in vec[2 + MAX_KAHLER + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER + MAX_KAPPA_DIAG]],
                "c2J": [fmt_sig(float(x)) for x in vec[2 + MAX_KAHLER : 2 + MAX_KAHLER + MAX_KAHLER][:min(10, MAX_KAHLER)]],
                "score": fmt_sig(sc)
            }
            proposal_candidates.append((sc, raw_candidate, formatted))

        # 2) surrogate pipeline (smaller budget for speed)
        surrogate_candidates = surrogate_prefilter_and_decode(model, surrogate, X_mean, X_std, DEVICE,
                                                              n_z_try=max(1000, NUM_GENERATE_SURR//8),
                                                              k_prefilter=max(200, SURR_PREFILTER//8),
                                                              k_opt=max(50, SURR_OPTIMIZE//8),
                                                              k_decode=max(50, DECODE_TOP_K//8),
                                                              z_temp=Z_TEMP_SURR, guidance_scale=GUIDANCE_SCALE)

        merged = proposal_candidates + surrogate_candidates
        if not merged:
            print(f"[{now_str()}] no candidates generated; skipping iteration")
            time.sleep(1.0)
            continue
        merged.sort(key=lambda x: x[0], reverse=True)
        top_candidates = merged[:TOP_K_PER_ITER]
        gen_mean = float(np.mean([c[0] for c in merged]))
        gen_max = float(merged[0][0])
        print(f"[{now_str()}] merged_count={len(merged)} gen_mean={gen_mean:.6f} gen_max={gen_max:.6f}")

        conn_ins = sqlite3.connect(DB_PATH)
        ensure_tables(conn_ins)
        sqlite_wal(conn_ins)
        cur_ins = conn_ins.cursor()
        inserted = 0
        run_idx = next_run_index(conn_ins)
        for sc, rawc, form in top_candidates:
            if sc > train_p99:
                raw_json = json.dumps(rawc, separators=(",", ":"), ensure_ascii=False)
                fmt_json = json.dumps(form, separators=(",", ":"), ensure_ascii=False)
                gh = sha256_text(raw_json)
                try:
                    cur_ins.execute(f"INSERT OR IGNORE INTO {GENERATED_TABLE} (created_ts, source_seed, generated_json, formatted_json, score, gen_hash) VALUES (?, ?, ?, ?, ?, ?)",
                                    (time.time(), form["seed_pair"][0], raw_json, fmt_json, float(sc), gh))
                    if cur_ins.rowcount:
                        inserted += 1
                        cur_ins.execute(f"INSERT INTO {SOURCE_TABLE} (run_index, seed_used, raw_json, formatted_json, score, is_generated, gen_score) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                        (run_idx, -1, raw_json, fmt_json, float(sc), 1, float(sc)))
                        run_idx += 1
                except Exception:
                    pass
        conn_ins.commit()
        conn_ins.close()
        print(f"[{now_str()}] inserted_generated={inserted} top_generated_score={fmt_sig(merged[0][0])} train_p99={fmt_sig(train_p99)}")

        # checkpoint
        if (iter_no % SAVE_EVERY) == 0:
            try:
                ck_name = f"ck_iter_{iter_no}_{int(time.time())}.pt"
                torch.save({"model": model_base.state_dict(), "optimizer": optimizer.state_dict()}, os.path.join(CHECKPOINT_DIR, ck_name))
                dbconn = sqlite3.connect(DB_PATH)
                set_run_state(dbconn, "last_checkpoint", ck_name)
                set_run_state(dbconn, "last_iteration", str(iter_no))
                dbconn.close()
                print(f"[{now_str()}] saved checkpoint {ck_name}")
            except Exception:
                print(f"[{now_str()}] checkpoint save failed")

        # retrain trigger
        if ((iter_idx + 1) % RETRAIN_EVERY) == 0:
            print(f"[{now_str()}] retrain triggered at iter {iter_no}")
            conn3 = sqlite3.connect(DB_PATH)
            ensure_tables(conn3)
            cur3 = conn3.cursor()
            cur3.execute(f"SELECT generated_json, score FROM {GENERATED_TABLE} ORDER BY score DESC LIMIT ?", (TOP_GEN_FOR_RETRAIN,))
            gen_rows_top = cur3.fetchall()
            gen_vecs = []; gen_conds = []
            for raw_json, sc in gen_rows_top:
                try:
                    raw = json.loads(raw_json)
                except Exception:
                    raw = {}
                gen_vecs.append(vectorize_run(raw))
                gen_conds.append([float(sc)])
            cur3.execute(f"SELECT raw_json, score FROM {SOURCE_TABLE} ORDER BY RANDOM() LIMIT ?", (REAL_BUFFER,))
            real_sample = cur3.fetchall()
            real_vecs = []; real_conds = []
            for raw_json, sc in real_sample:
                try:
                    raw = json.loads(raw_json)
                except Exception:
                    raw = {}
                real_vecs.append(vectorize_run(raw))
                real_conds.append([float(sc) if sc is not None else 0.0])
            conn3.close()
            parts = []; parts_c = []
            if gen_vecs:
                parts.append(np.stack(gen_vecs).astype(NP_DTYPE)); parts_c.append(np.stack(gen_conds).astype(NP_DTYPE))
            if real_vecs:
                parts.append(np.stack(real_vecs).astype(NP_DTYPE)); parts_c.append(np.stack(real_conds).astype(NP_DTYPE))
            if not parts:
                print(f"[{now_str()}] nothing to retrain on")
            else:
                X_retr = np.vstack(parts); C_retr = np.vstack(parts_c)
                all_raw_X, _, _ = load_source_dataset(sqlite3.connect(DB_PATH))
                X_mean = all_raw_X.mean(axis=0, keepdims=True)
                X_std = all_raw_X.std(axis=0, keepdims=True) + 1e-12
                Xn_retr = ((X_retr - X_mean) / X_std).astype(NP_DTYPE)
                perm = np.random.permutation(Xn_retr.shape[0])
                Xn_retr = Xn_retr[perm]; C_retr = C_retr[perm]
                bs = min(BATCH_SIZE, max(128, Xn_retr.shape[0] // 8))
                model, optimizer, _ = train_cvae(model, Xn_retr, C_retr, epochs=EPOCHS_PER_RETRAIN, batch_size=bs, lr=LR, device=DEVICE, X_val=None, C_val=None, resume_optimizer_state=None, clip_norm=CLIP_NORM)
                print(f"[{now_str()}] retrain done data={Xn_retr.shape} epochs={EPOCHS_PER_RETRAIN}")
                # retrain surrogate after model changed
                print(f"[{now_str()}] retraining surrogate after retrain")
                surrogate = train_surrogate_mixed(model, Xn, C, X_mean, X_std, DEVICE, n_samples=SURR_TRAIN_SAMPLES)

        elapsed = time.time() - t0
        print(f"[{now_str()}] iter {iter_no} elapsed={elapsed:.2f}s")

    print(f"[{now_str()}] FINISH")

if __name__ == "__main__":
    main()
