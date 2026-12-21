# CalabiYauManifolds

Machine learning for string-theory geometry: a conditional VAE pipeline that
learns from toric Calabi–Yau data and proposes new candidate manifolds.

## What's here

- `no vibes.py` — training pipeline: CVAE with surrogate prefilter,
  classifier-free guidance, oversampling of high-score examples, an active
  retraining loop, and SQLite-backed checkpoints
- `predict deez.py` — generation pipeline: encoder-proposal sampling that
  writes new candidates into the database

(Yes, the filenames are like that. Suggested renames: `train_cvae.py` and
`generate_candidates.py`.)

## How it works

1. Toric run data lives in `toric_data.db` (`toric_runs` table)
2. The CVAE (latent dim 20, hidden dim 256) learns the distribution of geometries
3. A surrogate model scores proposed candidates; the best land in
   `generated_candidates`
4. The retrain loop folds winners back into training — active learning

## Requirements

- Python 3, PyTorch, NumPy, SQLite (stdlib)
- A `toric_data.db` containing the `toric_runs` table — **back it up before
  running**, the scripts write to it

## Status

Research code in single-file scripts. Works on the author's machine; PRs welcome.

---

## CY_AI: C++ GAN + RL manifold generator (Aug 2026)

**Status: WIP.** It runs and produces candidates, but convergence was still being tuned.

`CY_AI/` is the follow-up to the Python scripts above, rewritten in C++ (CLion/CMake, LibTorch). A generator/discriminator (WGAN-GP) plus a PPO critic propose Calabi–Yau geometries, and a differentiable reward scores how close each one gets to a Standard-Model-like spectrum. The best results go into a replay buffer. A small HTTP server streams metrics to a Python FastAPI backend and a React/Vite dashboard (loss curves, Hodge-number scatter plot, best-manifold table, live config editor, start/pause/stop).

| Date | What happened |
|---|---|
| Aug 13, 2026 | First C++ version (generator, networks, reward, training loop, checkpoints) plus the web dashboard |
| Aug 20–31, 2026 | Long training runs, 500k–846k iterations: 7 distinct topologies and about 41k Standard-Model candidates. Debugged reward collapse and low h11/h21 diversity |
| Aug 31, 2026 | Updated config, reward and training loop to spread out h11 values. Next step was to rebuild and restart training |

Layout: `CY_AI/src` (C++), `CY_AI/config/config.json`, `CY_AI/web/backend` (FastAPI), `CY_AI/web/frontend` (React). Build and run steps are in [`CY_AI/SETUP.md`](CY_AI/SETUP.md).
