# CY Neural Explorer

A GAN + RL system that generates Calabi-Yau manifold geometries and
optimises them toward a Standard-Model-compatible string compactification,
with a live web dashboard for monitoring and control.

---

## Architecture

```
C++ binary (CLion / CMake)
  ├── Generator  (LibTorch MLP, 128 → 178 dim)
  ├── Discriminator (WGAN-GP)
  ├── Critic (PPO baseline)
  ├── Differentiable reward (SM spectrum approximation)
  ├── Replay buffer (high-reward manifolds)
  └── HTTP server  →  port 8765

Python FastAPI
  ├── Polls C++ /metrics every 500ms
  ├── Broadcasts via WebSocket  →  port 8000
  └── Proxies /api/* → C++ endpoints

React + Vite dashboard  →  port 3000
  ├── Live loss curves + reward chart
  ├── Hodge number scatter plot
  ├── Best-manifold table (sortable, filterable)
  ├── Runtime config editor (all hyperparameters)
  └── Job control (start / pause / stop)
```

---

## 1. C++ Setup (CLion)

### Prerequisites

```bash
# Install Python + PyTorch (provides LibTorch with MPS support on Apple Silicon)
pip3 install torch torchvision torchaudio

# Find the LibTorch cmake prefix path
python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
# Example output: /opt/homebrew/lib/python3.12/site-packages/torch/share/cmake
```

### CLion configuration

1. Open the `CY_AI/` folder as a CLion project.
2. Go to **Settings → Build, Execution, Deployment → CMake**.
3. In the **CMake options** field, add:
   ```
   -DCMAKE_PREFIX_PATH=/opt/homebrew/lib/python3.12/site-packages/torch/share/cmake
   ```
   (substitute the actual path from the command above).
4. Click **OK** and let CLion reload the CMake project.
   CMake will automatically download `nlohmann/json` and `cpp-httplib` via `FetchContent`.
5. Build with **Build → Build Project** (⌘F9).

### Run

```bash
# From the build directory (or use CLion's Run button):
./CY_AI
# or with a custom config:
./CY_AI /path/to/config.json
```

The binary logs to stdout and starts the HTTP server on port 8765.
Training starts immediately and transitions from Phase 1 → Phase 2
automatically once the replay buffer is sufficiently populated.

---

## 2. Python Backend

```bash
cd web/backend
pip3 install -r requirements.txt
python3 main.py
```

FastAPI will be available at `http://localhost:8000`.
It connects to the C++ server automatically; if C++ is not running yet,
the dashboard shows an "offline" state and reconnects when it comes up.

---

## 3. React Dashboard

```bash
cd web/frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## Output dimension

The Generator outputs a flat vector of length:

```
output_dim = 2 + h11_max*(h11_max+1)*(h11_max+2)/6 + 7*h11_max
```

| h11_max | output_dim |
|---------|-----------|
| 8       | 178       |
| 10      | 292       |
| 12      | 448       |

The layout is:

| Slice        | Content                            | Shape              |
|-------------|------------------------------------|--------------------|
| [0]          | h¹¹ (continuous)                   | scalar             |
| [1]          | h²¹ (continuous)                   | scalar             |
| [2 : 2+n_I]  | Triple intersection I_{abc}        | (n_I,)             |
| [next h11]   | Second Chern class c₂_a           | (h11_max,)         |
| [next 5·h11] | Bundle matrix B_{ia} (5 line bundles) | (5, h11_max) flat |
| [last h11]   | Kähler moduli t^a                  | (h11_max,)         |

---

## Reward function (physics)

All components are differentiable, allowing direct gradient flow through
the reward into the Generator parameters.

| Component                | Physics meaning                                                   | Differentiable proxy                              |
|--------------------------|-------------------------------------------------------------------|---------------------------------------------------|
| **Chiral generations**   | \|h¹¹ − h²¹\| = 3 (3 families of chiral matter)                | Gaussian centred at 3 + sigmoid spike             |
| **SU(5) bundle**         | Σ_i k^a_i = 0 (SU(5) structure group)                           | −‖Σ_i B_{ia}‖²                                   |
| **Anomaly cancellation** | c₂(V)_a ≈ c₂(TX)_a                                              | scatter-add then L2 residual                      |
| **Kähler volume**        | Vol = (1/6) I_{abc} t^a t^b t^c > 0                             | tanh(Vol) with negative-volume penalty            |
| **Yukawa coupling**      | \|I_{abc} B₀ᵃ B₁ᵇ B₂ᶜ\| > 0 (top quark Yukawa)               | tanh of trilinear contraction                     |
| **Euler bound**          | \|χ\| = 2\|h¹¹ − h²¹\| ≤ 500                                  | quadratic penalty for overflow                    |

---

## Training phases

**Phase 1 — RL bootstrap** (iterations 0 → `bootstrap_iters`)

The Generator is trained by minimising `−reward(G(z))` via standard
backpropagation. No external data required. High-reward manifolds
(reward ≥ `replay_threshold`) are collected into the replay buffer.

**Phase 2 — GAN + RL** (once buffer ≥ `min_buffer_size`)

A Wasserstein Discriminator is added. It learns to distinguish
high-reward manifolds (buffer = "real") from fresh Generator output
("fake"). Generator loss becomes:

```
L_G = λ_rl · (−reward) + λ_gan · (−D(G(z)))
L_D = D(G(z)) − D(real) + λ_gp · GP
```

The adversarial signal provides richer gradient information in regions
of the geometry space where the scalar reward plateaus.

---

## Key config parameters

Edit `config/config.json` or use the dashboard Config tab.

| Parameter              | Default | Effect                                                |
|------------------------|---------|-------------------------------------------------------|
| `latent_dim`           | 128     | Generator noise dimension. 256 is more expressive.   |
| `h11_max`              | 8       | Maximum h¹¹. Larger → higher output_dim + slower.   |
| `batch_size`           | 64      | Per-step samples. Reduce if MPS runs out of memory.  |
| `bootstrap_iters`      | 2000    | Phase-1 length. Increase for harder landscapes.      |
| `replay_threshold`     | 8.0     | Tune so ≈5–10% of steps produce buffer entries.      |
| `lambda_gan`           | 0.1     | Start low; increase if reward plateaus.              |
| `reward_w_chiral`      | 10.0    | Dominant term — do not set below 5.0.               |

---

## Troubleshooting

**"Torch not found" in CMake**
→ Verify `CMAKE_PREFIX_PATH` points to the cmake dir of your PyTorch install.

**MPS errors / OOM**
→ Reduce `batch_size` (64 → 32 → 16). MPS memory is shared with the OS.

**Discriminator loss explodes in Phase 2**
→ Increase `lambda_gp` (10 → 20) or reduce `lr_disc`.

**No SM candidates after many iterations**
→ Increase `reward_w_chiral`, decrease `replay_threshold` so more
  manifolds enter the buffer, or increase `bootstrap_iters`.

**Frontend shows "Cannot reach C++ server"**
→ Make sure the C++ binary is running first, then start the Python backend.
