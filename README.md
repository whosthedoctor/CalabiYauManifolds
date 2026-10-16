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
