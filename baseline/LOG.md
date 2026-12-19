# Logbook

Dates are UTC.

## 2026-12-19

### Environment set-up

- Machine: 4 cores (Intel Xeon @ 2.30GHz), 15 GB RAM, no GPU, Linux x86_64.
- uv 0.11.32; CPython 3.12.13 installed with `uv python install 3.12`; venv at `.venv/`.
- `baseline/requirements.in` compiled with
  `uv pip compile --universal --python-version 3.12 baseline/requirements.in -o baseline/environment.lock`.
  The universal resolution succeeded (no fallback to a platform lock was needed). 92 pinned
  packages; key pins: chemprop 2.3.1, torch 2.16.0, lightning 2.6.6, rdkit 2026.9.2,
  numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 (pulled in by chemprop), matplotlib 3.11.2.
- torch comes from PyPI. On Linux the PyPI wheel depends on CUDA libraries (`nvidia-*`, pinned for
  Linux only); they are installed but unused, everything runs on CPU. Installing from the lock with
  `uv pip sync` took about 30 s.
- The lock was resolved for macOS arm64 too, but installing on macOS has not been tried.
- During set-up the network policy refused one connection to `releases.astral.sh` (made by uv);
  it did not affect the Python install or the lock.

### Chemprop defaults

The `chemprop train` defaults were read from the installed source
(`chemprop/cli/train.py`, `chemprop/cli/common.py`, `chemprop/models/model.py`,
`chemprop/nn/predictors.py`) and written into `configs/cgr_*.yaml`. `tests/test_cli_defaults.py`
checks the configs against the CLI parser. The only model-level departure is `keep_h: true`.

### Test fixture

`tests/data/tiny_reactions.csv` (100 reactions, 200 rows) built from Chemprop v2.3.1 test data
(`tests/data/regression/rxn/rxn.csv`, MIT); families, groups, enthalpies and the split are
invented. The Chemprop sdist on PyPI does not contain the tests folder; the file was fetched from
raw.githubusercontent.com at tag v2.3.1. Details in `tests/data/README.md`.

### Smoke test (fixture, 100 reactions, 2 epochs)

`train.py --config configs/cgr_random.yaml --split tests/data/tiny_split.json --data tests/data/tiny_reactions.csv --seed 0 --epochs 2`
(runs dir in /tmp). All outputs written. Featurisation 0.13 s, 0.16 s and 0.13 s per epoch, about
10 s wall time per process (mostly imports). Two identical 3-epoch runs gave byte-identical
`predictions.csv` (determinism check). A third run into the same directory exited with status 2.

Full pytest suite at the end of the day: `94 passed` in about 35 s (includes the data-preparation
and split tests).

### Timing at full-data scale (approximate)

Throwaway data in /tmp: the 100 fixture reactions tiled to 11,925 reactions (23,850 rows), split
85 / 7.5 / 7.5 % (20,272 train rows, 1,788 val rows, 1,790 test rows). Default config
(`cgr_random.yaml`), 2 epochs. Another process was using about one core during the measurements,
so the numbers are approximate. "Epoch" = one training pass plus one validation pass.

| workers | torch threads | featurisation (s) | epoch 1 (s) | epoch 2 (s) |
|---|---|---|---|---|
| 0 | 4 | 10.3 | 13.9 | 14.0 |
| 2 | 4 | 11.8 | 13.5 | 14.7 |
| 3 | 4 | 8.6 | 13.3 | 14.9 |
| 0 | 2 | 9.7 | 16.7 | 15.6 |
| 0 | 1 | 9.7 | 24.8 | 25.2 |
| 2 | 2 | 12.4 | 18.9 | 20.5 |

Dataloader workers give no clear gain on 4 cores, so the default stays at 0 workers and 4 torch
threads. Projection for one 50-epoch run with the default settings: about 10 s featurisation +
50 x 14 s = about 12 min, plus about 10 s for imports and predictions, so roughly 12 to 13 min per
run. The real RDB7 split has a smaller validation set (5 %), so real epochs may be slightly
shorter; real molecules may differ in size from the tiled fixture.

### Sanity configs on the fixture (mechanics only)

These runs only show that the code paths work; the fixture is too small for the numbers to mean
anything. Real sanity checks will be run on RDB7.

| run | train MAE | val MAE | test MAE (kcal/mol) |
|---|---|---|---|
| `mean__tiny_random_seed0` (mean baseline) | - | 5.82 | 4.79 |
| `cgr_random`, 50 epochs | - | 5.46 | 4.64 |
| `sanity_shuffled` (50 epochs, labels permuted) | - | 5.81 | 6.12 |
| `sanity_overfit50` (50 reactions, 300 epochs, last weights) | 0.000 | 5.96 | 4.12 |

The overfit run reached a scaled training MSE of 3e-5 by epoch 100 and 2e-12 at epoch 300 (about
42 s in total). Failure found and fixed: with `checkpoint_selection: last` and
`val_check_every_n_epochs: 25`, a run shorter than 25 epochs saved no checkpoint; the checkpoint
callback now saves at the end of each training epoch in that mode.
