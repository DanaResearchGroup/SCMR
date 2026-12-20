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

## 2026-12-19 (late) and 2026-12-20

### Download

- `zenodo.org/api/records/13328872` (RDB7 v1.1.0, the latest version) lists only one file,
  `ccsdtf12_dz_individual_heats_of_formation.csv`. The barrier files are published in v1.0.1
  (record 6618262, DOI 10.5281/zenodo.6618262; v1.0.1 adds InChI columns to v1.0.0). Changed
  `download.py` to record 6618262.
- Zenodo answered 403 to the default `python-requests` User-Agent (curl got 200 for the same
  URL). `download.py` now sends a generic User-Agent.
- `download.py --pin`, then `download.py` (verified, not downloaded again). `ccsdtf12_dz.csv`:
  3,809,846 bytes, md5 `17844413d85ef28dbd55e51a164cb357` (matches Zenodo), sha256
  `d5db1487a1cb9324f5a2b4a0044a3130194be02525059cb6a029b5fa69ec3141`.
- Header: `idx,rsmi,psmi,rinchi,pinchi,dE0,dHrxn298,rmg_family`; 11,926 rows; `idx` 0 to 11960
  (original numbering, with gaps). `RAW_COLUMNS` already matched.
- The record description defines no energy basis. It says only "Atom-mapped SMILES, barrier
  heights, reaction enthalpies, and Reaction Mechanism Generator (RMG) reaction family for each
  reaction are listed in the comma-separated values files ..." and (v1.1.0) "The values in all of
  these files are in kcal/mol"; the v1.1.0 notes say the file "only contained the ΔH_rxn". The
  column names indicate a 0 K zero-point-corrected barrier (`dE0`) and a 298 K reaction enthalpy
  (`dHrxn298`), i.e. not the same basis; this is written into the data card.

### Preparation

- First run of `prepare.py` dropped 10,445 of 11,926 rows as `missing_family`: `rmg_family` is
  empty for 87.6 % of RDB7. The check was at fault, not the data: these reactions are valid
  barrier data. `prepare.py` now keeps them with the label `unlabelled`; `make_splits.py` never
  makes `unlabelled` a LOFO test fold.
- After the fix: 11,926 in, 11,926 out, nothing dropped at any step; 23,852 rows with reverses.
  All hydrogens are explicit and mapped in every row; no map, balance or parse failures.
- Duplicates: no exact duplicates; 59 reverse pairs (the same reaction computed in both
  directions), all 1 reactant to 1 product, giving 11,867 groups. Ignoring stereochemistry would
  merge 42 more groups (not done). No group has two family labels.
- Reverse-formula check on the 59 reverse pairs: barrier of B minus (barrier - dh) of A has
  median 0.10, median absolute 0.56, maximum absolute 7.5 kcal/mol (41 of 118 comparisons above
  1 kcal/mol); dh_A + dh_B has median 0.05 and maximum 6.5 kcal/mol, so the two independent
  calculations of one reaction sometimes differ by several kcal/mol (different conformers or TS).
- Reverse barriers: 69 negative (minimum -9.7 kcal/mol), 98 below 0.5 kcal/mol; no negative
  forward barrier. Negative reverse barriers are enriched in two-product reactions (43 of 69,
  against 30 % overall) and in carbene families (1+2_Cycloaddition 6, 1,2_Insertion_carbene 6,
  Singlet_Carbene_Intra_Disproportionation 5): the reverse of these is a nearly barrierless
  association, and the 0 K / 298 K mismatch is largest when the number of molecules changes.
  Kept; open for decision.
- Family labels: 14 distinct, no whitespace or spelling variants.
- Independent checks (throwaway scripts, not in the repository): 20 random raw rows re-derived
  with plain csv and regular expressions (forward row, reverse row, atom balance, family): all
  correct. Every one of the 23,852 `rxn_smiles` featurised with Chemprop's CGR featuriser
  (`REAC_DIFF`, V2 atoms, `keep_h=True`): 0 failures, 11 s.

### Split proposal (not yet confirmed)

`make_splits.py` with the committed `split_config.yaml`, then `--check`: 27 files, all pass.

- random (seeds 0-4): 10,137 / 596 / 1,193 reactions (0.850 / 0.050 / 0.100).
  random_ungrouped: same sizes; 8-11 test reactions per seed share a duplicate group with train.
- scaffold (seeds 0-4): 205 scaffolds, 3,271 acyclic reactants. Units (scaffold joined with
  duplicate group) form 180 units; the largest has 5,394 reactions (45 %): the acyclic unit
  chained to 11 ring scaffolds by reverse pairs. It always fits in train, and the achieved ratios
  are 0.850 / 0.050 / 0.100 for every seed. With scaffold-only units (the paper's method) the
  largest unit is the 3,271 acyclic reactions, ratios are the same, and 11-21 duplicate groups
  straddle the parts (4-18 test reactions share a group with train). In both variants all big
  units land in train.
- lofo: 4 families with at least 100 reactions (ketoenol 687, Singlet_Carbene_Intra_Disproportionation
  256, 1,3_Insertion_ROR 195, Retroene 173), 3 seeds each = 12 splits; validation is 10 % of the
  remaining reactions (about 1,120-1,175). No reaction is excluded (no duplicate group mixes
  families). Minimum fold size 50 would give 5 families, 150 gives 4, 200 gives 2.

### Code changes

- `train.py`: loop variable no longer shadows the run name; `meta.json` written at start
  (`running`) and finalised (`completed` or `failed` with the error); paths relative to the
  repository root. `baseline_mean.py`: same status handling and paths.
- New `src/run_batch.py` (parallel jobs, skip completed, `--retry-failed` keeps failed dirs as
  `<name>__failed_<UTC>`), `analysis/make_figures.py` and `analysis/style.py`
  (`results/figures/family_sizes.{pdf,png}`).

### Smoke test and timing on real data (runs in /tmp, not kept)

- 100 real reactions (80/10/10), 2 epochs: all output files written and well-formed, status
  `completed`, 6 s wall time.
- Full `random_seed0.json` (20,274 / 1,192 / 2,386 rows), 2 epochs, nothing else running:

| set-up | featurisation (s) | epoch 1 (s) | epoch 2 (s) | projected 50-epoch run |
|---|---|---|---|---|
| 1 run, 4 threads | 9.4 | 12.8 | 10.9 | about 9.5 min |
| 1 run, 1 thread | 9.5 | 21.3 | 19.5 | about 16.7 min |
| 4 runs at once via `run_batch.py`, 1 thread each | 9.6-10.1 | 22.9-25.1 | 21.4-24.2 | about 19.6 min each, 4 in parallel |

  Projection = featurisation + epoch 1 + 49 x epoch 2 + about 15 s for imports and prediction.
  Four 1-thread jobs at a time give about 4.9 min per run of throughput against 9.5 min for
  sequential 4-thread runs. With the proposed splits there are 27 runs (5 random, 5
  random_ungrouped, 5 scaffold, 12 LOFO): about 2.3 h with 4 x 1 thread, about 4.3 h
  sequentially with 4 threads. LOFO runs have twice the validation set of the random runs, so
  they may be a few per cent slower. Memory was not measured.

Full pytest suite at the end of the session: `113 passed` in about 56 s.
