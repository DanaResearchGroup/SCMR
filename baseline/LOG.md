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

## 2026-12-20 (00:40 UTC): reaction types, leave-one-type-out regime, LOFO leakage fix

### Why

Only 1,481 of the 11,926 reactions carry an RMG family label, so LOFO has 4 folds of at least
100 reactions, and unlabelled reactions with exactly the bond changes of a test family stayed in
training. Proposed design (awaiting confirmation; both regimes are built so that one can be
dropped later): main test = leave one reaction type out (`loto`), types from the bond changes at
level L3 in mode `kekule_min` (`results/bond_change/SUMMARY.md`); secondary test = LOFO with the
leakage fix below.

### Code

- New `data/bond_changes.py`: the bond-change and key functions, moved unchanged from
  `analysis/bond_change_groups.py`, which now imports them. Check: md5 of all six files in
  `results/bond_change/` is identical before and after the refactor, both on the old
  `reactions.csv` and on the new one with the added columns.
- `prepare.py`, step 7 (nothing dropped): columns `rxn_type` (T01, T02, ... by decreasing number
  of reactions, ties by key), `rxn_type_key` (L3 key) and `rxn_change_key` (L1 key) after
  `family`, equal on both directions of a reaction; `results/reaction_type_counts.csv`; a
  `reaction_types` entry in `prep_report.json` and a "Reaction types" section in the data card.
  The other columns of `reactions.csv` are unchanged (checked against the previous file). The
  keys equal those in `results/bond_change/reaction_types.csv` for all 11,926 reactions.
  Preparation takes about 10 s.
- `make_splits.py`: regime `loto` (config `loto_seeds`, `loto_min_type_size`, `loto_test_types`;
  validation as in LOFO, `lofo_val_*`), `results/loto_folds.csv`; LOFO option
  `lofo_exclude_same_bond_change` (on): reactions outside the test family whose L1 key equals
  that of any test-family reaction are excluded. Split files gain `test_type` and
  `test_type_key` (null outside `loto`). `--check` verifies for `loto` that the test set is
  exactly the type and that no reaction of the type is elsewhere, and for LOFO with the option
  that no train or val reaction shares an L1 key with the test family.
- `common.py`, `train.py`, `baseline_mean.py`: regime `loto`; predictions gain `rxn_type`;
  `meta.json` gains `test_family`, `test_type`, `test_type_key`, `pid`, `hostname`. New config
  `configs/cgr_loto.yaml` (same model settings as the other `cgr_*` configs).
- `run_batch.py`: a `running` directory whose process is gone (other hostname, or same hostname
  and PID not alive or started after the run) is stale; `--retry-failed` renames and reruns it
  like a failed run. A directory whose process is alive, or without a recorded PID, is never
  touched.
- `tests/data/tiny_reactions.csv` regenerated with the three new columns (computed by the same
  code); its other columns and `tiny_split.json` are unchanged.

### Splits regenerated

`prepare.py`, then `make_splits.py --force`, then `--check`: 96 of 96 split files pass. The
split files committed before were a proposal only; no model had been trained on them.

- random, random_ungrouped, scaffold (15 files): train/val/test lists identical to the committed
  ones; only `reactions_sha256`, `created_utc` and the new null fields `test_type`,
  `test_type_key` changed.
- LOFO (12 files): with the option off, the lists are identical to the committed ones (checked).
  With it on, the excluded reactions are (all unlabelled, none from a duplicate group):

| family | test | L1 keys in family | excluded (same bond change) | train | val |
|---|---:|---:|---:|---:|---:|
| ketoenol | 687 | 20 | 21 | 10,097 | 1,121 |
| Singlet_Carbene_Intra_Disproportionation | 256 | 16 | 174 | 10,347 | 1,149 |
| 1,3_Insertion_ROR | 195 | 5 | 295 | 10,293 | 1,143 |
| Retroene | 173 | 23 | 50 | 10,533 | 1,170 |

  These counts agree with the independent count in `results/bond_change/summary.json`
  (`family_agreement`, L1: unlabelled plus other-labelled reactions sharing any key).
- LOTO (69 files): 23 types with at least 100 reactions (10,624 reactions, 89.1 %), 3 seeds each;
  no reaction excluded (no duplicate group has two types). Sizes in reactions (equal for the
  three seeds; the validation sets differ):

| type | key | test | train | val |
|---|---|---:|---:|---:|
| T01 | `XH:b1f1 XX:b0f1c1` | 1,935 | 8,992 | 999 |
| T02 | `XH:b1f1 XX:b0f0c2` | 1,126 | 9,720 | 1,080 |
| T03 | `XH:b1f1 XX:b0f1` | 917 | 9,909 | 1,100 |
| T04 | `XX:b1f1c2` | 774 | 10,037 | 1,115 |
| T05 | `XX:b1f2c1` | 704 | 10,100 | 1,122 |
| T06 | `XH:b1f1 XX:b0f1c3` | 538 | 10,250 | 1,138 |
| T07 | `HH:b0f1 XH:b2f0 XX:b0f0c1` | 507 | 10,278 | 1,141 |
| T08 | `XH:b1f1 XX:b0f2c2` | 430 | 10,347 | 1,149 |
| T09 | `XX:b1f2` | 412 | 10,363 | 1,151 |
| T10 | `XX:b0f2c2` | 404 | 10,370 | 1,152 |
| T11 | `XX:b1f1` | 377 | 10,395 | 1,154 |
| T12 | `XH:b1f1 XX:b1f1` | 343 | 10,425 | 1,158 |
| T13 | `XH:b1f1 XX:b0f0c1` | 308 | 10,457 | 1,161 |
| T14 | `XH:b1f1 XX:b0f0c4` | 298 | 10,466 | 1,162 |
| T15 | `XH:b1f1` | 254 | 10,505 | 1,167 |
| T16 | `HH:b0f1 XH:b2f0 XX:b1f0c2` | 222 | 10,534 | 1,170 |
| T17 | `XH:b1f1 XX:b0f1c2` | 215 | 10,540 | 1,171 |
| T18 | `XX:b1f2c3` | 179 | 10,573 | 1,174 |
| T19 | `XH:b1f1 XX:b1f1c2` | 163 | 10,587 | 1,176 |
| T20 | `XX:b1f1c1` | 160 | 10,590 | 1,176 |
| T21 | `XX:b0f1c3` | 136 | 10,611 | 1,179 |
| T22 | `XH:b1f1 XX:b0f0c3` | 112 | 10,633 | 1,181 |
| T23 | `XX:b0f1c1` | 110 | 10,635 | 1,181 |

Runs with the proposed splits: 5 random + 5 random_ungrouped + 5 scaffold + 12 LOFO + 69 LOTO =
96 Chemprop runs (about 8 h with 4 x 1 thread), plus 96 mean-baseline runs.

### Smoke test on real data (runs in /tmp, not kept)

`train.py --config configs/cgr_loto.yaml --split splits/loto_T01_seed0.json --seed 0 --epochs 2`
and `baseline_mean.py` on the same split: both `completed`; predictions have the new column
order, test rows are all of type T01, no T01 reaction among the validation rows; `meta.json`
holds `test_type` T01 and its key. The epoch times (61 s and 78 s) were measured while other
processes loaded the machine (load average about 4) and are not representative.

Full pytest suite at the end of the session: `176 passed` in about 83 s.

## 2026-12-20 (15:50 UTC): split design confirmed, mean baseline, sanity checks

### Environment after a restart of the machine

`python -m pytest baseline/tests -q`: `176 passed` in 122 s. `make_splits.py --check`: 96 of 96
split files pass.

### Split design confirmed and frozen

Confirmed: main test = leave-one-type-out (`loto`, the 23 bond-change types with at least 100
reactions), secondary test = leave-one-RMG-family-out (`lofo`, 4 families) with reactions of the
same detailed bond change (L1 key) excluded from training and validation; `random` (reference),
`random_ungrouped` (duplicate-leakage check) and `scaffold` (reproduction check); minimum fold
size 100; validation in LOTO and LOFO = random 10 % of the remaining reactions (by duplicate
group). Reason for LOTO as the main test: only 1,481 of the 11,926 reactions carry an RMG family
label. The 96 split files of the previous entry are now frozen (`make_splits.py --force` is not
to be run again). Still open: whether the approximate reverse rows are used for training (working
assumption: both directions); no CGR training run has been started.

### Mean-barrier baseline (96 runs)

`run_batch.py --mean-baseline --splits 'baseline/splits/*.json' --jobs 4`: 96 completed, 0 failed,
about 1 min. Test metrics in kcal/mol, recomputed from `predictions.csv` by
`analysis/make_figures.py` (agree with every `metrics.json`):

| regime | MAE | RMSE | ± over |
|---|---|---|---|
| random | 24.69 ± 0.44 | 30.45 ± 0.46 | 5 splits |
| random_ungrouped | 24.52 ± 0.29 | 30.21 ± 0.30 | 5 splits |
| scaffold | 25.62 ± 1.44 | 31.57 ± 1.43 | 5 splits |
| lofo, pooled over reactions | 19.06 ± 0.01 | 25.64 ± 0.01 | 3 seeds |
| lofo, average over folds | 20.11 ± 0.00 | 25.47 ± 0.00 | 3 seeds |
| loto, pooled over reactions | 24.42 ± 0.00 | 30.17 ± 0.01 | 3 seeds |
| loto, average over folds | 26.34 ± 0.01 | 31.55 ± 0.01 | 3 seeds |

Per LOFO family (mean over 3 seeds): 1,3_Insertion_ROR 9.79, ketoenol 16.18, Retroene 23.91,
Singlet_Carbene_Intra_Disproportionation 30.55. Per LOTO type: from 19.27 (T02) to 37.32 (T09);
all 23 in `results/loto_per_type.csv`. The standard deviation over seeds is small in the fold
regimes because only the validation set (10 % of the training pool) changes with the seed.

### Sanity checks (split `random_seed0`, seed 0, 4 torch threads each, run alone)

- Overfit 50 reactions (`sanity_overfit50__random_seed0__seed0`, 100 rows, 300 epochs, final
  weights). Criterion: training-row MAE below 0.1 kcal/mol. Result: training-row MAE
  0.011 kcal/mol, final training loss 2.7e-6 (MSE on scaled targets). **Pass.** Test MAE 18.01
  (only 50 training reactions; not a performance number). Run time 49 s.
- Shuffled labels (`sanity_shuffled__random_seed0__seed0`, full training set, default budget).
  Criterion: test MAE not lower than the mean baseline's on the same split by more than
  1 kcal/mol. Result: test MAE 23.96 against 24.18 for `mean__random_seed0` (difference
  -0.22); RMSE 29.80 against 29.92. **Pass.** The training loss fell from 1.00 to 0.40 while
  the validation loss rose from 1.00 to 1.48 (memorising the permuted labels); the selected
  checkpoint is epoch 17 (lowest validation loss, 0.989), whose test predictions have mean
  61.1 and standard deviation 5.2 kcal/mol, i.e. close to a constant.

### Analysis code on real run folders

`python baseline/analysis/make_figures.py` with the 96 mean-baseline runs and the 2 sanity runs:
98 runs used, no warnings, `batch_logs` ignored, CGR regimes "not available yet", all seven
CGR figures skipped with a message, `family_sizes` and `type_sizes` written. Checked against the
run folders: the summary values above, the pooled and fold-averaged LOFO/LOTO values per seed,
the per-fold mean-baseline MAE, the sanity table (train, val, test MAE and the mean-baseline test
MAE of the same split), the family counts (sum 1,481) and the type counts (23 tested, 92 in
total, 11,926 reactions). Nothing had to be changed in the analysis code.

### Timing after the restart

Shuffled-label run, 4 threads, nothing else running: featurisation 9.5 s, epochs 8.9 to 12.8 s,
mean 10.7 s after the first; 548 s in total (50 epochs). The earlier measurement was 10.9 s per
epoch with 4 threads and 21 to 25 s per epoch for four 1-thread jobs side by side (ratio about
2.1). The machine is as fast as before, so four 1-thread jobs are again expected to take about
22 s per epoch, about 20 min per 50-epoch run.

### Known issue: `git_dirty` is always true in batches

`common.git_info` sets `git_dirty` from `git status --porcelain`, which also lists untracked
files. 95 of the 98 runs of this entry record `git_dirty: true` although no tracked file was
modified when they started (commit 341c38f, checked with `git status` before the batch; the
documentation edits of this session were made after both sanity runs had started): the run
folders and `runs/batch_log.tsv` written by earlier jobs are untracked. Only the first three
mean-baseline jobs, started before any run folder existed, record `false`. Not changed yet; with the flag as it is, it cannot tell a real code change
apart from run outputs.

Full pytest suite at the end of the session: `176 passed` in 78 s.

- `git_dirty` in `meta.json` now ignores untracked files (it was true for nearly all mean-baseline and sanity runs only because earlier run folders were untracked). Fixed before any CGR run started.

## 2026-12-20 (17:01 UTC): first CGR batch (random, scaffold, random_ungrouped seeds 0 and 1)

### What ran

12 Chemprop CGR runs, committed configs unchanged (`cgr_random.yaml`, `cgr_scaffold.yaml`, 50
epochs, best-validation-loss checkpoint), commit e8797b1, model seed = split seed, 4 jobs at a
time with 1 torch thread each: `random_seed0..4` and `random_ungrouped_seed0,1` with
`cgr_random.yaml`, `scaffold_seed0..4` with `cgr_scaffold.yaml`. To keep 4 jobs running across
the two configs, the job lists of the three `run_batch.py` invocations were built with
`run_batch.make_jobs` and run through one `run_batch.run_jobs` queue by a throw-away wrapper
outside the repository (same commands, run names, logs and `batch_log.tsv` lines as
`run_batch.py`). Batch wall time 15:52:14 to 16:59:11 UTC (67 min, 3 rounds). 12 completed,
0 failed, no retries. Run time per run 1,233 to 1,406 s (mean epoch 24.3 to 27.8 s). All 12 run
folders have `meta.json` (status completed), `predictions.csv`, `metrics.json` and
`learning_curve.csv`; `metrics.json` agrees with MAE recomputed from `predictions.csv`.
`make_figures.py` rerun afterwards (results/ regenerated, no warnings).

### Per run (test rows, kcal/mol)

| run | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) | mean baseline MAE |
|---|---|---|---|---|---|---|---|
| random_seed0 | 5.537 | 8.740 | 5.293 | 5.782 | 48 | 1257 | 24.18 |
| random_seed1 | 5.302 | 8.428 | 5.110 | 5.493 | 44 | 1247 | 24.47 |
| random_seed2 | 5.266 | 8.553 | 5.070 | 5.463 | 48 | 1251 | 24.50 |
| random_seed3 | 5.378 | 8.392 | 5.222 | 5.533 | 48 | 1233 | 25.11 |
| random_seed4 | 5.364 | 8.413 | 5.214 | 5.513 | 47 | 1353 | 25.18 |
| random_ungrouped_seed0 | 5.565 | 8.944 | 5.545 | 5.585 | 40 | 1406 | 24.56 |
| random_ungrouped_seed1 | 5.653 | 8.420 | 5.437 | 5.869 | 28 | 1382 | 24.11 |
| scaffold_seed0 | 7.311 | 10.363 | 7.413 | 7.208 | 31 | 1323 | 24.59 |
| scaffold_seed1 | 8.362 | 11.964 | 8.510 | 8.214 | 49 | 1355 | 25.79 |
| scaffold_seed2 | 8.170 | 12.024 | 8.151 | 8.190 | 29 | 1336 | 27.50 |
| scaffold_seed3 | 8.786 | 12.498 | 8.177 | 9.394 | 42 | 1367 | 26.37 |
| scaffold_seed4 | 7.592 | 10.570 | 6.810 | 8.374 | 23 | 1382 | 23.87 |

Best epoch is 0-based (epochs 0 to 49), as in `learning_curve.csv` and the checkpoint name.

### Per regime (mean ± s.d. over splits, from `results/summary.csv`)

| regime | runs | MAE | RMSE | fwd MAE | rev MAE | within 1 / 2 / 5 | mean baseline MAE |
|---|---|---|---|---|---|---|---|
| random | 5 | 5.37 ± 0.10 | 8.51 ± 0.15 | 5.18 ± 0.09 | 5.56 ± 0.13 | 0.18 / 0.34 / 0.66 | 24.69 ± 0.44 |
| scaffold | 5 | 8.04 ± 0.59 | 11.48 ± 0.95 | 7.81 ± 0.69 | 8.28 ± 0.78 | 0.11 / 0.21 / 0.46 | 25.62 ± 1.44 |
| random_ungrouped | 2 (seeds 0, 1) | 5.61 ± 0.06 | 8.68 ± 0.37 | 5.49 ± 0.08 | 5.73 ± 0.20 | 0.16 / 0.32 / 0.64 | 24.52 ± 0.29 (5 splits) |

**Scaffold reproduction check (fixed in advance).** Published: 5.07 (default settings, first
fold) and 4.07 (final model, no transfer learning). Criterion: reproduced if the mean scaffold
MAE ≤ 5.57; below about 3.6 a leakage warning. Result: 8.04 ± 0.59 (range 7.31 to 8.79).
**Not reproduced** (2.47 above the threshold; every single split is above it). No leakage
warning. Not investigated in this entry.

**random vs random_ungrouped, paired by seed** (ungrouped minus grouped test MAE): seed 0
+0.03, seed 1 +0.35, mean +0.19. The ungrouped split is not easier on these two seeds. Its
split check records only 10 and 11 duplicate groups shared between train and test (5 to 6
train/val), so the check has little leverage at this duplicate rate.

### Figures (looked at)

- `parity_random.png`, `parity_scaffold.png`: points along the diagonal, wider scatter for
  scaffold; slight upward bias for true barriers below about 10 kcal/mol (predictions around
  5 to 10); a handful of large misses at high barriers (e.g. rxn005287_f, true 166.7, predicted
  87; listed in `worst_reactions.csv`). 545 of 28,638 test rows over the 12 runs have
  |error| > 30. Nothing that looks like a data or plotting bug.
- `learning_curves.png` (seed 0 of each regime): training loss still falling log-linearly at
  epoch 49 (about 0.007 scaled MSE, i.e. near memorisation); validation loss flat from about
  epoch 25 to 30. The best epoch is late in the random runs (44 to 48) but the validation loss
  falls only a few percent after epoch 30 (seed 0: 0.094 at epoch 30, 0.088 best);
  `scaffold_seed1` has its minimum at the last epoch (49), the other scaffold runs at 23 to 42.
  No curve is still falling steeply at epoch 50.
- `error_histogram.png` (cumulative): consistent with the table; scaffold below random at all
  error levels.

### Note: `git_dirty` true again for 8 of 12 runs

The first four runs record `git_dirty: false`; the eight started after the first round record
`true`. Cause: `baseline/runs/batch_log.tsv` is a tracked file, and the batch appended to it when
the first four jobs finished. No source, config or split file was modified (checked with
`git status` after the batch: only `runs/batch_log.tsv` and the regenerated `results/` files).

- `git_dirty` was true for 8 of the 12 runs of the first CGR batch only because `runs/batch_log.tsv` (tracked) had been appended to; no source, config or split file was modified (all 12 ran at commit e8797b1). From the next batch on, the flag ignores `baseline/runs`, `baseline/results` and `LOG.md`.

## 2026-12-20 (18:00 UTC): diagnostics of the scaffold reproduction gap

The scaffold criterion (MAE ≤ 5.57) was missed (8.04 ± 0.59). As the plan requires, the cause was
looked for before going on. Everything is in `baseline/diagnostics/` (scripts, split files, one
diagnostic config, run folders, `REPORT.md`); the headline configs, splits, code and runs are
unchanged, and no diagnostic number enters `baseline/results/`.

Runs (8 in total, frozen code, 1 torch thread each, 2 at a time, 17:06 to 17:55 UTC, all
completed): `scaffold_only_seed0/1` with `cgr_scaffold.yaml`; the Chemprop benchmark RDB7 split
(model seeds 0, 1) with `cgr_random.yaml`; `scaffold_seed0..3` with the diagnostic config
`cgr_scaffold_v1defaults.yaml` (mean aggregation, V1 atom features, batch 50, 30 epochs; the
hypothesis and the 0.5 criterion were written down before these runs).

Results (test MAE, kcal/mol):

| test | result | headline on the same seeds |
|---|---|---|
| scaffold-only units, seeds 0, 1 | 7.82, 8.15 | 7.31, 8.36 |
| Chemprop benchmark RDB7 split, model seeds 0, 1 | 5.57, 5.33 | random split 5.37 ± 0.10 |
| Chemprop v1 defaults, scaffold seeds 0-3 | 6.89, 8.28, 8.07, 8.30 (mean 7.89) | 7.31, 8.36, 8.17, 8.79 (mean 8.16) |

Findings without training: the scaffold test sets never contain acyclic reactants (that unit
is always in training) and their reactions are harder in distribution (random-split error on
the same reactions 6.35 on average, 5.42 to 7.06 per fold, against 5.37 overall); the scaffold
penalty on top is 1.3 to 2.2 (mean 1.7) and the fold spread follows the in-distribution
difficulty. Validation and test errors agree (8.15 and 8.04). Featurisation with explicit H,
target scaling, reverse rows and checkpoint selection were checked; no bug found.

The benchmark archive (Zenodo 10078142, `data.tar.gz`, 1.63 GB, md5 verified) holds data only,
no results; its `barriers_rdb7` folder has our 23,852 rows with identical barriers and a random
80:10:10 split by reaction (both directions together, every test scaffold also in training),
not a scaffold split. Its published test MAE could not be obtained from the record.

Conclusion (details and what is measured versus inferred in `diagnostics/REPORT.md`): no sign
of a pipeline bug; unit definition no effect; v1 defaults about -0.3. The remaining gap to 5.07
is most likely pretraining (not tested) plus the choice of a single fold. The scaffold criterion
stays not met; the headline numbers are unchanged.

Test suite: `176 passed`.

## 2026-12-20 (19:37 UTC): second CGR batch (random_ungrouped seeds 2 to 4, LOFO 4 families × 3 seeds)

### What ran

15 Chemprop CGR runs, committed configs unchanged, commit 8ed6a54, model seed = split seed,
4 jobs at a time with 1 torch thread each, 50 epochs, best-validation-loss checkpoint:
`random_ungrouped_seed2..4` with `cgr_random.yaml`; `lofo_<family>_seed0..2` for
1,3_Insertion_ROR, Retroene, Singlet_Carbene_Intra_Disproportionation and ketoenol with
`cgr_lofo.yaml`. As in the first batch, both job lists were built with `run_batch.make_jobs`
and run through one `run_batch.run_jobs` queue by a throw-away wrapper outside the repository
(same commands, run names, logs and `batch_log.tsv` lines; dry run checked first). Batch wall
time 18:01:33 to 19:35:40 UTC (94 min, 4 rounds). 15 completed, 0 failed, no retries. Run time
per run 1,254 to 1,553 s (mean epoch 24.8 to 30.8 s). All 15 run folders have `meta.json`
(status completed, `git_dirty: false`), `predictions.csv`, `metrics.json` and
`learning_curve.csv`; MAE, RMSE and forward/reverse MAE recomputed from `predictions.csv` agree
with `metrics.json`. `make_figures.py` rerun afterwards (results/ regenerated; only note: LOTO
CGR runs not available yet).

### Per run (test rows, kcal/mol; best epoch 0-based)

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| random_ungrouped_seed2 | 2386 | 5.629 | 8.723 | 5.355 | 5.904 | 38 | 1254 |
| random_ungrouped_seed3 | 2386 | 5.478 | 8.316 | 5.237 | 5.720 | 23 | 1302 |
| random_ungrouped_seed4 | 2386 | 5.341 | 8.496 | 5.109 | 5.573 | 41 | 1281 |
| lofo_1_3_Insertion_ROR_seed0 | 390 | 7.938 | 9.406 | 7.675 | 8.201 | 44 | 1357 |
| lofo_1_3_Insertion_ROR_seed1 | 390 | 13.018 | 14.540 | 16.306 | 9.730 | 44 | 1393 |
| lofo_1_3_Insertion_ROR_seed2 | 390 | 11.854 | 13.123 | 12.407 | 11.300 | 48 | 1419 |
| lofo_Retroene_seed0 | 346 | 15.566 | 17.675 | 14.390 | 16.742 | 42 | 1458 |
| lofo_Retroene_seed1 | 346 | 15.074 | 17.815 | 15.423 | 14.726 | 42 | 1446 |
| lofo_Retroene_seed2 | 346 | 13.084 | 15.039 | 12.376 | 13.792 | 45 | 1553 |
| lofo_Singlet_Carbene_seed0 | 512 | 10.381 | 13.438 | 6.787 | 13.976 | 37 | 1517 |
| lofo_Singlet_Carbene_seed1 | 512 | 12.189 | 16.442 | 9.087 | 15.292 | 47 | 1498 |
| lofo_Singlet_Carbene_seed2 | 512 | 9.576 | 12.936 | 6.370 | 12.783 | 41 | 1538 |
| lofo_ketoenol_seed0 | 1374 | 10.829 | 13.546 | 12.076 | 9.581 | 49 | 1383 |
| lofo_ketoenol_seed1 | 1374 | 9.936 | 12.628 | 9.630 | 10.242 | 43 | 1356 |
| lofo_ketoenol_seed2 | 1374 | 9.897 | 12.920 | 10.258 | 9.537 | 45 | 1364 |

(Singlet_Carbene = Singlet_Carbene_Intra_Disproportionation.)

### LOFO per family (from `results/lofo_per_family.csv`)

| family | test reactions (rows) | CGR MAE mean ± s.d. (3 seeds) | fwd / rev MAE | mean-barrier MAE | ratio to random CGR (5.37) |
|---|---|---|---|---|---|
| Retroene | 173 (346) | 14.57 ± 1.31 | 14.06 / 15.09 | 23.91 | 2.71 |
| 1,3_Insertion_ROR | 195 (390) | 10.94 ± 2.66 | 12.13 / 9.74 | 9.79 | 2.04 |
| Singlet_Carbene_Intra_Disproportionation | 256 (512) | 10.72 ± 1.34 | 7.41 / 14.02 | 30.55 | 2.00 |
| ketoenol | 687 (1374) | 10.22 ± 0.53 | 10.65 / 9.79 | 16.18 | 1.90 |

LOFO pooled (from `results/summary.md`, mean ± s.d. over 3 seeds): weighted by reactions
11.00 ± 0.49 (RMSE 13.79 ± 0.63; mean barrier 19.06); averaged over families 11.61 ± 0.82
(RMSE 14.13 ± 1.07; mean barrier 20.11). By direction, reactions-weighted: forward
10.69 ± 0.59, reverse 11.31 ± 0.39.

Observations: on 1,3_Insertion_ROR the CGR model (10.94) is worse than the mean-barrier
baseline (9.79), with a large seed spread (7.94 to 13.02; forward MAE 7.68 to 16.31); the
other three families are well below their baseline. For Singlet_Carbene the reverse error is
about twice the forward error. Not investigated in this entry.

### random vs random_ungrouped, paired by seed (ungrouped minus grouped test MAE)

| seed | random | random_ungrouped | difference |
|---|---|---|---|
| 0 | 5.537 | 5.565 | +0.028 |
| 1 | 5.302 | 5.653 | +0.351 |
| 2 | 5.266 | 5.629 | +0.363 |
| 3 | 5.378 | 5.478 | +0.101 |
| 4 | 5.364 | 5.341 | −0.023 |

Mean +0.164, s.d. 0.182 (ddof 1). random_ungrouped over 5 splits: 5.53 ± 0.13 (random
5.37 ± 0.10). The ungrouped split is not easier; if anything slightly harder.

### Figure looked at

`per_fold_error_lofo.png`: four bars with seed s.d. error bars, mean-barrier diamonds and the
random-split line at 5.37; values match the table. The 1,3_Insertion_ROR diamond lies inside
its CGR bar (baseline below the CGR mean), as in the data. Nothing that looks like a plotting
or data bug.

## 2026-12-20 (21:06 UTC): third CGR batch (LOTO types T01 to T05 × 3 seeds)

### What ran

15 Chemprop CGR runs with `cgr_loto.yaml` on `loto_T01..T05_seed0..2` (leave-one-reaction-type-out),
committed config and splits unchanged, commit c839426, model seed = split seed, run with
`run_batch.py --jobs 4 --threads-per-job 1` (50 epochs, best-validation-loss checkpoint; dry run
checked first: exactly these 15 jobs, all new). Batch wall time 19:38:46 to 21:03:37 UTC (85 min,
4 rounds). 15 completed, 0 failed, no retries. Run time per run 1,182 to 1,345 s (mean epoch 23.3
to 26.6 s). All 15 run folders have `meta.json` (status completed, `git_dirty: false`),
`predictions.csv`, `metrics.json` and `learning_curve.csv`; MAE, RMSE and forward/reverse MAE
recomputed from `predictions.csv` agree exactly with `metrics.json`; test rows contain only the
left-out type. `make_figures.py` rerun afterwards (results/ regenerated; note: 54 of 69 LOTO CGR
runs missing, T06 to T23, as expected).

### Per run (test rows, kcal/mol; best epoch 0-based)

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| loto_T01_seed0 | 3870 | 8.674 | 11.485 | 8.686 | 8.662 | 46 | 1214 |
| loto_T01_seed1 | 3870 | 9.238 | 12.045 | 8.581 | 9.895 | 44 | 1187 |
| loto_T01_seed2 | 3870 | 9.106 | 11.757 | 8.894 | 9.319 | 40 | 1215 |
| loto_T02_seed0 | 2252 | 11.703 | 14.670 | 11.558 | 11.849 | 46 | 1345 |
| loto_T02_seed1 | 2252 | 11.521 | 14.398 | 11.498 | 11.545 | 43 | 1250 |
| loto_T02_seed2 | 2252 | 11.013 | 13.879 | 10.600 | 11.425 | 41 | 1199 |
| loto_T03_seed0 | 1834 | 8.390 | 11.504 | 7.647 | 9.134 | 45 | 1182 |
| loto_T03_seed1 | 1834 | 8.214 | 11.051 | 5.901 | 10.527 | 39 | 1196 |
| loto_T03_seed2 | 1834 | 8.075 | 11.212 | 6.163 | 9.988 | 38 | 1246 |
| loto_T04_seed0 | 1548 | 12.200 | 15.345 | 13.079 | 11.320 | 40 | 1315 |
| loto_T04_seed1 | 1548 | 11.816 | 15.385 | 12.439 | 11.193 | 36 | 1292 |
| loto_T04_seed2 | 1548 | 12.215 | 15.510 | 12.599 | 11.830 | 33 | 1287 |
| loto_T05_seed0 | 1408 | 12.963 | 16.992 | 12.930 | 12.996 | 49 | 1336 |
| loto_T05_seed1 | 1408 | 12.921 | 16.803 | 12.855 | 12.986 | 43 | 1322 |
| loto_T05_seed2 | 1408 | 12.585 | 16.652 | 11.910 | 13.260 | 46 | 1338 |

### LOTO per type (from `results/loto_per_type.csv`)

| type | bond-change key | test reactions (rows) | CGR MAE mean ± s.d. (3 seeds) | fwd / rev MAE | mean-barrier MAE | ratio to random CGR (5.37) |
|---|---|---|---|---|---|---|
| T01 | XH:b1f1 XX:b0f1c1 | 1935 (3870) | 9.01 ± 0.29 | 8.72 / 9.29 | 19.75 | 1.68 |
| T02 | XH:b1f1 XX:b0f0c2 | 1126 (2252) | 11.41 ± 0.36 | 11.22 / 11.61 | 19.27 | 2.13 |
| T03 | XH:b1f1 XX:b0f1 | 917 (1834) | 8.23 ± 0.16 | 6.57 / 9.88 | 29.83 | 1.53 |
| T04 | XX:b1f1c2 | 774 (1548) | 12.08 ± 0.23 | 12.71 / 11.45 | 22.50 | 2.25 |
| T05 | XX:b1f2c1 | 704 (1408) | 12.82 ± 0.21 | 12.57 / 13.08 | 24.59 | 2.39 |

Observations: on every one of the five types the CGR model is well below the mean-barrier
baseline (roughly 40 to 70 % of it) and 1.5 to 2.4 times the random-split MAE. The seed spread is
small (s.d. 0.16 to 0.36), much smaller than in LOFO. For T03 the reverse error is about 1.5 times
the forward error. Not investigated in this entry.

### Figure looked at

`per_fold_error_loto.png`: five bars (T05, T04, T02, T01, T03 from worst to best) with seed s.d.
error bars, mean-barrier diamonds and the random-split line at 5.37; values match the table.

## 2026-12-20 (23:02 UTC): fourth CGR batch (LOTO types T06 to T11 × 3 seeds)

### What ran

18 Chemprop CGR runs with `cgr_loto.yaml` on `loto_T06..T11_seed0..2` (leave-one-reaction-type-out),
committed config and splits unchanged, commit a990cf6, model seed = split seed, run with
`run_batch.py --jobs 4 --threads-per-job 1` (50 epochs, best-validation-loss checkpoint; dry run
checked first: exactly these 18 jobs, all new; no other training process was running). Batch wall
time 21:06:47 to 22:59:50 UTC (113 min, 5 rounds, the last with 2 jobs). 18 completed, 0 failed,
no retries. Run time per run 1,246 to 1,413 s (mean epoch 24.6 to 27.9 s). All 18 run folders have
`meta.json` (status completed, `git_dirty: false`), `predictions.csv`, `metrics.json` and
`learning_curve.csv` (50 epochs); MAE, RMSE and forward/reverse MAE recomputed from
`predictions.csv` agree with `metrics.json` (to 1e-6); test rows contain only the left-out type.
`make_figures.py` rerun afterwards (results/ regenerated; note: 36 of 69 LOTO CGR runs missing,
T12 to T23, as expected).

### Per run (test rows, kcal/mol; best epoch 0-based)

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| loto_T06_seed0 | 1076 | 13.274 | 16.070 | 12.512 | 14.036 | 46 | 1413 |
| loto_T06_seed1 | 1076 | 13.103 | 16.058 | 13.107 | 13.098 | 48 | 1386 |
| loto_T06_seed2 | 1076 | 12.577 | 15.031 | 11.771 | 13.383 | 38 | 1383 |
| loto_T07_seed0 | 1014 | 11.003 | 13.581 | 9.884 | 12.122 | 47 | 1389 |
| loto_T07_seed1 | 1014 | 10.131 | 12.906 | 9.167 | 11.094 | 40 | 1341 |
| loto_T07_seed2 | 1014 | 9.588 | 12.060 | 9.228 | 9.949 | 45 | 1317 |
| loto_T08_seed0 | 860 | 10.348 | 13.905 | 11.303 | 9.392 | 44 | 1354 |
| loto_T08_seed1 | 860 | 10.379 | 13.686 | 11.328 | 9.430 | 36 | 1342 |
| loto_T08_seed2 | 860 | 10.166 | 13.362 | 11.083 | 9.249 | 49 | 1317 |
| loto_T09_seed0 | 824 | 13.501 | 19.183 | 11.383 | 15.619 | 40 | 1375 |
| loto_T09_seed1 | 824 | 12.195 | 18.376 | 9.885 | 14.505 | 41 | 1388 |
| loto_T09_seed2 | 824 | 14.729 | 19.747 | 13.830 | 15.629 | 48 | 1363 |
| loto_T10_seed0 | 808 | 17.154 | 21.461 | 20.004 | 14.304 | 48 | 1362 |
| loto_T10_seed1 | 808 | 14.256 | 18.290 | 15.930 | 12.582 | 37 | 1374 |
| loto_T10_seed2 | 808 | 16.110 | 20.257 | 17.703 | 14.517 | 45 | 1379 |
| loto_T11_seed0 | 754 | 18.103 | 22.475 | 18.745 | 17.462 | 41 | 1342 |
| loto_T11_seed1 | 754 | 18.252 | 23.310 | 18.230 | 18.273 | 42 | 1246 |
| loto_T11_seed2 | 754 | 20.183 | 25.714 | 21.765 | 18.601 | 40 | 1283 |

### LOTO per type (from `results/loto_per_type.csv`)

| type | bond-change key | test reactions (rows) | CGR MAE mean ± s.d. (3 seeds) | fwd / rev MAE | mean-barrier MAE | ratio to random CGR (5.37) |
|---|---|---|---|---|---|---|
| T06 | XH:b1f1 XX:b0f1c3 | 538 (1076) | 12.98 ± 0.36 | 12.46 / 13.51 | 20.00 | 2.42 |
| T07 | HH:b0f1 XH:b2f0 XX:b0f0c1 | 507 (1014) | 10.24 ± 0.71 | 9.43 / 11.06 | 30.79 | 1.91 |
| T08 | XH:b1f1 XX:b0f2c2 | 430 (860) | 10.30 ± 0.11 | 11.24 / 9.36 | 19.32 | 1.92 |
| T09 | XX:b1f2 | 412 (824) | 13.48 ± 1.27 | 11.70 / 15.25 | 37.32 | 2.51 |
| T10 | XX:b0f2c2 | 404 (808) | 15.84 ± 1.47 | 17.88 / 13.80 | 24.67 | 2.95 |
| T11 | XX:b1f1 | 377 (754) | 18.85 ± 1.16 | 19.58 / 18.11 | 26.78 | 3.51 |

Observations: on all six types the CGR model is below the mean-barrier baseline (about 33 % of it
for T07, 36 % for T09, 53 % for T08, 64 to 70 % for T06, T10 and T11) and 1.9 to 3.5 times the
random-split MAE. T11 (18.85) is the worst type so far (11 of 23 types done). The seed spread for
T09, T10 and T11 (s.d. 1.2 to 1.5) is larger than for T01 to T08 (0.11 to 0.71). Not investigated
in this entry.

### Figure looked at

`per_fold_error_loto.png`: eleven bars (T11, T10, T09, T06, T05, T04, T02, T08, T07, T01, T03 from
worst to best) with seed s.d. error bars, mean-barrier diamonds and the random-split line at 5.37;
values match the table.

## 2026-12-21 (00:39 UTC): fifth CGR batch (LOTO types T12 to T16 × 3 seeds)

### What ran

15 Chemprop CGR runs with `cgr_loto.yaml` on `loto_T12..T16_seed0..2` (leave-one-reaction-type-out),
committed config and splits unchanged, commit 12ad947, model seed = split seed, run with
`run_batch.py --jobs 4 --threads-per-job 1` (50 epochs, best-validation-loss checkpoint; dry run
checked first: exactly these 15 jobs, all new; no other training process was running). Batch wall
time 23:03:11 to 00:36:49 UTC (94 min, 4 rounds, the last with 3 jobs). 15 completed, 0 failed,
no retries, no restart. Run time per run 1,353 to 1,481 s (mean epoch 26.8 to 29.4 s). All 15 run
folders have `meta.json` (status completed, `git_dirty: false`), `predictions.csv`, `metrics.json`
and `learning_curve.csv` (50 epochs); MAE, RMSE and forward/reverse MAE recomputed from
`predictions.csv` agree with `metrics.json` (to 1e-14); test rows contain only the left-out type.
`make_figures.py` rerun afterwards (results/ regenerated; note: 21 of 69 LOTO CGR runs missing,
T17 to T23, as expected).

### Per run (test rows, kcal/mol; best epoch 0-based)

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| loto_T12_seed0 | 686 | 10.587 | 14.583 | 10.666 | 10.508 | 39 | 1376 |
| loto_T12_seed1 | 686 | 9.544 | 12.666 | 9.329 | 9.758 | 43 | 1378 |
| loto_T12_seed2 | 686 | 10.513 | 13.953 | 9.571 | 11.455 | 48 | 1376 |
| loto_T13_seed0 | 616 | 8.654 | 11.849 | 7.893 | 9.416 | 35 | 1373 |
| loto_T13_seed1 | 616 | 8.642 | 11.817 | 7.535 | 9.749 | 48 | 1382 |
| loto_T13_seed2 | 616 | 7.878 | 10.904 | 7.216 | 8.540 | 35 | 1419 |
| loto_T14_seed0 | 596 | 10.222 | 14.008 | 10.590 | 9.854 | 45 | 1404 |
| loto_T14_seed1 | 596 | 11.287 | 15.816 | 10.550 | 12.025 | 41 | 1405 |
| loto_T14_seed2 | 596 | 12.484 | 16.315 | 12.427 | 12.541 | 44 | 1465 |
| loto_T15_seed0 | 508 | 6.572 | 8.871 | 8.296 | 4.848 | 44 | 1463 |
| loto_T15_seed1 | 508 | 7.415 | 9.093 | 7.503 | 7.327 | 48 | 1450 |
| loto_T15_seed2 | 508 | 8.930 | 11.208 | 10.998 | 6.862 | 49 | 1481 |
| loto_T16_seed0 | 444 | 9.399 | 12.711 | 9.647 | 9.150 | 44 | 1354 |
| loto_T16_seed1 | 444 | 9.337 | 12.892 | 9.587 | 9.086 | 48 | 1354 |
| loto_T16_seed2 | 444 | 8.704 | 12.200 | 8.349 | 9.060 | 44 | 1353 |

### LOTO per type (from `results/loto_per_type.csv`)

| type | bond-change key | test reactions (rows) | CGR MAE mean ± s.d. (3 seeds) | fwd / rev MAE | mean-barrier MAE | ratio to random CGR (5.37) |
|---|---|---|---|---|---|---|
| T12 | XH:b1f1 XX:b1f1 | 343 (686) | 10.21 ± 0.58 | 9.86 / 10.57 | 24.79 | 1.90 |
| T13 | XH:b1f1 XX:b0f0c1 | 308 (616) | 8.39 ± 0.44 | 7.55 / 9.23 | 28.99 | 1.56 |
| T14 | XH:b1f1 XX:b0f0c4 | 298 (596) | 11.33 ± 1.13 | 11.19 / 11.47 | 22.54 | 2.11 |
| T15 | XH:b1f1 | 254 (508) | 7.64 ± 1.19 | 8.93 / 6.35 | 29.09 | 1.42 |
| T16 | HH:b0f1 XH:b2f0 XX:b1f0c2 | 222 (444) | 9.15 ± 0.38 | 9.19 / 9.10 | 23.61 | 1.70 |

Observations: on all five types the CGR model is below the mean-barrier baseline (about 26 % of it
for T15, 29 % for T13, 39 to 41 % for T16 and T12, 50 % for T14) and 1.4 to 2.1 times the
random-split MAE. T15 (7.64) is now the best type of the 16 done, T14 (11.33) the worst of this
batch; T11 stays the worst overall. T14 and T15 have a seed s.d. above 1 (1.13, 1.19); for T15 the
forward/reverse gap differs strongly between seeds (reverse 4.85 to 7.33). Not investigated in
this entry.

### Figure looked at

`per_fold_error_loto.png`: sixteen bars (T11, T10, T09, T06, T05, T04, T02, T14, T08, T07, T12,
T16, T01, T13, T03, T15 from worst to best) with seed s.d. error bars, mean-barrier diamonds and
the random-split line at 5.37; values match the table.

## 2026-12-21 (02:16 UTC): sixth CGR batch (LOTO types T17 to T21 × 3 seeds)

### What ran

15 Chemprop CGR runs with `cgr_loto.yaml` on `loto_T17..T21_seed0..2` (leave-one-reaction-type-out),
committed config and splits unchanged, commit 1b4eb86, model seed = split seed, run with
`run_batch.py --jobs 4 --threads-per-job 1` (50 epochs, best-validation-loss checkpoint; dry run
checked first: exactly these 15 jobs, all new; no other training process was running). Batch wall
time 00:40:25 to 02:15:25 UTC (95 min, 4 rounds, the last with 3 jobs). 15 completed, 0 failed,
no retries, no restart. Run time per run 1,309 to 1,562 s (mean epoch 25.9 to 30.9 s). All 15 run
folders have `meta.json` (status completed, `git_dirty: false`), `predictions.csv`, `metrics.json`
and `learning_curve.csv` (50 epochs); MAE, RMSE and forward/reverse MAE recomputed from
`predictions.csv` agree exactly with `metrics.json`; test rows contain only the left-out type; the
checkpoint epoch equals the epoch of minimum validation loss in `learning_curve.csv`.
`make_figures.py` rerun afterwards (results/ regenerated; note: 6 of 69 LOTO CGR runs missing,
T22 and T23, as expected).

### Per run (test rows, kcal/mol; best epoch 0-based)

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| loto_T17_seed0 | 430 | 9.567 | 12.410 | 8.424 | 10.710 | 47 | 1428 |
| loto_T17_seed1 | 430 | 10.381 | 13.770 | 9.075 | 11.686 | 42 | 1434 |
| loto_T17_seed2 | 430 | 10.232 | 14.191 | 8.805 | 11.659 | 43 | 1415 |
| loto_T18_seed0 | 358 | 12.013 | 15.715 | 11.194 | 12.832 | 46 | 1407 |
| loto_T18_seed1 | 358 | 11.481 | 14.965 | 11.212 | 11.750 | 47 | 1539 |
| loto_T18_seed2 | 358 | 11.170 | 14.722 | 10.845 | 11.495 | 49 | 1562 |
| loto_T19_seed0 | 326 | 12.289 | 15.573 | 10.252 | 14.326 | 34 | 1522 |
| loto_T19_seed1 | 326 | 10.666 | 13.807 | 10.888 | 10.444 | 47 | 1518 |
| loto_T19_seed2 | 326 | 11.229 | 14.539 | 10.589 | 11.869 | 43 | 1399 |
| loto_T20_seed0 | 320 | 13.455 | 17.256 | 10.750 | 16.161 | 36 | 1374 |
| loto_T20_seed1 | 320 | 16.089 | 20.961 | 11.187 | 20.991 | 40 | 1415 |
| loto_T20_seed2 | 320 | 12.764 | 17.709 | 7.663 | 17.865 | 42 | 1411 |
| loto_T21_seed0 | 272 | 16.774 | 21.844 | 20.994 | 12.555 | 48 | 1313 |
| loto_T21_seed1 | 272 | 15.680 | 20.199 | 19.503 | 11.856 | 45 | 1324 |
| loto_T21_seed2 | 272 | 16.677 | 21.779 | 22.305 | 11.049 | 45 | 1309 |

### LOTO per type (from `results/loto_per_type.csv`)

| type | bond-change key | test reactions (rows) | CGR MAE mean ± s.d. (3 seeds) | fwd / rev MAE | mean-barrier MAE | ratio to random CGR (5.37) |
|---|---|---|---|---|---|---|
| T17 | XH:b1f1 XX:b0f1c2 | 215 (430) | 10.06 ± 0.43 | 8.77 / 11.35 | 28.97 | 1.87 |
| T18 | XX:b1f2c3 | 179 (358) | 11.55 ± 0.43 | 11.08 / 12.03 | 22.40 | 2.15 |
| T19 | XH:b1f1 XX:b1f1c2 | 163 (326) | 11.39 ± 0.82 | 10.58 / 12.21 | 21.47 | 2.12 |
| T20 | XX:b1f1c1 | 160 (320) | 14.10 ± 1.75 | 9.87 / 18.34 | 31.34 | 2.63 |
| T21 | XX:b0f1c3 | 136 (272) | 16.38 ± 0.61 | 20.93 / 11.82 | 35.72 | 3.05 |

Observations: on all five types the CGR model is below the mean-barrier baseline (35 % of it for
T17, 45 to 46 % for T20 and T21, 52 to 53 % for T18 and T19) and 1.9 to 3.1 times the random-split
MAE. T21 (16.38) is now the second-worst type of the 21 done, after T11 (18.85); T20 (14.10) is
fourth-worst. Both have a large forward/reverse gap in the same direction on every seed: T20 worse
in reverse (16.2 to 21.0 vs 7.7 to 11.2 forward), T21 worse in forward (19.5 to 22.3 vs 11.0 to
12.6 reverse). T20 has the largest seed s.d. of this batch (1.75; seed 1 at 16.09). Not
investigated in this entry.

### Figure looked at

`per_fold_error_loto.png`: twenty-one bars (T11, T21, T10, T20, T09, T06, T05, T04, T18, T02, T19,
T14, T08, T07, T12, T17, T16, T01, T13, T03, T15 from worst to best) with seed s.d. error bars,
mean-barrier diamonds and the random-split line at 5.37; values match the table.

## 2026-12-21 (03:14 UTC): last CGR batch (LOTO T22, T23), analysis and write-up

### What ran

6 Chemprop CGR runs with `cgr_loto.yaml` on `loto_T22_seed0..2` and `loto_T23_seed0..2`,
committed config and splits unchanged, commit 03e0c14, model seed = split seed,
`run_batch.py --jobs 4 --threads-per-job 1` (dry run checked first: exactly these 6 jobs, all
new; no other training process was running). Batch wall time 02:17:38 to 03:04:03 UTC (2
rounds). 6 completed, 0 failed, no retries. Run time per run 1,331 to 1,473 s. All 6 run folders
have `meta.json` (status completed), `predictions.csv`, `metrics.json` and `learning_curve.csv`
(50 epochs); test MAE recomputed from `predictions.csv` equals `metrics.json`; test rows contain
only the left-out type.

`git_dirty` is `false` for the four runs that started at 02:17 and `true` for
`loto_T23_seed1` and `loto_T23_seed2`, which started at 02:41. Cause: while the batch ran,
tracked files under `baseline/analysis/` and `baseline/tests/` were edited (the analysis changes
of this entry). Nothing under `baseline/src/`, `baseline/configs/`, `baseline/splits/` or
`baseline/data/` was modified (checked with `git diff --stat` after the batch), and the split
and data sha256 in `meta.json` match. The runs were not repeated.

| run | test rows | MAE | RMSE | fwd MAE | rev MAE | best epoch | run time (s) |
|---|---|---|---|---|---|---|---|
| loto_T22_seed0 | 224 | 7.549 | 10.787 | 8.280 | 6.819 | 48 | 1438 |
| loto_T22_seed1 | 224 | 7.896 | 10.570 | 7.674 | 8.117 | 24 | 1443 |
| loto_T22_seed2 | 224 | 7.961 | 10.707 | 7.704 | 8.218 | 49 | 1473 |
| loto_T23_seed0 | 220 | 8.390 | 11.283 | 11.333 | 5.447 | 47 | 1441 |
| loto_T23_seed1 | 220 | 8.875 | 11.479 | 11.851 | 5.899 | 36 | 1333 |
| loto_T23_seed2 | 220 | 8.989 | 12.315 | 12.869 | 5.110 | 33 | 1331 |

Per type (`results/loto_per_type.csv`): T22 (`XH:b1f1 XX:b0f0c3`, 112 reactions) 7.80 ± 0.22,
mean-barrier 29.58, ratio to random 1.45; T23 (`XX:b0f1c1`, 110 reactions) 8.75 ± 0.32,
mean-barrier 32.51, ratio 1.63, forward 12.02 against reverse 5.49.

### Analysis (plan action 8)

- `make_figures.py` on all 194 runs (96 CGR, 96 mean baseline, 2 sanity): no missing, failed or
  incomplete runs, no warnings (only note: `batch_logs` ignored).
- Headline numbers recomputed by an independent throw-away script (plain csv reading, not
  importing `make_tables.py`) from every `predictions.csv`: all MAE means, standard deviations,
  both LOFO/LOTO poolings, ratios and rate factors agree with `summary.csv` and `headline.json`
  to within 5e-9 (the rounding of the CSV). LOTO: 11.08 ± 0.08 pooled, 11.39 ± 0.10 averaged
  over types, range 7.64 to 18.85; LOTO/random 2.06 and 2.12.
- Figures: every PNG looked at. Fixed: in `family_sizes` the count label "61" touched the
  dashed minimum-size line; a count label that would come within 2 pt of the line is now drawn
  inside the end of its bar (`_clear_count_labels_from_line`, with a test). RESULTS.md now lists
  all 23 types in the LOTO table (it was cut at 10); the table was already sorted by CGR MAE.
  No other defect found (axis labels with units, regime colours, parity diagonal and MAE,
  mean-baseline markers and random-split line all present).
- New `analysis/worst_cases.py` (output `results/worst_cases/`, with `SUMMARY.md`; tests in
  `tests/test_worst_cases.py`). Main observations (23 folds; weak evidence): the five worst
  types are all heavy-atom-only (9 such types average 13.76, 14 H-transfer types 9.87;
  Spearman rho -0.67, permutation p 0.001); they are not harder in distribution (random-split
  MAE of the same rows 5.55 against 5.38); the fold's barrier shift from the training mean
  does not predict the error (rho -0.06 with the mean-barrier MAE); left-out predictions are
  pulled towards the mean (slope 0.822 against 0.942 for random splits). Concrete groups:
  nitrile to isonitrile (T11, over-predicted in both directions), vinylidene to alkyne (reverse
  of T20 and of part of Singlet_Carbene_Intra_Disproportionation, predicted 32.8 and 42.2 for
  references 13.1 and 11.8), aromatic rings closing to bicyclic valence isomers (T21 forward,
  under-predicted), and carbene insertion into C-O bonds of alcohols and ethers (15 of the 20
  worst LOTO rows, all T09 reverse, references 88 to 104, predicted 10 to 26).
- Qualifiers: 1,3_Insertion_ROR CGR 10.94 against mean baseline 9.79 (seeds 7.94, 13.02,
  11.85); best epoch at or after 40 in 74 of 96 CGR runs, training loss still falling; LOTO
  seed s.d. (root-mean-square 0.78) small against the s.d. of type means (2.91), LOFO 1.65
  against 2.00.

### Write-up (plan action 9)

`results/notes/interpretation.md` (included in RESULTS.md), `results/notes/progress_report_paragraph.md`
(draft, with the source of every number), README status, results table and definition of done.
Not done: joining the PCCP 2025 difficulty subsets (`RDB7_refined.xlsx`) to the predictions.

### Regeneration

All outputs of `make_figures.py` and `worst_cases.py` deleted (kept: `notes/`, `bond_change/`,
`family_counts.csv`, `lofo_folds.csv`, `loto_folds.csv`, `reaction_type_counts.csv`) and
regenerated; a second run of both gives byte-identical files (46 files, md5 compared, PNG and
PDF included).

Full pytest suite at the end of the session: `183 passed` in 85 s.

## 2026-12-27 (16:45 UTC): DFT pretraining check, code and data (no training yet)

Design fixed in `pretrain/README.md` before any run. This entry covers the code, the DFT data and the
checks; the runs of the design have not been started.

### What was added

- `data/checksums.json`: pins for `b97d3.csv` and `wb97xd3.csv` (`download.py --files ... --pin`; both
  match the md5 published by Zenodo). The default download is unchanged.
- `src/train.py --init-from RUN_DIR|CKPT` (default off): all weights from the checkpoint, target scaler
  from the new training rows, fresh optimiser and schedule; source, checkpoint sha256, source run and its
  data file recorded in `meta.json` and `config.yaml`. This departs from `chemprop train --checkpoint`,
  which also takes over the target scaler and the learning rates of the checkpoint.
- `pretrain/`: `prepare_dft.py`, `make_pretrain_splits.py`, `run_chains.py`, `collect_results.py`, two
  configs, 30 split files, `results/`; tests in `tests/test_pretrain_*.py`.

### DFT tables (`pretrain/results/DFT_DATA.md`)

- ωB97X-D3: same `idx` and identical SMILES as the coupled-cluster file, 11,926 reactions, 23,852 rows.
  The derivation of the reverse rows, applied to the coupled-cluster energies, gives back
  `reactions.csv` byte for byte. Forward barriers against coupled cluster: MAE 3.65, mean difference
  +3.43, r 0.984, MAE 2.63 after a linear fit.
- B97-D3: 16,302 reactions in, 16,302 out (32,604 rows), nothing dropped. Matched to coupled-cluster
  reactions by connectivity key: 10,594 (10,571 in the same direction, 23 only reversed), unmatched
  5,708; 10,572 coupled-cluster reactions have a match, 1,354 have none. These agree with the design.
  Forward barriers on the 10,571 pairs of equal key: MAE 7.03, mean difference -6.80, r 0.972; on the
  10,503 pairs of equal plain SMILES: 7.02, -6.81, 0.972. 17 of 107 type keys do not occur in the
  coupled-cluster table (37 reactions).

### Stage-1 splits (B97-D3 reactions)

| target | train | val | test | test: match | test: scaffold or type (only by it) | val: match | val: scaffold | moved by group (test / val) | train without CC match |
|---|---|---|---|---|---|---|---|---|---|
| scaffold_seed0 | 13831 | 860 | 1611 | 1047 | 1604 (564) | 529 | 848 | 0 / 7 | 4814 |
| scaffold_seed1 | 13854 | 809 | 1639 | 1052 | 1634 (587) | 553 | 806 | 0 / 1 | 4868 |
| scaffold_seed2 | 13890 | 779 | 1633 | 1075 | 1625 (555) | 508 | 779 | 3 / 0 | 4881 |
| scaffold_seed3 | 13852 | 764 | 1686 | 1039 | 1672 (640) | 511 | 762 | 7 / 1 | 4811 |
| scaffold_seed4 | 13939 | 826 | 1537 | 1032 | 1530 (505) | 535 | 825 | 0 / 0 | 4912 |
| loto_T01_seed0 | 12824 | 916 | 2562 | 1543 | 2557 (1019) | 916 |  | 0 / 0 | 4693 |
| loto_T02_seed0 | 13967 | 962 | 1373 | 1111 | 1368 (262) | 962 |  | 0 / 0 | 5450 |
| loto_T03_seed0 | 14087 | 1000 | 1215 | 843 | 1214 (372) | 1000 |  | 0 / 0 | 5337 |
| loto_T04_seed0 | 14278 | 962 | 1062 | 709 | 1062 (353) | 962 |  | 0 / 0 | 5356 |
| loto_T05_seed0 | 14258 | 998 | 1046 | 569 | 1043 (476) | 998 |  | 1 / 0 | 5233 |
| loto_T06_seed0 | 14650 | 1015 | 637 | 472 | 636 (165) | 1015 |  | 0 / 0 | 5545 |
| loto_T07_seed0 | 14539 | 984 | 779 | 492 | 779 (287) | 984 |  | 0 / 0 | 5431 |
| loto_T08_seed0 | 14616 | 1031 | 655 | 362 | 652 (293) | 1031 |  | 0 / 0 | 5416 |
| loto_T09_seed0 | 14819 | 1019 | 464 | 345 | 464 (119) | 1019 |  | 0 / 0 | 5591 |
| loto_T10_seed0 | 14753 | 1021 | 528 | 372 | 527 (156) | 1021 |  | 0 / 0 | 5552 |
| loto_T11_seed0 | 14859 | 1014 | 429 | 360 | 427 (69) | 1014 |  | 0 / 0 | 5639 |
| loto_T12_seed0 | 14812 | 1037 | 453 | 271 | 453 (182) | 1037 |  | 0 / 0 | 5526 |
| loto_T13_seed0 | 14869 | 1020 | 413 | 305 | 412 (108) | 1020 |  | 0 / 0 | 5603 |
| loto_T14_seed0 | 14934 | 1031 | 337 | 297 | 335 (40) | 1031 |  | 0 / 0 | 5669 |
| loto_T15_seed0 | 14971 | 1049 | 282 | 237 | 282 (45) | 1049 |  | 0 / 0 | 5663 |
| loto_T16_seed0 | 14906 | 1062 | 334 | 201 | 334 (133) | 1062 |  | 0 / 0 | 5575 |
| loto_T17_seed0 | 14932 | 1045 | 325 | 190 | 324 (135) | 1045 |  | 0 / 0 | 5573 |
| loto_T18_seed0 | 14951 | 1059 | 292 | 168 | 292 (124) | 1059 |  | 0 / 0 | 5585 |
| loto_T19_seed0 | 15058 | 1054 | 190 | 116 | 190 (74) | 1054 |  | 0 / 0 | 5634 |
| loto_T20_seed0 | 15023 | 1035 | 244 | 148 | 242 (96) | 1035 |  | 0 / 0 | 5613 |
| loto_T21_seed0 | 15091 | 1056 | 155 | 135 | 150 (20) | 1056 |  | 0 / 0 | 5690 |
| loto_T22_seed0 | 15087 | 1067 | 148 | 110 | 147 (38) | 1067 |  | 0 / 0 | 5672 |
| loto_T23_seed0 | 15131 | 1044 | 127 | 108 | 126 (19) | 1044 |  | 0 / 0 | 5693 |

`b97_alldft`: 15,487 train, 815 val. `wb97_alldft`: 11,330 train, 596 val. In all 28 strict splits no
training reaction matches a test, excluded or validation reaction of the target, has a held-out scaffold
(scaffold splits) or the held-out type key (LOTO); the script checks this on every call. A separate
throw-away check with a graph hash instead of canonical SMILES gave the same counts of matches and one
extra "match" (`b97002133` and `rxn005564`), which is a collision of the hash: a fused bicycle and two
linked three-membered rings.

### Checks

- `train.py` before and after the change, without `--init-from` (fixture, 2 epochs, 1 thread):
  byte-identical `predictions.csv` and `metrics.json`; `config.yaml` and `meta.json` differ only in paths,
  times and PID.
- Full pytest suite: `235 passed` in 155 s (52 of them new).
- Timing (runs dir in /tmp, nothing else running, 1 thread, 2 epochs per stage, `scaffold_seed0`), as one
  strict chain on the real data; all three stages completed:

| stage | training rows | s per epoch | featurisation (s) | run time (s) |
|---|---|---|---|---|
| 1, B97-D3 | 27,662 | 30.2 | 21.4 | 88 |
| 2, ωB97X-D3 | 20,274 | 21.5 | 15.8 | 64 |
| 3, CCSD(T)-F12a | 20,274 | 21.6 | 16.2 | 65 |

- `collect_results.py` with no pretraining run present: 28 of 121 expected runs usable (the reference
  runs), the rest listed as missing. References without training, scaffold test rows: raw ωB97X-D3
  barrier 3.90 ± 0.28, after a linear fit on the training rows 2.69 ± 0.20; LOTO seed 0, pooled over
  reactions: 3.29 and 2.69.

## 2026-12-28 (19:30 UTC): DFT pretraining check, runs and results

Design: `pretrain/README.md` (fixed before the runs). Results and reading: `pretrain/REPORT.md`.
Generated tables: `pretrain/results/TABLES.md`. Machine as before (4 CPU, no GPU, 16 GB memory).

### What ran

| set | runs | started (UTC) | finished (UTC) |
|---|---|---|---|
| scaffold, alldft and strict, five splits | 22 | 12-27 16:46 | 12-27 19:27 |
| learning-rate check, two splits | 2 | 12-27 19:27 | 12-27 19:41 |
| strict, leave one type out, 69 chains | 207 | 12-27 19:41 | 12-28 18:10 |
| rerun of two chains (below) | 5 stages | 12-28 18:10 | 12-28 19:04 |

Commands: those of `pretrain/README.md`, with `--jobs 4 --threads-per-job 1`. The leave-one-type-out
stages took 32 min (B97-D3) and 23 min (the two fine-tuning stages) on average, 78 min per chain,
90 h of run time in total, about 22.5 h of wall time with four at once. This is slower per run than
the baseline, at least partly because the runs of the scaffold diagnostics (addendum of `diagnostics/REPORT.md`)
shared the machine for part of the time.

### Incident: processes killed for lack of memory

On 27 December at about 21:40 UTC four diagnostic runs were started next to the four running
chains. Each training process holds about 1.9 to 2.3 GB, eight of them exceeded the 16 GB of the
machine, and the system killed four processes (exit code -9): two diagnostic runs and the stages
`pt_strict_wb97xd3__loto_T08_seed0__seed0` and `pt_strict_b97d3__loto_T09_seed0__seed0`. The batch
marked both chains as failed and went on with the others. The diagnostic runs were restarted one at
a time, with at most five training processes on the machine. After the main batch had ended the two
chains were rerun with

```
python baseline/pretrain/run_chains.py --variants strict \
    --targets baseline/splits/loto_T08_seed0.json baseline/splits/loto_T09_seed0.json \
    --jobs 2 --threads-per-job 2 --retry-failed
```

which moved the two failed folders aside (`__failed_<time>`, not in git) and ran the missing stages
(T08 from stage 2, T09 from stage 1). The reruns used two threads per run instead of one (recorded
in their `meta.json`); the configuration is otherwise that of the other 67 chains. Whether the
thread count changes a result beyond rounding was not tested. Rule from now on: at most five training processes at once on this
machine.

### State after the runs

- `collect_results.py`: 305 of 305 expected runs usable, none missing or failed.
- All 207 leave-one-type-out stage runs record `git_dirty: false`.
- Scaffold: no pretraining 8.04 ± 0.59, strict 7.60 ± 0.48 (paired -0.45 ± 0.15, lower on 5 of 5),
  alldft 3.10 ± 0.16. Criterion 5.57 not met by strict.
- Leave one type out, pooled, three seeds: 11.08 ± 0.08 without, 10.98 ± 0.19 with strict
  pretraining, paired -0.09 ± 0.20 (rule: more than 0.5 lower; not met). With a B97-D3 match
  -0.05 ± 0.20, without -0.48 ± 0.23.
- `results/notes/interpretation.md` and `results/RESULTS.md` updated with the final result.

## 2026-12-29 (07:00 UTC): shared code moved to `common/`

Earlier entries of this logbook use the paths of their time and are left as written.

### What moved

| before | now |
|---|---|
| `baseline/data/` | `common/data/` |
| `baseline/splits/` | `common/splits/` |
| `baseline/src/` | `common/src/` |
| `baseline/requirements.in`, `baseline/environment.lock`, `baseline/.python-version` | `common/` |
| `baseline/tests/` of the shared code (`conftest.py`, `test_baseline_mean.py`, `test_common_split_loading.py`, `test_download.py`, `test_evaluate.py`, `test_metrics.py`, `test_prepare.py`, `test_splits.py`) and the fixtures in `baseline/tests/data/` except `analysis_make_runs.py` | `common/tests/` |

`baseline/` keeps its configs, run folders, analysis, results, `diagnostics/`, `pretrain/` and
the tests of those. Reason: other experiments use the same data, splits and training code, and
should not depend on the folder of the baseline for them.

- No change to what any script computes: only paths, imports and documentation changed. The
  defaults `--runs-dir baseline/runs` and the count and fold tables in `baseline/results` are as
  before.
- Not edited, because they are records: run folders (`meta.json` and `config.yaml` keep the old
  paths), `pretrain/splits/` and `diagnostics/splits/` (their sha256 values are recorded by
  runs), and the earlier entries of this logbook.
- A checkout made before the move has its downloaded data in `baseline/data/raw/` and
  `baseline/data/processed/` (not in git). Move the two folders to `common/data/`, or rerun
  `download.py` and `prepare.py`.

### Checks after the move (fresh clone, new environment from `common/environment.lock`)

- Tests: 236 passed, 1 skipped, in `common/tests` and `baseline/tests` together; the same counts
  as `baseline/tests` before the move.
- `download.py`, `prepare.py`: `reactions.csv` has sha256 `67dd5121…8271`, as recorded by every
  run and split file; `DATA_CARD.md` and `prep_report.json` regenerate with only the paths
  changed; `family_counts.csv` and `reaction_type_counts.csv` unchanged.
- `make_splits.py --check`: 96 of 96 split files pass.
- `prepare_dft.py`: `DFT_DATA.md` regenerates with only the paths changed; the report differs in
  the Python patch version only (kept as recorded).
- `make_figures.py`, `worst_cases.py`, `bond_change_groups.py` (written to a temporary folder),
  `analyse_scaffold.py`, `collect_runs.py`: every table and Markdown file identical to the
  committed one. `pretrain/collect_results.py`: all nine CSV files identical; `TABLES.md`
  identical except its note on two `__failed_` run folders, which are not in git.
- `baseline_mean.py` on `common/splits/random_seed0.json`: `predictions.csv` and `metrics.json`
  identical to the committed run `mean__random_seed0`.
- No training run was repeated.

## 2026-12-29 (later): review of the pull request, fixes

An independent review of the branch at commit 88c1991 found no error in any reported number.
Checked: the test suite, the data preparation (the regenerated `reactions.csv` has the sha256
recorded in the split files), the 96 split files (also with separate code: no reaction or
duplicate group in two parts, no reaction of a held-out type in training or validation), every
headline number of `results/`, `pretrain/` and `diagnostics/` recomputed from the committed
`predictions.csv` files, the 74 strict pretraining splits (no held-out reaction in a B97-D3
training set), and the scaffold code of the Chemprop releases 1.5.2 and 1.6.1.

### Fixed

- `common/src/train.py`, `predict`: the prediction loader is now built with `drop_last=False`.
  Left unset, Chemprop 2.3.1 drops a last batch of one row, so a validation or test part with a
  row count of 1 modulo the batch size would have given one prediction too few and the run would
  have failed when writing `predictions.csv`, after the full training. No committed run was
  affected: with forward and reverse rows every part has an even number of rows.
- `common/src/common.py`, `make_run_dir`: a new run directory gets a placeholder `meta.json`
  (status running, PID, hostname) at once. Before, the directory had no `meta.json` for the few
  seconds `train.py` needs for its imports and file hashes, and a second batch started with
  `--retry-failed` in that interval would have moved the live run aside.
- `--retry-failed` treats a running directory recorded on another host as stale. This is kept
  (it is how a batch is resumed on a new machine) and is now stated in the help text and
  docstrings: do not use it while another machine works in the same runs directory.
- `baseline/analysis/worst_cases.py`, `key_counts`: the key `none` of a reaction without bond
  changes is handled (the coupled-cluster table has no such reaction).
- Text: the reproduction passages of `README.md`, the summary sentence in
  `results/notes/interpretation.md` (and `RESULTS.md`), answer 1 of `pretrain/REPORT.md` and a
  note in `diagnostics/REPORT.md` now say the same thing as the addendum of the diagnostics
  report: the split definition takes the scaffold MAE from 8.04 to 5.97, pretraining on
  separately split tables from 5.97 to 4.75, against the published 5.07.

### Thread count and reproducibility (measured)

`cgr_scaffold` on `scaffold_seed0`, seed 0, retrained from the code of commit 88c1991 on another
machine:

| torch threads | epochs | result |
|---|---|---|
| 1 | 2 | training and validation loss of both epochs equal to the committed run to the six digits of `learning_curve.csv` |
| 3 | 50 | test MAE 7.59 (committed, 1 thread: 7.31); best epoch 31 in both; predictions differ by 3.6 kcal/mol on average per row |

So a run is repeated exactly with the same thread count, and a different thread count gives a
different model of the same quality (the difference of 0.27 is within the spread of 0.59 over
splits). This answers the question left open on 2026-12-28 for the two leave-one-type-out chains
that were rerun with two threads (T08 and T09, seed 0): their values are valid runs but not the
ones a one-thread run would have given. Paired comparisons should use one thread count.
