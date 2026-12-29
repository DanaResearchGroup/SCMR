# Baseline: Chemprop CGR on RDB7, in and out of distribution

## Purpose

1. Reproduce a Chemprop condensed-graph-of-reaction (CGR) model for reaction barrier heights on
   RDB7 (11,926 gas-phase reactions, CCSD(T)-F12 barriers in kcal/mol; about 24k rows once reverse
   reactions are added).
2. Measure how its error grows on reactions of a kind never seen in training: reaction types
   defined by bond changes (leave-one-type-out, "LOTO", main test) and RMG reaction families
   (leave-one-family-out, "LOFO", secondary test).

Test design (confirmed 2026-12-20; the split files are frozen): the main out-of-distribution
test is leave-one-type-out over the 23 bond-change types with at least 100 reactions. The
secondary test is leave-one-RMG-family-out over the 4 families with at least 100 reactions, with
every reaction that has the same detailed bond change as the test family excluded from training
and validation. The reason for this order: only 1,481 of the 11,926 reactions carry an RMG family
label, so LOFO has only 4 folds and covers 12 % of the data, while the bond-change types are
defined for every reaction (the 23 tested types cover 89 %). Without the exclusion rule,
unlabelled reactions with exactly the bond changes of the test family would stay in training.
`random` (in-distribution reference), `random_ungrouped` (duplicate-leakage check) and
`scaffold` (reproduction check) complete the set. Minimum fold size 100; validation in LOTO and
LOFO is a random 10 % of the remaining reactions.

Data: `ccsdtf12_dz.csv` from RDB7 Zenodo record v1.0.1 (DOI 10.5281/zenodo.6618262). The newest
version of the record, v1.1.0 (13328872), only adds a heats-of-formation file; the barrier files
are in v1.0.1. Only 1,481 of the 11,926 reactions carry an RMG family label; the other 10,445
are labelled `unlabelled`, used for training in every LOFO split and never a LOFO test fold. See
`../common/data/DATA_CARD.md`.

Reaction types: `prepare.py` gives every reaction a type from its bond changes, read from the
atom maps (`../common/data/bond_changes.py`; mode `kekule_min`, level L3: the counts of broken, formed and
order-changed bonds in the classes heavy-heavy, heavy-H and H-H, direction-invariant). There are
92 types; the 23 with at least 100 reactions cover 89 % of the reactions and are the LOTO test
folds (`results/loto_folds.csv`). The detailed key (level L1: element pairs and bond orders) is
stored as `rxn_change_key`. Background and the comparison of key levels and bond-order modes:
`results/bond_change/SUMMARY.md`.

Split regimes:

| regime | role |
|---|---|
| `random` (grouped by duplicate group) | in-distribution reference |
| `random_ungrouped` | measures the effect of duplicate leakage only |
| `scaffold` | reproduction check against the published Chemprop result |
| `loto` | main test: one reaction type held out as the test set (types with at least 100 reactions: 23) |
| `lofo` | secondary test: one RMG family held out as the test set (families with at least 100 reactions: 4) |

In `lofo`, two kinds of reactions outside the test family are excluded (neither trained on nor
tested): those in a duplicate group with a test reaction, and (`lofo_exclude_same_bond_change`,
on) those whose detailed bond-change key (L1) equals that of any test-family reaction. Most
reactions with the bond changes of a family carry no family label; without the second rule they
would stay in training. In `loto`, reactions of other types in a duplicate group with a test
reaction are excluded (none in RDB7: duplicate groups share their keys). Validation in both: 10 %
of the remaining reactions, drawn by duplicate group.

Splits and runs (one Chemprop run per split file, model seed = split seed; the mean baseline adds
one run per split file):

| regime | split files | test folds x seeds |
|---|---:|---|
| `random` | 5 | seeds 0-4 |
| `random_ungrouped` | 5 | seeds 0-4 |
| `scaffold` | 5 | seeds 0-4 |
| `lofo` | 12 | 4 families x seeds 0-2 |
| `loto` | 69 | 23 types x seeds 0-2 |
| total | 96 | |

A mean-barrier predictor is the reference model. There is no hyperparameter search, no
pretraining, and everything runs on CPU.

## Layout

The data, the split files and the training code are shared by every experiment in this
repository and live in [`../common/`](../common/README.md). This folder holds what belongs to
the baseline only:

```
baseline/
  README.md            this file
  LOG.md               dated logbook (set-up, runs, failures)
  configs/
    cgr_random.yaml, cgr_scaffold.yaml, cgr_lofo.yaml, cgr_loto.yaml    identical model settings
    sanity_overfit50.yaml, sanity_shuffled.yaml          sanity checks
  runs/                one directory per run (checkpoints are not in git)
  analysis/
    bond_change_groups.py   analysis of bond-change keys -> results/bond_change/
    make_tables.py     reads every run folder, recomputes the metrics from predictions.csv and
                       builds the result tables (imported by make_figures.py)
    make_figures.py    single entry point: tables, figures (one function per figure) and
                       RESULTS.md; --only NAME
    worst_cases.py     worst folds and worst reactions -> results/worst_cases/
    style.py           shared figure style, fixed colours per regime
  results/             fold and count tables written by prepare.py and make_splits.py
                       (family_counts.csv, reaction_type_counts.csv, lofo_folds.csv,
                       loto_folds.csv), bond_change/, and the outputs of make_figures.py
                       (summary.csv/.md, lofo_per_family.csv, loto_per_type.csv, headline.json,
                       worst_reactions.csv, sanity.csv, RESULTS.md, figures/),
                       worst_cases/ (from worst_cases.py) and notes/ (hand-written text)
  diagnostics/         why the scaffold-split error misses the published value (see
                       diagnostics/README.md)
  pretrain/            DFT pretraining check (side study with its own runs/; see pretrain/README.md)
  tests/               tests of the baseline configs, the analysis and the pretraining check;
                       the tests of the shared code are in ../common/tests/
```

Run folders written before the shared code moved to `common/` record the paths of that time
in `meta.json` and `config.yaml` (`baseline/src/train.py`, `baseline/splits/<name>.json`,
`baseline/data/processed/reactions.csv`). The files themselves did not change: the sha256 values
recorded in each run still match the files in `common/`.

## Install and tests

Set up the environment as described in [`../common/README.md`](../common/README.md#install).
Run the tests from the repository root:

```
python -m pytest common/tests baseline/tests -q
```

## Commands

All commands run from the repository root with the virtual environment active.

| step | command | status |
|---|---|---|
| 1. download | `python common/data/download.py` | done 2026-12-19; checksums pinned |
| 2. prepare | `python common/data/prepare.py` | done; 11,926 reactions, 23,852 rows, nothing dropped; 92 reaction types |
| 3. make splits | `python common/splits/make_splits.py` (`--check` to verify) | 96 split files; design confirmed 2026-12-20, files frozen (do not rerun with `--force`) |
| 4. mean baseline | `python common/src/baseline_mean.py --split common/splits/random_seed0.json` | done 2026-12-20 for all 96 splits (`run_batch.py --mean-baseline`) |
| 5. sanity checks | see below | done 2026-12-20; both pass (LOG.md) |
| 6. train | `python common/src/train.py --config baseline/configs/cgr_random.yaml --split common/splits/random_seed0.json --seed 0` | done 2026-12-20 to 2026-12-21: all 96 CGR runs completed (7 batches, LOG.md) |
| 7. evaluate | `python common/src/evaluate.py baseline/runs/<run>` | done (train.py and baseline_mean.py call it; metrics recomputed by the analysis) |
| 8. tables, figures, RESULTS.md | `python baseline/analysis/make_figures.py [--only NAME ...]` (calls `analysis/make_tables.py`) | done 2026-12-21 on all 194 runs |
| 8b. worst folds and reactions | `python baseline/analysis/worst_cases.py` | done 2026-12-21; writes `results/worst_cases/` |
| 9. write-up | `results/notes/interpretation.md` (included in RESULTS.md), `results/notes/progress_report_paragraph.md` | done 2026-12-21 (draft paragraph not sent) |
| batch | `python common/src/run_batch.py --config baseline/configs/cgr_loto.yaml --splits 'common/splits/loto_*_seed*.json' --jobs 4 --threads-per-job 1` | used for all batches; `--mean-baseline` for the mean model |

Sanity checks (run on 2026-12-20, both on `random_seed0`; numbers in LOG.md):

```
python common/src/train.py --config baseline/configs/sanity_overfit50.yaml --split common/splits/random_seed0.json --seed 0
python common/src/train.py --config baseline/configs/sanity_shuffled.yaml  --split common/splits/random_seed0.json --seed 0
```

Expected: the overfit run reaches near-zero training loss on its 50 reactions; the shuffled-label
run is no better than the mean baseline.

Scaffold, LOFO and LOTO runs use their own configs (the model settings are identical; a config
refuses a split of another regime):

```
python common/src/train.py --config baseline/configs/cgr_scaffold.yaml --split common/splits/scaffold_seed0.json --seed 0
python common/src/train.py --config baseline/configs/cgr_lofo.yaml --split common/splits/lofo_<family>_seed0.json --seed 0
python common/src/train.py --config baseline/configs/cgr_loto.yaml --split common/splits/loto_T01_seed0.json --seed 0
```

All batches:

```
python common/src/run_batch.py --config baseline/configs/cgr_random.yaml   --splits 'common/splits/random_*seed*.json' --jobs 4
python common/src/run_batch.py --config baseline/configs/cgr_scaffold.yaml --splits 'common/splits/scaffold_seed*.json' --jobs 4
python common/src/run_batch.py --config baseline/configs/cgr_lofo.yaml     --splits 'common/splits/lofo_*_seed*.json' --jobs 4
python common/src/run_batch.py --config baseline/configs/cgr_loto.yaml     --splits 'common/splits/loto_*_seed*.json' --jobs 4
python common/src/run_batch.py --mean-baseline --splits 'common/splits/*.json' --jobs 4
```

(`random_*seed*.json` matches both `random_seed<k>` and `random_ungrouped_seed<k>`; the
`cgr_random.yaml` config accepts both.)

## Model and training settings

`train.py` uses Chemprop v2.3.1 through its Python API, but builds the argument namespace from
the installed `chemprop train` CLI parser and calls the CLI's own helper functions
(`make_datapoints`, `make_dataset`, `normalize_inputs`, `build_model`, `build_dataloader`). Every
setting not listed in the config is therefore the CLI default, and every listed value is checked
against the CLI parser by `tests/test_cli_defaults.py`.

- CGR featurisation, reaction mode `REAC_DIFF`, atom featuriser `V2`, explicit hydrogens kept
  (`keep_h: true`; the only departure from the CLI defaults).
- Bond-based message passing, depth 3, hidden size 300, no bias, ReLU, dropout 0.
- `norm` aggregation (sum / 100), no batch norm; FFN with 1 hidden layer of 300.
- MSE loss on standard-scaled targets (scaler fitted on training rows only).
- Adam with the Noam-like schedule: 2 warm-up epochs from 1e-4 to 1e-3, then exponential decay to
  1e-4 at the last epoch; batch size 64; 50 epochs (fixed explicitly); no gradient clipping.
- The final weights are those of the epoch with the lowest validation loss (CLI behaviour). Test
  rows are predicted once, after training.
- Seeding: `--seed` sets Python, NumPy, torch and Lightning seeds, the Chemprop `pytorch_seed`
  (weight initialisation, deterministic trainer) and `data_seed` (batch shuffling). With the CLI,
  `data_seed` defaults to 0 for every run; here it follows `--seed` so that replicate seeds differ
  in both initialisation and batch order.
- Hardware (not a model setting, recorded in `meta.json`): torch threads = number of cores,
  dataloader workers 0 (workers gave no speed-up on 4 cores; see LOG.md). Batches use
  `run_batch.py` with 1 thread per job.
- Reproducibility: a run is repeated exactly only with the same number of torch threads. With 1
  thread, as in the committed runs, `scaffold_seed0` gives the committed learning curve to all
  six printed digits; with 3 threads the same seed gives a test MAE of 7.59 instead of 7.31
  (LOG.md, 2026-12-29). The difference is within the spread over splits (0.59), but paired
  comparisons should use the same thread count on both sides.

## Run outputs

Each `runs/<run>/` holds `config.yaml`, `meta.json`, `predictions.csv`, `metrics.json`,
`learning_curve.csv` and `train.log`; the contents of each file, the options of `train.py` and
the behaviour of `run_batch.py` are described in
[`../common/README.md`](../common/README.md#run-outputs).

## Reproduction target

The 2.6 kcal/mol reported by Spiekermann, Pattanaik and Green (J. Phys. Chem. A 126, 3976 (2022))
comes from a scaffold split with 5-fold cross-validation, pretraining on two DFT levels of theory,
tuned hyperparameters, the reaction enthalpy as an extra input and an ensemble of 25 models; it
has no random-split counterpart. The closest published numbers for a simpler model on
CCSD(T)-F12a data are an MAE of 5.07 kcal/mol (default settings, first fold; their Table 1) and
4.07 kcal/mol (final model without transfer learning; their Table S6), both on scaffold splits
(85:5:10). Criterion, fixed before any run: the scaffold-split test MAE (mean over 5 splits)
counts as reproduced if it is at most 5.57 kcal/mol (5.07 + 0.5). A value below about
3.6 kcal/mol (4.07 - 0.5) is treated as a warning sign to check for leakage, not as a success.
The random split is reported as a reference only.

Found after the criterion was fixed (`diagnostics/REPORT.md`): the 5.07 is not a like-for-like
target for this step. It is the last stage of a model initialised from the two DFT levels, and
the scaffold splits of that time were most likely computed on atom-mapped reactants, which
leaves the ring system of most test reactions in training. The criterion and its verdict are
kept as they were set; the Results section says how the published value is reproduced.

## Results

Full report: [results/RESULTS.md](results/RESULTS.md) (headline numbers, interpretation, all
tables and figures). Figures: [results/figures/](results/figures/). Worst folds and reactions:
[results/worst_cases/SUMMARY.md](results/worst_cases/SUMMARY.md). Why the scaffold MAE misses
the published value: [diagnostics/REPORT.md](diagnostics/REPORT.md). Draft paragraph for the
progress report: [results/notes/progress_report_paragraph.md](results/notes/progress_report_paragraph.md).

Test MAE in kcal/mol of the Chemprop CGR model and of the mean-barrier reference (split
regimes: mean ± s.d. over 5 splits; LOFO and LOTO: test rows of all folds of a seed pooled,
mean ± s.d. over 3 seeds; ratio = MAE / random-split MAE; rate factor = exp(MAE/RT)):

| regime | CGR MAE | ratio to random | fold MAE range | mean-barrier MAE | rate factor 300 K | rate factor 1000 K |
|---|---|---|---|---|---|---|
| random | 5.37 ± 0.10 | 1 | | 24.69 ± 0.44 | 8.16e+03 | 14.9 |
| random_ungrouped | 5.53 ± 0.13 | 1.03 | | 24.52 ± 0.29 | 1.07e+04 | 16.2 |
| scaffold | 8.04 ± 0.59 | 1.50 | | 25.62 ± 1.44 | 7.25e+05 | 57.3 |
| lofo (4 families) | 11.00 ± 0.49 | 2.05 | 10.22–14.57 | 19.06 ± 0.01 | 1.03e+08 | 253 |
| loto (23 types) | 11.08 ± 0.08 | 2.06 | 7.64–18.85 | 24.42 ± 0.00 | 1.18e+08 | 264 |

Averaged over folds instead of pooled: LOFO 11.61 ± 0.82 (ratio 2.16), LOTO 11.39 ± 0.10
(ratio 2.12). Scaffold reproduction criterion (at most 5.57 kcal/mol): **not met**. Sanity
checks on `random_seed0`: overfitting 50 reactions reaches a training-row MAE of 0.011 kcal/mol;
shuffled labels give a test MAE of 23.96 against 24.18 for the mean baseline (both pass).

## Definition of done

| item | state |
|---|---|
| Public repository with pinned environment and licence | done: `common/environment.lock` (uv, universal, Python 3.12), MIT `LICENSE` at the repository root |
| Data card with checksums and row counts after each step | done: `common/data/DATA_CARD.md` (raw and processed sha256, rows in/out per step, nothing dropped) |
| Split files saved and used by every run | done: 96 frozen files in `common/splits/`; every run records the split's sha256 in `meta.json` |
| Sanity checks passed and logged | done: overfit and shuffled-label checks pass (LOG.md 2026-12-20, `results/sanity.csv`) |
| Random-split MAE within the agreed tolerance of the paper, or the gap explained | criterion not met, gap explained. The agreed check was the scaffold-split MAE (at most 5.57); the result is 8.04 ± 0.59. Measured: no pipeline fault (5.45 on the Chemprop benchmark split against 5.37 on ours). On scaffold splits computed on atom-mapped reactants, as Chemprop v1 built them up to version 1.5.2, the same model gives 5.97 ± 0.30 without pretraining and 4.75 ± 0.43 when initialised from DFT models trained on separately split tables, against the published 5.07. So the split definition accounts for about 2.1 of the gap and that kind of pretraining for the rest; pretraining with the test reactions held out lowers 8.04 only to 7.60. Inferred, not measured: that the published splits were of this kind (addendum of `diagnostics/REPORT.md`, `pretrain/REPORT.md`) |
| Left-out results for every eligible family/type, 3 seeds each | done: 4 families × 3 seeds and 23 types × 3 seeds, all completed |
| All tables and figures regenerated by one command | done for the result tables, figures and RESULTS.md (`make_figures.py`); the worst-case tables have their own command (`worst_cases.py`) |
| RESULTS.md and a draft progress-report paragraph | written (`results/RESULTS.md`, `results/notes/progress_report_paragraph.md`); sending them is outside the scope of this repository |
