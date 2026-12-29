# Logbook: reaction representations

Dated notes on set-up, runs and failures. Times are UTC.

## 2026-12-27

### Set-up

- Branch started from the baseline branch at `a086ce3` (all 96 CGR runs and the baseline
  analysis). Environment from `baseline/environment.lock` (Chemprop 2.3.1, Python 3.12); RDB7
  downloaded and prepared again on this machine, checksums and `make_splits.py --check` pass
  (96 of 96 split files).
- `baseline/src/train.py`: new config section `model.representation` (`cgr` default,
  `two_graph`). `baseline/src/run_batch.py`: `--trainer`. `baseline/src/common.py`: the
  dirty-flag check ignores `representations/runs`, `representations/results` and this file.
  The baseline test suite still passes (183 tests).
- Two-graph model checked on the 100-reaction fixture: Chemprop builds a
  `MulticomponentMessagePassing` with one `BondMessagePassing` block used for both inputs
  (atom features 86, bond-message input 86, output layer 372 -> 300) and a feed-forward network
  600 -> 300 -> 1; 408,301 parameters (CGR model: 342,901).
- Decision rule written to `README.md` and committed (`776d0c0`) before any full run of the
  two-graph model. Before that commit only timing runs existed: four two-graph runs of 3
  epochs on `random_seed0` to `random_seed3` (test MAE 14.6 to 14.9 kcal/mol after 3 epochs)
  and one full fingerprint run on `random_seed0` (test MAE 12.49), all written outside the
  repository and not used.

### Timing (4 cores, no GPU)

- Two-graph, four 1-thread jobs side by side, 3 epochs each: 39 to 54 s per epoch, mean about
  44 s (CGR under the same conditions: about 25 s); featurisation 7 s. Estimate: about 37 min
  per run, about 14 h for 91 runs.
- Fingerprint: 58 s per run alone on 1 thread (1 s per epoch, the rest is start-up and
  fingerprints); about 61 s with four jobs side by side.

### Runs

- Fingerprint runs: all four regimes with `run_batch.py --jobs 4 --trainer
  representations/src/train_fp.py`, 16:29 to 16:59; 91 of 91 completed, none failed. Test MAE:
  random 12.58 +/- 0.16, scaffold 16.01 +/- 0.68, LOFO 17.16 +/- 0.15 (pooled), LOTO
  17.86 (pooled; higher than the CGR on all 23 types).
- Two-graph runs: two batches that together use the 4 cores, started 17:00: `loto` with
  `--jobs 3`, and `random`, `lofo`, `scaffold` one after the other with `--jobs 1`. (A first
  start at 16:35 never ran: each batch waited for the fingerprint batch with a `pgrep` loop
  that also matched the other batch's `pgrep`; both were stopped and restarted without it.)

### Mapped-difference model added

- Added while the two-graph batches were running, in a separate working tree, and merged as one
  commit so that the running batches keep a clean `git_dirty` flag.
- `baseline/src/mapped_difference.py` and `model.representation: mapped_difference` in
  `train.py`; configs `mapped_difference_*.yaml` (`reorder_atoms: true`). Checked on the
  fixture: 408,601 parameters (encoder 227,700, difference layer 90,300, feed-forward network
  90,601). Tests: atoms of both graphs in map-number order; a wrong mapping of the product
  changes the reaction vector of this model and not that of `two_graph`; a consistent
  renumbering changes neither.
- Rules 5 to 7 added to the decision rule in `README.md` at 17:10, before any two-graph run
  had finished.
- `compare.py` now reports four models and the pairs two_graph/cgr, mapped_difference/cgr,
  mapped_difference/two_graph (verdicts) and fp/cgr (descriptive).

## 2026-12-28

### Runs

- Two-graph runs finished at 07:08: 91 of 91 completed, none failed; 55.3 h summed over the
  runs, 14.1 h wall time. Test MAE: random 9.94 +/- 0.29, scaffold 12.12 +/- 0.55, LOFO 15.46
  (pooled), LOTO 14.91 (pooled).
- The random-split value is higher than the 6 to 8 kcal/mol expected from the literature for
  models without atom mapping (with tuning). Checked that it is not a fault of the pipeline:
  `configs/sanity_overfit50_two_graph.yaml` (50 reactions, 300 epochs) reaches a training MAE
  of 0.024 kcal/mol; the same check for the mapped-difference model
  (`sanity_overfit50_mapped_difference.yaml`) reaches 0.00001. In the full runs the two-graph
  model ends with a training loss about ten times that of the CGR (0.070 against 0.0075).
- Mapped-difference runs started at 06:10, in the same two batches as the two-graph runs
  (`loto` with `--jobs 3`; `random`, `lofo`, `scaffold` with `--jobs 1`).
- From about midday the runs became slower (about 62 s per epoch against 37 s at the start; run
  times 43 to 53 min against 31 to 40). Checked: four processes at 100 % CPU, no memory or disk
  pressure, no other process; the cause is the shared host. Results are not affected.
- Completed run folders were committed in small groups while the batches ran.

### Baseline branch merged

- The baseline branch had moved on (pretraining check: `--init-from` in `train.py`,
  `baseline/pretrain/`). Merged in a separate working tree while the batches ran. Conflicts in
  `baseline/src/train.py`, `baseline/src/common.py` and `.gitignore`, all resolved by keeping
  both sides: the model is built by representation first and the weights of `--init-from` are
  loaded afterwards; the dirty check ignores the run and result folders of both directories.
- With both test directories collected in one call, `from conftest import ...` in the baseline
  tests could resolve to `representations/tests/conftest.py`; that file now repeats the fixture
  paths. `python -m pytest baseline/tests representations/tests -q`: 276 passed, 5 skipped.

## 2026-12-29

- Mapped-difference runs finished at 00:10: 91 of 91 completed, none failed; 66.6 h summed over
  the runs, 18.0 h wall time. Test MAE: random 7.04 +/- 0.13, scaffold 9.63 +/- 0.75, LOFO
  12.51 (pooled), LOTO 13.27 (pooled).
- All 275 run folders (273 runs and the 2 sanity runs) record `status: completed` and
  `git_dirty: false`; `runs/batch_log.tsv` has no failed row.
- `python representations/analysis/compare.py` written to `results/`; both figures looked at
  (four models and the mean-barrier reference in each). Interpretation written by hand in
  `results/notes/interpretation.md` and included in `results/COMPARISON.md`.
- Merge of the baseline branch brought into this branch after the last run. All tests again:
  277 passed, 4 skipped. `compare.py`
  run again on the merged tree gives identical tables.

## 2026-12-29 (07:15 UTC): shared code moved to `common/`

- The baseline branch moved `baseline/data`, `baseline/splits` and `baseline/src` (and the tests
  of that code) to `common/`; details and the checks are in `baseline/LOG.md` of the same date.
  That branch is merged here. `mapped_difference.py`, added by this branch in `baseline/src`, is
  now `common/src/mapped_difference.py`.
- Updated here: imports and paths in `src/train_fp.py`, `analysis/compare.py` and the tests,
  comments in the configs, and the commands in `README.md`. Nothing computes differently.
  Earlier entries of this logbook and the run folders keep the paths of their time.
- Commands now read `python common/src/run_batch.py ... --splits 'common/splits/<pattern>.json'`.
- Checks: `python -m pytest common/tests baseline/tests representations/tests -q`: 277 passed,
  4 skipped (the same counts as before the move). `compare.py` written to a temporary folder
  gives CSV tables identical to the committed ones, and the same `COMPARISON.md` apart from the
  hand-written interpretation it includes from `results/notes/`.

## 2026-12-29: review fixes of the baseline branch merged

- The baseline branch received fixes from a review (prediction loader with `drop_last=False` in
  `common/src/train.py`, a placeholder `meta.json` for a new run folder, notes on
  `--retry-failed`); merged here without conflicts. `src/train_fp.py` predicts without a data
  loader and is not affected by the first fix. No committed run of this directory lost a
  prediction: in all 273 run folders the number of test rows in `predictions.csv` is twice the
  number of test reactions of the split file (both directions).
- Checks: `python -m pytest common/tests baseline/tests representations/tests -q`: 282 passed,
  4 skipped. `compare.py` written to a temporary folder gives tables identical to the committed
  ones.
