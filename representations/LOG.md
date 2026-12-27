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
