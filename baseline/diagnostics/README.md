# Diagnostics of the scaffold-split reproduction gap

Nothing in this folder is a headline result. The headline configuration (`baseline/configs/`),
the frozen split files (`baseline/splits/`), the training code (`baseline/src/`) and the run
folders (`baseline/runs/`) are not changed by anything here. The numbers in this folder explain
why the scaffold-split test MAE of the default Chemprop CGR model (8.04 ± 0.59 kcal/mol over
5 splits) is above the reproduction criterion fixed in advance (≤ 5.57 kcal/mol, from the
published 5.07 kcal/mol); they do not replace any number in `baseline/results/` and are not
read by `baseline/analysis/`.

Findings and conclusions: [`REPORT.md`](REPORT.md).

## Contents

| path | what |
|---|---|
| `analyse_scaffold.py` | no-training analysis of the existing runs and frozen splits: test-set composition, error per scaffold and per reaction type, in-distribution difficulty of the scaffold test reactions, chained versus scaffold-only units, validation versus test, pipeline checks; writes `results/analyse_scaffold.md` and CSV files |
| `make_scaffold_only_splits.py` | scaffold splits with the reactant scaffold as the only unit (the paper's definition), seeds 0 and 1, built with the functions of `baseline/splits/make_splits.py`; writes `splits/scaffold_only_seed<k>.json` |
| `authors_split.py` | adapter for the RDB7 split of the Chemprop benchmark data set (Zenodo 10078142, `data/barriers_rdb7/`): matches its rows to ours, describes the split, writes `splits/authors_rdb7_seed<k>.json` |
| `collect_runs.py` | test, validation and per-direction MAE of every diagnostic run next to the matching headline runs; writes `results/diagnostic_runs.md` |
| `configs/cgr_scaffold_v1defaults.yaml` | diagnostic config: the frozen scaffold config with four Chemprop v1 defaults (mean aggregation, V1 atom features, batch 50, 30 epochs) |
| `splits/` | diagnostic split files (same JSON format as `baseline/splits/`) |
| `runs/` | diagnostic run folders (same layout as `baseline/runs/`; checkpoints and Lightning logs not in git) |
| `results/` | tables written by the scripts |
| `REPORT.md` | report written from the tables in `results/` |

## Commands

From the repository root, with the virtual environment of `baseline/README.md`:

```
python baseline/diagnostics/analyse_scaffold.py
python baseline/diagnostics/make_scaffold_only_splits.py --seeds 0 1
python baseline/diagnostics/authors_split.py --source-dir <dir with train.csv, val.csv, test.csv>
python baseline/src/run_batch.py --config baseline/configs/cgr_scaffold.yaml \
    --splits 'baseline/diagnostics/splits/scaffold_only_seed*.json' --jobs 2 \
    --runs-dir baseline/diagnostics/runs
python baseline/src/run_batch.py --config baseline/configs/cgr_random.yaml \
    --splits 'baseline/diagnostics/splits/authors_rdb7_seed*.json' --jobs 2 \
    --runs-dir baseline/diagnostics/runs --batch-log baseline/diagnostics/runs/batch_log_authors.tsv
python baseline/src/run_batch.py --config baseline/diagnostics/configs/cgr_scaffold_v1defaults.yaml \
    --splits baseline/splits/scaffold_seed0.json baseline/splits/scaffold_seed1.json --jobs 2 \
    --runs-dir baseline/diagnostics/runs --batch-log baseline/diagnostics/runs/batch_log_v1defaults.tsv
python baseline/diagnostics/collect_runs.py
```

The Chemprop benchmark archive (`data.tar.gz`, 1.6 GB, md5 57fef6993e9539ed8751a630c337e841)
is not stored in the repository. Only its folder `data/barriers_rdb7/` is needed:
`tar -xzf data.tar.gz -C <dir> data/barriers_rdb7/train.csv data/barriers_rdb7/val.csv data/barriers_rdb7/test.csv`.

The scaffold-only and benchmark split files pass the leak check of `baseline/src/common.py`
as follows: in the scaffold-only splits, the member of a duplicate group that falls into a
later part than its partner (val or test while the partner is in train) is moved to
`excluded`; the benchmark split is a reaction-level random split whose duplicate groups may
straddle parts, so its files carry the regime `random_ungrouped` and are trained with the
frozen `cgr_random.yaml` (model settings identical to `cgr_scaffold.yaml`).
