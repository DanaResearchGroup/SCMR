# DFT pretraining check

Results: [REPORT.md](REPORT.md) (written after the runs). This file is the design, fixed before them.

Question: does pretraining on the two DFT levels of RDB7 explain why the default CGR model gives a
scaffold-split MAE of 8.04 kcal/mol here against the published 5.07 (Spiekermann, Pattanaik and
Green, J. Phys. Chem. A 2022, Table 1, "Default")? And does such pretraining narrow the error on
reaction types that are absent from training?

Nothing in `baseline/src`, `baseline/configs`, `baseline/splits` or `baseline/runs` is changed by
this check, apart from optional, default-off additions to `src/train.py`. All runs of this check
live in `baseline/pretrain/runs/`. Energies are in kcal/mol; MAE is on test rows, both directions.

## Design, fixed before any run (2026-12-27)

### Data

RDB7 v1.0.1 (Zenodo record 6618262), three tables with the same columns:

| level | file | reactions | role |
|---|---|---:|---|
| B97-D3/def2-mSVP | `b97d3.csv` | 16,302 | stage 1 |
| ωB97X-D3/def2-TZVP | `wb97xd3.csv` | 11,926 | stage 2 |
| CCSD(T)-F12a/cc-pVDZ-F12 | `ccsdtf12_dz.csv` | 11,926 | stage 3 (target) |

Checked on the raw files before fixing the design:

- `wb97xd3.csv` holds exactly the reactions of `ccsdtf12_dz.csv` (same `idx`, identical
  atom-mapped SMILES). Its forward barriers differ from the coupled-cluster ones by an MAE of 3.65
  (mean difference +3.43, r = 0.984; MAE 2.63 after a linear fit on all reactions). This stage
  therefore adds a second label per reaction and no new reaction.
- `b97d3.csv` uses a different `idx` numbering, so its reactions are matched to the
  coupled-cluster ones by structure: the *connectivity key* of a reaction is the canonical SMILES
  of the reactant and of the product with explicit hydrogens kept and with atom maps, bond orders,
  aromaticity, formal charges, radical counts and stereo labels removed. 10,594 B97-D3 reactions
  match a coupled-cluster reaction (forward or reversed) and 5,708 match none; 10,572
  coupled-cluster reactions have a B97-D3 match. For the matches on the plain unmapped SMILES the
  B97-D3 forward barrier differs from the coupled-cluster one by an MAE of 7.02 (mean difference
  -6.80, r = 0.972).

Each DFT table is processed like the coupled-cluster table (same checks, both directions, reverse
barrier = forward barrier - reaction enthalpy, same bond-change reaction-type key).

### Model and training recipe

The frozen default model of the baseline (`configs/cgr_scaffold.yaml`: Chemprop 2.3.1 CGR,
explicit hydrogens, 50 epochs, checkpoint of lowest validation loss), trained in three stages:

1. B97-D3 from random initialisation, default learning rates (1e-4 / 1e-3 / 1e-4).
2. ωB97X-D3, initialised from the best checkpoint of stage 1.
3. CCSD(T)-F12a, initialised from the best checkpoint of stage 2.

In stages 2 and 3 every weight is trained (nothing frozen) and the three learning rates are ten
times lower (1e-5 / 1e-4 / 1e-5), following the paper's fine-tuning recipe (its Table S5:
1e-4 / 1e-3 / 1e-5 for pretraining and 1e-5 / 1e-4 / 1e-6 for fine-tuning, all weights
fine-tuned). Each stage runs 50 epochs with its own target scaler fitted on its own training rows;
the model seed of every stage is the seed of the target split. The training settings behind the
paper's "Default" row are not published, so this is our recipe, not a copy of theirs.

### Two variants

- **strict**: every reaction that is held out in the target split is also held out of both DFT
  stages (rules below). This is the variant that answers the question for unseen chemistry.
- **alldft**: stages 1 and 2 are trained once on all reactions of their table (95 % train, 5 %
  validation, by duplicate group, seed 0), including the DFT barriers of the reactions that are
  later tested; stage 3 then uses the target split. This is a diagnostic: the paper does not say
  whether test reactions were removed from pretraining (its Figure 2d caption reads "pretrained on
  all B97-D3 and ωB97X-D3 reactions"), and a model that has seen the ωB97X-D3 barrier of a test
  reaction has seen a value within about 3.65 of the answer. It is not a result about
  generalisation.

Hold-out rules of the strict variant, for a target split S (lists of coupled-cluster reaction IDs):

- Stage 2 (ωB97X-D3): the split S itself (same reaction IDs).
- Stage 1 (B97-D3): a B97-D3 reaction goes to *test* (never trained on) if it matches, by
  connectivity key in either direction, a reaction in the test or excluded list of S, or
  - scaffold splits: its reactant scaffold is the scaffold of any test reaction of S;
  - leave-one-type-out splits: its reaction-type key equals the held-out type key of S.

  Otherwise it goes to *validation* if it matches a validation reaction of S or (scaffold splits)
  has the scaffold of one; otherwise to *training*. If a B97-D3 duplicate group ends up in more
  than one part, the whole group moves to the most held-out of them (test before validation).

### Runs

| set | target splits | runs |
|---|---|---|
| strict, scaffold | `scaffold_seed0..4` | 5 chains of 3 stages |
| alldft, scaffold | `scaffold_seed0..4` | 2 pretraining runs + 5 stage-3 runs |
| learning-rate check | `scaffold_seed0`, `scaffold_seed1` | 2 stage-3 runs of the strict variant with the default learning rates |
| strict, leave one type out | `loto_T01..T23_seed0` (amended below: seeds 0 to 2) | 23 chains of 3 stages (amended: 69) |

The reference without pretraining is the existing headline run on the same split
(`baseline/runs/cgr_scaffold__*`, `baseline/runs/cgr_loto__*_seed0__seed0`).

### How the result will be read

Scaffold (mean test MAE over the five splits, paired with the runs without pretraining):

- The criterion of the baseline is unchanged: the published number counts as reproduced if the
  mean is at most 5.57.
- strict at most 5.57: pretraining explains the gap.
- strict above 5.57 and alldft at most 5.57: the published level is reached only when the DFT
  barriers of the test reactions are part of pretraining. Whether the paper did that cannot be
  decided from here.
- both above 5.57: the gap is not explained by pretraining as implemented here.
- Independently of the criterion, a variant is said to help materially if its mean MAE is lower
  than without pretraining by more than 0.5 and lower on all five splits (0.5 is the threshold used
  in the scaffold diagnostics; the s.d. over splits is 0.59).

Leave one type out (seed 0, 23 types): strict pretraining is said to narrow the error on unseen
types if the MAE pooled over reactions falls by more than 0.5 against the seed-0 runs without
pretraining (the s.d. of the pooled MAE over seeds is 0.08). The per-type differences are reported
but not interpreted one by one (the s.d. over seeds within a type is about 0.8).

Reference values that need no training are reported next to the models: the MAE of the raw
ωB97X-D3 barrier, and of its linear fit on the training rows, against the coupled-cluster barrier
on the test rows of each split.

Expectation written down beforehand (a guess, not a criterion): strict lowers the scaffold MAE to
roughly 6 to 7, because only stage 1 adds reactions (about 5,700 that have no coupled-cluster
counterpart); alldft lowers it to roughly 4 to 5; strict changes the leave-one-type-out error
little, because the held-out type is absent at every level.

### Amendments (2026-12-27, before any run)

- The leave-one-type-out set uses the three seeds of the baseline (`loto_T01..T23_seed0..2`, 69
  chains) instead of seed 0 only, so that it has a spread over seeds. The reading rule is the same,
  applied to the mean over the three seeds of the MAE pooled over reactions, paired by seed with the
  runs without pretraining.
- After the hold-out rules, strict stage 1 trains on about 4,700 to 5,700 B97-D3 reactions that have
  no coupled-cluster counterpart (4,810 to 4,910 for the scaffold splits), fewer than the 5,700 of
  the expectation above.
- Known limit of the strict leave-one-type-out rule: 1,176 of the 10,624 test reactions (seed 0, all
  folds) have no B97-D3 match. If B97-D3 assigned the same transition state to another product, that
  reaction stays in stage 1 under its own type. The results will therefore also be given separately
  for test reactions with and without a B97-D3 match.

## How to run

From the repository root, with the virtual environment of `baseline/README.md`, after steps 1 and 2 of
the baseline (`baseline/data/processed/reactions.csv` must exist).

```
# 1. raw DFT tables (checksums pinned in baseline/data/checksums.json)
python baseline/data/download.py --files b97d3.csv wb97xd3.csv

# 2. processed DFT tables, counts in results/DFT_DATA.md
python baseline/pretrain/prepare_dft.py

# 3. stage-1 splits of the strict variant and the two alldft splits (already in splits/; the
#    script refuses to overwrite them without --force)
python baseline/pretrain/make_pretrain_splits.py --alldft \
    --targets 'baseline/splits/scaffold_seed*.json' 'baseline/splits/loto_T*_seed*.json'

# 4. runs: strict and alldft, scaffold
python baseline/pretrain/run_chains.py --variants strict alldft \
    --targets 'baseline/splits/scaffold_seed*.json' --jobs 4 --threads-per-job 1
#    learning-rate check (needs the strict stage-2 checkpoints of seeds 0 and 1)
python baseline/pretrain/run_chains.py --stage3-default-lr \
    --targets baseline/splits/scaffold_seed0.json baseline/splits/scaffold_seed1.json --jobs 2
#    strict, leave one type out
python baseline/pretrain/run_chains.py --variants strict \
    --targets 'baseline/splits/loto_T*_seed*.json' --jobs 4 --threads-per-job 1

# 5. tables (works at any time; lists what is missing)
python baseline/pretrain/collect_results.py
```

`run_chains.py --dry-run` lists every stage and its state. The same command continues an interrupted
batch; add `--retry-failed` to keep failed or stale run directories aside and rerun them. Checkpoints
are not in git: a chain can only be continued on the machine that holds the checkpoint of its last
completed stage. When that file is gone the chain stops with a message and nothing is changed.

## Files

| path | what |
|---|---|
| `prepare_dft.py` | raw DFT tables -> `baseline/data/processed/reactions_wb97xd3.csv` and `reactions_b97d3.csv` (not in git); connectivity keys and matching; writes `results/prep_dft_report.json` and `results/DFT_DATA.md` |
| `make_pretrain_splits.py` | hold-out rules of the strict variant, with a check of every split that recomputes keys and scaffolds from the SMILES; alldft splits |
| `run_chains.py` | runs the chains with `baseline/src/train.py --init-from`, using the functions of `baseline/src/run_batch.py` |
| `collect_results.py` | recomputes all metrics from `predictions.csv`; writes `results/TABLES.md` and the CSV files next to it |
| `configs/pt_stage1.yaml` | settings of `cgr_scaffold.yaml` without a regime |
| `configs/pt_finetune.yaml` | the same with the three learning rates ten times lower |
| `splits/b97_strict__<target>.json` | stage-1 split for one target split, with counts per rule |
| `splits/b97_alldft.json`, `splits/wb97_alldft.json` | 95:5 splits of the shared stages |
| `runs/` | run folders, same layout as `baseline/runs/` (checkpoints, Lightning logs and console output not in git) |
| `results/` | generated tables |
| `REPORT.md` | results and their reading, written by hand after the runs |

Tests: `baseline/tests/test_pretrain_*.py`.
