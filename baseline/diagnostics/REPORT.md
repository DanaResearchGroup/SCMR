# Why the scaffold-split MAE is 8.04 and not about 5.07 kcal/mol

Diagnostic report, 2026-12-20. Nothing here is a headline result. Every number comes from the
tables in `results/` (written by the scripts of this folder) or from the existing headline run
folders in `baseline/runs/`. MAE in kcal/mol on test rows (both directions) unless stated.

## Starting point

| | value |
|---|---|
| Our scaffold split, default Chemprop v2.3.1 CGR, no pretraining, 5 splits | 8.04 ± 0.59 (7.31, 8.36, 8.17, 8.79, 7.59) |
| Our random split, same model | 5.37 ± 0.10 |
| Criterion fixed in advance | scaffold MAE ≤ 5.57 (published 5.07 + 0.5) |
| Published 5.07 (Spiekermann et al. 2022, Table 1, "Default") | first fold only, single model, Chemprop v1 defaults, with pretraining on B97-D3 and ωB97X-D3 data |

Eight diagnostic training runs were made (budget eight): 2 scaffold-only splits, 2 runs on the
Chemprop benchmark split, 4 runs with Chemprop v1 defaults. All used 1 torch thread each, two or
four at a time, the frozen code and, except for the v1-defaults runs, the frozen configs.

## 1. Checks without training (`results/analyse_scaffold.md`)

### 1a. What the scaffold test sets contain

| | scaffold (5 splits, mean) | random (5 splits, mean) |
|---|---|---|
| test reactions with an acyclic reactant | 0 % | 27.6 % |
| scaffolds in the test set | 47.6 (37 to 64) | 153 |
| share of the largest test scaffold | 19.1 % | 27.6 % (the acyclic set) |
| reaction-type distance test vs train (TVD) | 0.24 | 0.08 |
| test reactions of types with < 50 training reactions | 5.6 % | 4.8 % |
| heavy atoms in the reactant, test / train | 6.47 / 6.37 | 6.38 / 6.38 |
| barrier mean / s.d., test rows | 61.9 / 31.6 | 62.4 / 30.5 |

The acyclic reactants (3,271 reactions, 27 % of the data) form one unit that is larger than the
test set, so it is always in training; the same holds for the four largest ring scaffolds. The
scaffold test sets therefore consist only of ring-containing reactants from smaller scaffolds.
The barrier distribution of the test sets is the same as in training.

**These reactions are harder even in distribution.** About 41 % of the reactions of each
scaffold test set also fell into the test set of some random split. For those rows:

| scaffold split seed | scaffold-run MAE | random-run MAE on the same rows (in distribution) | difference | random-run per-type MAE, reweighted to the test set's type mix |
|---|---|---|---|---|
| 0 | 7.27 | 5.42 | 1.85 | 5.29 |
| 1 | 8.34 | 7.04 | 1.30 | 5.47 |
| 2 | 8.25 | 6.72 | 1.53 | 5.49 |
| 3 | 8.66 | 7.06 | 1.60 | 5.48 |
| 4 | 7.71 | 5.51 | 2.20 | 5.34 |
| mean | 8.05 | 6.35 | 1.70 | 5.41 |

Measured: the in-distribution error of the scaffold test reactions is 6.35 on average (not
5.37), and it ranks the five folds in the same order as the scaffold MAE. The fold-to-fold
spread of the scaffold MAE (7.31 to 8.79) follows the difficulty of the reactions that happen
to land in the test set (5.42 to 7.06); the scaffold penalty itself is fairly constant (1.3 to
2.2). The reaction-type mix alone does not explain the difficulty (reweighted 5.41): the harder
reactions are hard within their types. In the random runs, acyclic reactants have MAE 4.54 and
ring reactants 5.69, and the error grows with size (random runs: 3.53 at 5 heavy atoms, 4.82 at
6, 6.22 at 7; scaffold runs: 6.95, 7.41, 8.68).

So of the 2.67 kcal/mol between random (5.37) and scaffold (8.04), about 1.0 is the test-set
composition (only ring systems, larger molecules) and about 1.7 the novelty of the scaffold.

### 1b. Where the error sits

The error is spread out: the 10 scaffolds with the largest share of absolute error hold 40.1 %
of the test rows and 34.9 % of the error (139 scaffolds appear in a test set over the five
seeds); removing the top 1, 3 or 5 scaffolds does not lower the MAE (8.12, 8.56, 8.56). The
scaffold-split MAE is higher than the random-split MAE of the same reaction type for 23 of 24
types with at least 100 test rows (median ratio 1.49), and higher than the random-split MAE of
the same scaffold for 20 of 24 scaffolds (median ratio 1.23). No single scaffold or type carries
the gap.

### 1c. Unit definition (chained versus scaffold only)

The chained unit (same scaffold or same duplicate group) joins 12 scaffolds (5,394 reactions):
acyclic, C1CC1 and C1CO1, which are big units on their own anyway, and 9 smaller scaffolds (677
reactions: C1CCOC1, c1ccoc1, O=C1CCC1, C1CC2OC12, N=C1CCO1, N=C1CCC1, N=C1CCCO1, O=C1CCCN1,
C1C2CC1C2). With scaffold-only units (205 units) the five big units (acyclic 3,271, C1CC1 938,
C1CN1 767, C1CO1 508, c1cc[nH]c1 400; sum 5,884) are still always in training. The only
difference is that those 9 smaller scaffolds can be test scaffolds (87 to 357 test reactions per
seed). The test sets of the two definitions overlap little (Jaccard 0.11 to 0.39 for the same
seed), but their composition is the same: 0 % acyclic, similar type distance and in-distribution
difficulty (`results/unit_definition.csv`).

### 1d. Validation versus test, learning curves

| | val MAE (mean) | test MAE (mean) | best epoch | training RMSE at epoch 49 | best val RMSE |
|---|---|---|---|---|---|
| random (5) | 5.31 | 5.37 | 44 to 48 | about 2.5 | 7.8 to 9.0 |
| scaffold (5) | 8.15 | 8.04 | 23 to 49 | about 2.5 | 10.7 to 12.5 |

The scaffold validation sets are themselves scaffold-disjoint and give the same error as the
test sets on average (per seed the difference is -1.16 to +1.14, from which fold is easier).
The models fit the training rows to about 2.5 kcal/mol RMSE (training loss of the last epoch)
while the validation error stops improving after about epoch 25: strong over-fitting, as
expected for a default model without regularisation. The checkpoint with the lowest validation
loss is used, so the over-fitting costs little (scaffold val RMSE at epoch 24 vs best: 0.1 to
0.8).

### 1e. Pipeline checks

- Featurisation: for sample reactions, every explicit H is a graph node (9 nodes for a
  9-atom reactant), atoms are matched by atom-map number, and the difference features are
  non-zero only on atoms and bonds that change. With explicit H, the hydrogen-count atom
  features are zero on both sides (the H atoms are neighbours, not counts), so for reactions in
  which no heavy atom changes degree or hybridisation the reaction is described only by the
  bond-difference features. This is how the CGR works with explicit H in Chemprop v1 as well;
  not a bug.
- Target scaling: standard scaler fitted on training rows only (mean 62.3, s.d. 30.2 in the
  scaffold runs); predictions are unscaled by the model.
- Reverse rows: reverse barrier = forward barrier - dh exactly (max deviation 3e-14). 69 rows
  have a negative barrier (all reverse, minimum -9.70); their test MAE is 7.72 (scaffold, n=17)
  and 6.66 (random, n=31), not extreme. Forward and reverse MAE are similar (scaffold 7.81 and
  8.28). The model does not enforce forward - reverse = dh (MAE of that difference 9.42 on
  scaffold test rows), which is a property of the model, not an error.
- Checkpoint selection: lowest validation loss, as in the CLI; validation never touches test
  rows; the split check refuses straddling duplicate groups.
- Mean signed error per scaffold fold is -1.33 to +1.63 (random: about +0.3): a fold-dependent
  offset, consistent with distribution shift, not with a scaling error.

No sign of a bug was found.

## 2. The Chemprop benchmark split (`results/authors_split.md`)

Zenodo record 10078142 ("Benchmark Data for Chemprop") has one file, `data.tar.gz` (1.63 GB,
md5 57fef6993e9539ed8751a630c337e841, checksum verified). Its 105 entries are data folders only
(`data/<benchmark>/{train,val,test}.csv` and inputs); there are no results, scores or logs, so
**the published test MAE of this benchmark could not be obtained from the reachable sources.**
Only `data/barriers_rdb7/` was extracted (outside the repository).

| property | finding |
|---|---|
| rows | 23,852 (train 19,082, val 2,386, test 2,384), columns `smiles, ea` |
| data | every row matches one of our rows one-to-one (atom-mapped SMILES and barrier); largest barrier difference 3.6e-14: the same CCSD(T)-F12 barriers as `ccsdtf12_dz.csv`, with reverse rows |
| directions | both directions of every reaction in the same part |
| split | 80:10:10 by reaction (9,541 / 1,193 / 1,192); 100 % of the test reactions have a reactant scaffold that also occurs in training, 28.2 % of them are acyclic, 153 test scaffolds: a random split, not a scaffold split |
| duplicate groups | 20 of the 59 two-reaction groups straddle parts |

So this split is the counterpart of our random split, not of our scaffold split. Our frozen
default configuration on it (config `cgr_random.yaml`, identical model settings):

| run | test MAE | val MAE |
|---|---|---|
| benchmark split, model seed 0 | 5.57 | 5.35 |
| benchmark split, model seed 1 | 5.33 | 5.25 |
| mean | 5.45 | 5.30 |
| for comparison: our random splits (85 % training) | 5.37 ± 0.10 | 5.31 |

The default model gives the same error on the published random split as on ours (slightly
higher with 5 % less training data). This supports that our data, featurisation and training
loop behave as expected in distribution; it says nothing about the published scaffold number.

## 3. Scaffold-only units (`results/diagnostic_runs.md`)

Split files `splits/scaffold_only_seed{0,1}.json`: same seeds, ratios and filling rule as the
frozen scaffold splits, scaffold as the only unit. 14 (seed 0) and 15 (seed 1) duplicate groups
straddle parts (all reverse pairs written as two entries whose reactants have different
scaffolds, e.g. a ring opening and its reverse); the member in val or test was excluded, leaving
1,184 and 1,180 test reactions.

| seed | chained units (headline) | scaffold only | difference |
|---|---|---|---|
| 0 | 7.31 | 7.82 | +0.51 |
| 1 | 8.36 | 8.15 | -0.21 |
| mean | 7.84 | 7.99 | +0.15 |

The unit definition does not lower the error. The differences have both signs and follow the
in-distribution difficulty of the reactions in each test set (seed 0: 5.42 chained, 5.47
scaffold-only; seed 1: 7.04 and 6.42).

## 4. Chemprop v1 defaults (`configs/cgr_scaffold_v1defaults.yaml`)

Hypothesis, stated before the runs: the paper's "Default" model used Chemprop v1 defaults, which
differ from the v2.3.1 defaults in four settings that we can set in v2: mean instead of norm
(sum / 100) aggregation, v1 atom features, batch size 50 instead of 64, 30 instead of 50 epochs
(the FFN is the same: v1 `ffn_num_layers 2` is v2 `ffn_num_layers 1`). Mean aggregation does not
grow with molecule size and fewer epochs over-fit less, so v1 defaults might generalise better
to new scaffolds, which are larger on average. Criterion: lower by more than 0.5 on the paired
seeds would mean the defaults explain a material part of the gap.

| seed | v2 defaults (headline) | v1 defaults | difference |
|---|---|---|---|
| 0 | 7.31 | 6.89 | -0.42 |
| 1 | 8.36 | 8.28 | -0.08 |
| 2 | 8.17 | 8.07 | -0.10 |
| 3 | 8.79 | 8.30 | -0.49 |
| mean | 8.16 | 7.89 | -0.27 |

The v1 defaults are lower on all four seeds, by 0.27 on average (0.08 to 0.49), below the 0.5
criterion. The run-to-run noise with the split fixed was not measured, so a 0.3 difference is
suggestive, not established. The v1 defaults take 30 epochs and about 12 minutes instead of 22.

## Conclusions per hypothesis

*Note added 2026-12-29: this section and the overall conclusion below are the state of
2026-12-20 and are kept as written. Their inference about pretraining was tested afterwards and
did not hold in that form: pretraining with the test reactions held out lowers the scaffold MAE
only from 8.04 to 7.60 (`../pretrain/REPORT.md`). The explanation that the later runs support is
in the addendum at the end of this report: the scaffold split computed on atom-mapped reactants
(8.04 to 5.97), together with pretraining on tables that are split separately (5.97 to 4.75).*

| hypothesis | test | measured | conclusion |
|---|---|---|---|
| bug in our pipeline | featurisation, scaling, reverse rows, checkpointing; run on the published random split | in-distribution MAE 5.45 on the published split vs 5.37 on ours; no faulty step found | no evidence of a bug |
| our scaffold test sets are unusually hard | composition, in-distribution error of the same reactions | no acyclic reactants in test; in-distribution MAE of the test reactions 6.35 (5.42 to 7.06) vs 5.37 | yes, about 1.0 of the 2.7 random-to-scaffold gap; this follows from scaffold splitting of RDB7 (the acyclic set is always in training) and applies to the paper's split too |
| chaining duplicate groups into units changes the test set | scaffold-only splits, 2 seeds | 7.99 vs 7.84 on the same seeds | no effect on the error |
| reverse rows, negative barriers | per-direction error, negative-barrier rows | forward 7.81, reverse 8.28; 69 negative rows, not extreme | not a cause |
| v1 versus v2 defaults | v1 defaults, 4 paired seeds | -0.27 on average (-0.08 to -0.49) | small; at most a few tenths |
| single-fold reporting | spread over our 5 folds | 7.31 to 8.79 (s.d. 0.59), driven by the in-distribution difficulty of each fold | a single fold can differ from the mean by about 0.7 either way |
| pretraining | not tested (needs a pretraining stage that the training code does not have) | - | most likely the largest remaining part (inferred, below) |

## Overall conclusion

Measured: there is no sign of a bug (the same model reproduces our random-split error on the
published Chemprop benchmark split, which turns out to be a random, not a scaffold, split), the
unit definition does not matter, and Chemprop v1 defaults lower the scaffold MAE by only about
0.3 (7.89 over four seeds). The scaffold MAE is the in-distribution difficulty of the test
reactions (6.35 on average, never acyclic) plus a fairly constant scaffold penalty of about 1.7,
and the fold-to-fold spread of 7.31 to 8.79 follows the difficulty of each fold. Inferred, not
measured: the published 5.07 was obtained with pretraining on two DFT levels; the paper's own
ratio with and without transfer learning for its final model (2.98 / 4.07 = 0.73) applied to
our v1-defaults mean of 7.89 gives about 5.8, and applied to our easiest fold with v1 defaults
(6.89) about 5.0, so pretraining together with fold choice would cover the remaining gap.
Unexplained: whether pretraining helps the default model by the same factor as the final model,
and how hard the paper's first fold was; neither can be checked without a pretraining run (the
ωB97X-D3 and B97-D3 files are in the RDB7 record) or the paper's fold assignment.

## Addendum, 2026-12-27: scaffolds computed on atom-mapped reactants

Written before the runs of this addendum. Background: the DFT pretraining check
(`baseline/pretrain/`) gave a scaffold MAE of 7.60 with test reactions held out of pretraining and
3.10 with their DFT barriers included, so pretraining as implemented there does not produce 5.07.
The paper's Table 1 also has a number that involves no pretraining at all: its "Default" model
trained on B97-D3 alone gives 6.74 on the first fold, while our stage-1 models, trained on B97-D3
alone with scaffold-disjoint hold-out, give 7.85 to 8.84 on their held-out B97-D3 reactions. The
difference therefore exists before any transfer learning.

**Observation in the code.** In Chemprop v1 up to 1.5.2 (checked in the PyPI releases 1.3.1, 1.4.1,
1.5.0 and 1.5.2), `generate_scaffold` passes the reactant of a reaction to
`MurckoScaffoldSmiles` with its atom-map numbers; release 1.6.1 clears the map numbers first. The
paper (2022) describes its split as Chemprop's scaffold split on the reactant. With map numbers
kept, the scaffold SMILES carries the numbers of the ring atoms, and the same ring system numbered
differently in two reactants counts as two scaffolds.

**Measured on RDB7 before any run** (`make_mapped_scaffold_splits.py`): the 11,926 reactions have
1,155 distinct reactants, 205 scaffolds, and 465 scaffolds when map numbers are kept. In splits on
the mapped scaffold (same seeds, ratios and filling rule), 82 to 91 % of the test reactions have a
reactant whose ring scaffold also occurs in training (0 % in our scaffold splits); test reactants
themselves never occur in training, and acyclic reactants are still never tested. If each table is
split on its own (B97-D3 has 16,302 reactions, so its split differs), 35 to 53 % of the
coupled-cluster test reactions have their B97-D3 counterpart in the B97-D3 training set.

**Hypothesis.** The published scaffold-split numbers were obtained on splits of this kind.
Whether the authors used this function on mapped SMILES cannot be read from the paper; this is a
test of whether it would reproduce their numbers, not a statement about what they did.

**Runs** (frozen default model, 50 epochs, seeds 0 to 4, runs in `diagnostics/runs/`):

| set | data and split | compared with (paper, Table 1, "Default", first fold) |
|---|---|---|
| M1 | coupled cluster, `mapped_scaffold_seed<k>`, no pretraining | no published counterpart |
| M2 | B97-D3, `b97_mapped_scaffold_seed<k>`, no pretraining | 6.74 |
| M3a | ωB97X-D3, `mapped_scaffold_seed<k>`, initialised from M2, learning rates of `pretrain/configs/pt_finetune.yaml` | 5.30 |
| M3b | coupled cluster, `mapped_scaffold_seed<k>`, initialised from M3a, same learning rates | 5.07 |

**Reading, fixed beforehand.** A published number counts as reproduced when the mean over our five
splits is within 0.5 of it (the tolerance of the baseline), noting that the published values are
single folds. If M2 reproduces 6.74 and M3b reproduces 5.07, the split definition, together with
pretraining on tables that are split separately, accounts for the gap. If M2 does but M3b does not,
the split accounts for the part without pretraining only. If M2 does not, this hypothesis is
rejected.

### Results of the addendum (2026-12-28)

Test MAE in kcal/mol, both directions, five splits (seeds 0 to 4), mean ± sample s.d.

| set | what | our splits on mapped scaffolds | paper, Table 1, "Default", first fold | difference of the mean |
|---|---|---|---|---|
| M2 | B97-D3, no pretraining | 6.44 ± 0.27 (6.07, 6.45, 6.41, 6.83, 6.42) | 6.74 | -0.30 |
| M3a | ωB97X-D3, initialised from M2 | 4.85 ± 0.37 (4.29, 5.05, 5.23, 4.71, 5.01) | 5.30 | -0.45 |
| M3b | CCSD(T)-F12a, initialised from M3a | 4.75 ± 0.43 (4.10, 5.06, 5.17, 4.58, 4.85) | 5.07 | -0.32 |

For comparison, on our scaffold splits (map numbers removed before the scaffold is computed): the
stage-1 B97-D3 models of the pretraining check give 7.85 to 8.84 on their held-out B97-D3
reactions, and the coupled-cluster MAE is 8.04 ± 0.59 without pretraining and 7.60 ± 0.48 with
pretraining that holds the test reactions out.

**Reading, by the rule fixed beforehand.** All three means are within 0.5 of the published values,
so M2 reproduces 6.74 and M3b reproduces 5.07: a scaffold split computed on atom-mapped reactants,
together with pretraining on tables that are each split on their own, accounts for the gap between
our 8.04 and the published 5.07. Our means are 0.3 to 0.45 below the published single-fold values;
the settings of the published "Default" row (Chemprop v1 defaults, epochs, learning rates) are not
known in detail and were not matched.

**What this does and does not show.** Measured: on such splits the default model gives the
published errors, and 82 to 91 % of the test reactions then have their ring scaffold in training.
Inferred: that the paper's splits were of this kind. The paper does not say whether map numbers
were removed, and the authors' split files were not available to us; the Chemprop code of that time
keeps the map numbers.

M1, added when its runs finished: coupled cluster on `mapped_scaffold_seed<k>` without pretraining
gives 5.97 ± 0.30 (5.44, 6.14, 6.01, 6.21, 6.03). So on these splits pretraining on the separately
split tables lowers the error by 1.22 on average (to 4.75), against 0.45 on our scaffold splits with
the test reactions held out of pretraining; and the split definition alone moves the error without
pretraining from 8.04 to 5.97, close to the 5.37 of random splits.
