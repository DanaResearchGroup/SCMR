*Hand-written; every number below is taken from the generated tables in this file, from
[diagnostics/REPORT.md](../diagnostics/REPORT.md) or from
[worst_cases/SUMMARY.md](worst_cases/SUMMARY.md) (written by
`python baseline/analysis/worst_cases.py`).*

### Update, 28 December 2026: the gap to the published number, and DFT pretraining

*Added after the baseline runs. Sources: the addendum of
[diagnostics/REPORT.md](../diagnostics/REPORT.md) and
[pretrain/results/TABLES.md](../pretrain/results/TABLES.md); the design of the pretraining check
was fixed before its runs in [pretrain/README.md](../pretrain/README.md). All values are test MAE
in kcal/mol, mean ± s.d. over five splits.*

**The gap between our 8.04 and the published 5.07 comes mostly from the split, and the rest
from pretraining on tables that were split separately; the model is the same.** Chemprop v1 up to version 1.5.2, current when the paper appeared, computed the scaffold
of a reaction on the reactant with its atom-map numbers attached (version 1.6 removes them
first). The same ring system numbered differently then counts as a different scaffold: RDB7 has
465 such scaffolds instead of 205, and 82 to 91 % of the test reactions of such a split have
their ring system in training, against none in our scaffold splits. On splits built that way,
with each table split on its own, the default model gives the published values within the
tolerance of 0.5 that was fixed before the runs:

| split | model | ours | published (Table 1, "Default", first fold) |
|---|---|---|---|
| scaffolds of atom-mapped reactants | B97-D3, no pretraining | 6.44 ± 0.27 | 6.74 |
| scaffolds of atom-mapped reactants | ωB97X-D3, initialised from the B97-D3 model | 4.85 ± 0.37 | 5.30 |
| scaffolds of atom-mapped reactants | CCSD(T)-F12a, initialised from the ωB97X-D3 model | 4.75 ± 0.43 | 5.07 |
| scaffolds of atom-mapped reactants | CCSD(T)-F12a, no pretraining | 5.97 ± 0.30 | none |
| our scaffold splits | CCSD(T)-F12a, no pretraining | 8.04 ± 0.59 | none |

The last two rows separate the two parts of the gap: the split definition alone takes the error
without pretraining from 8.04 to 5.97, and initialising from DFT models trained on separately
split tables takes it from 5.97 to 4.75.

Measured: the numbers above, and the content of the Chemprop releases. Inferred: that the paper's
splits were of this kind; the paper says it used Chemprop's scaffold split on the reactant and
does not say whether map numbers were removed. The 8.04 is therefore the same model on a stricter
test (no test reaction shares its ring system with a training reaction), and the pipeline
reproduces the published errors under the conditions the paper most likely had.

**DFT pretraining helps little when the test reactions are held out of it.** On our scaffold
splits, pretraining on B97-D3 and then ωB97X-D3 before the coupled-cluster data gives:

| pretraining | MAE | difference to no pretraining (paired) |
|---|---|---|
| none | 8.04 ± 0.59 | |
| test reactions held out of both DFT stages ("strict") | 7.60 ± 0.48 | -0.45 ± 0.15, lower on 5 of 5 splits |
| DFT barriers of all reactions, test reactions included ("alldft") | 3.10 ± 0.16 | -4.94 ± 0.50 |

The strict gain is below the 0.5 set beforehand as material. The reason is in the data: the
ωB97X-D3 table holds exactly the reactions of the coupled-cluster table, so it adds a second label
and no new reaction, and B97-D3 adds about 4,800 reactions after the hold-out. The alldft value is
not a result about generalisation: the ωB97X-D3 barrier of a test reaction is itself within 3.90
± 0.28 of the coupled-cluster value on these test sets (2.69 ± 0.20 after a linear fit), and a
model that has seen it reproduces it. With tables that are each split on their own, as in the
first table, 35 to 53 % of the coupled-cluster test reactions have their B97-D3 counterpart in the
pretraining set, which is why pretraining lowers the error more there (5.97 to 4.75).

**DFT pretraining does not narrow the error on unseen reaction types** *(added 28 December, after
the last runs; details in [pretrain/REPORT.md](../pretrain/REPORT.md))*. Strict pretraining for
leave one type out (23 types, three seeds, 69 chains; mean ± s.d. over the three seeds, MAE pooled
over reactions):

| test reactions | no pretraining | strict pretraining | difference (paired by seed) |
|---|---|---|---|
| all | 11.08 ± 0.08 | 10.98 ± 0.19 | -0.09 ± 0.20 |
| with a B97-D3 match (89 % of test rows) | 11.04 ± 0.06 | 10.99 ± 0.20 | -0.05 ± 0.20 |
| without a B97-D3 match | 11.41 ± 0.18 | 10.93 ± 0.09 | -0.48 ± 0.23 |

The rule fixed beforehand asked for more than 0.5; the difference is smaller than its spread over
seeds (+0.03, +0.01, -0.33). The held-out type is absent from every level of theory, so the DFT
stages bring no example of it: the B97-D3 model is as wrong on the held-out type at its own level
(11.49 averaged over types) as the coupled-cluster model is. The small gain sits in the test
reactions without a B97-D3 match, where the hold-out cannot be fully checked (B97-D3 may hold the
same reaction with another assigned product), so it may be a residual leak. The 2.06-fold error on
unseen reaction types therefore stands with and without pretraining.

### What was done

One model was trained and evaluated: the default Chemprop 2.3.1 condensed graph of reaction
(CGR) regressor, with explicit hydrogens as graph nodes, 50 epochs, the checkpoint of lowest
validation loss, no pretraining, no hyperparameter search and no ensembling. Every reaction is
used in both directions (the reverse barrier is derived, see the limitations). Five split
regimes were run: random (in-distribution reference), random without duplicate grouping,
scaffold (reproduction check), leave one RMG family out (LOFO, 4 families) and leave one
bond-change reaction type out (LOTO, 23 types, the main test). In total 96 CGR runs (5 + 5 + 5
splits, 4 × 3 and 23 × 3 folds × seeds), 96 runs of a mean-barrier reference model on the same
splits, and 2 sanity runs, all of which completed.

### The headline numbers in words

**Reproduction.** On random splits the test MAE is 5.37 ± 0.10 kcal/mol (mean ± s.d. over 5
splits). The published 2.6 kcal/mol is not comparable with it: it is a scaffold-split result of
the full model (pretraining on two DFT levels, tuned hyperparameters, the reaction enthalpy as
an extra input and an ensemble of 25 models). On scaffold splits the MAE is 8.04 ± 0.59
kcal/mol, against 5.07 (default settings, first fold) and 4.07 kcal/mol (final model without
transfer learning) in the paper. The criterion fixed before any run (at most 5.57) is **not
met**. The diagnostics ([diagnostics/REPORT.md](../diagnostics/REPORT.md)) found no pipeline
fault: the same model gives 5.45 on the Chemprop benchmark split of RDB7 (a random split)
against 5.37 on ours, the definition of the scaffold units has no effect, and Chemprop v1
defaults lower the scaffold MAE by only about 0.3. The gap was explained afterwards by the
definition of the scaffold split (see the update above): on scaffold splits computed on
atom-mapped reactants, as Chemprop built them when the paper appeared, the same model gives 4.75
± 0.43 against the published 5.07.

**Out of distribution.** Leaving one reaction type out gives 11.08 ± 0.08 kcal/mol pooled over
reactions and 11.39 ± 0.10 averaged over types (± over 3 seeds), with type MAEs from 7.64 to
18.85. Leaving one RMG family out gives 11.00 ± 0.49 pooled and 11.61 ± 0.82 averaged, with
family MAEs from 10.22 to 14.57.

**Generalisation gap.** Relative to the random-split MAE, the error on an unseen reaction type
is 2.06 times larger (pooled; 2.12 averaged over types), and on an unseen family 2.05 times
(2.16). The scaffold split lies in between (8.04, about 1.5 times).

**Mean-barrier baseline.** Predicting the training-set mean barrier gives 24.69 ± 0.44
(random), 24.52 ± 0.29 (random, ungrouped), 25.62 ± 1.44 (scaffold), 19.06 ± 0.01 (LOFO,
pooled) and 24.42 ± 0.00 kcal/mol (LOTO, pooled). The CGR model is far below this reference in
every regime, including the left-out ones: on each of the 23 left-out types its MAE is at most
about 70 % of the baseline's (largest: T11, 18.85 against 26.78). The one fold where it is
worse than the baseline is the family 1,3_Insertion_ROR (see below).

**Rate constants.** If a barrier error equal to the MAE translated directly into the rate
constant through exp(MAE/RT), with the pre-exponential factor unaffected, the typical error
would be a factor of 8.16e+03 at 300 K and 14.9 at 1000 K for random splits, 7.25e+05 and 57.3
for scaffold splits, 1.03e+08 and 253 for LOFO and 1.18e+08 and 264 for LOTO.

### What the worst folds and reactions have in common

These are observations on 23 types (and 4 families); the correlations are weak evidence (small
n, folds that differ in many ways at once, no correction for the number of properties tried).
Details: [worst_cases/SUMMARY.md](worst_cases/SUMMARY.md).

- *The five worst types (T11, T21, T10, T20, T09) all change only bonds between heavy atoms.*
  Over all 23 types, the 9 heavy-atom-only types average 13.76 kcal/mol and the 14 types with a
  hydrogen transfer 9.87 (Spearman ρ = −0.67 between H transfer and fold MAE, n = 23,
  permutation p = 0.001; with the number of heavy-atom bond changes ρ = 0.57, p = 0.005). The
  two properties overlap, and hydrogen-transfer types are the majority of RDB7, so this cannot
  separate "heavy-atom rearrangements are harder" from "there is more related training data for
  H-transfer types".
- *The worst types are not harder in distribution.* The random-split MAE of the same rows is
  5.55 for the five worst types against 5.38 over all 23; for T11 the left-out MAE is 4.47
  times its in-distribution MAE. The left-out penalty is therefore mostly novelty, not
  intrinsic difficulty. The correlation of fold MAE with in-distribution MAE is modest
  (ρ = 0.42, p = 0.048).
- *Distance of the fold's barriers from the training mean does not predict the error* (ρ = −0.06
  with the mean-barrier MAE, −0.33 with the absolute shift of the fold mean). The worst types
  instead have larger systematic offsets (mean |signed error| 7.28 against 3.65), and across
  all left-out rows the predictions are pulled towards the mean (slope of predicted on
  reference 0.822 for LOTO against 0.942 for random splits).
- *Similarity to training types helps weakly, if at all:* ρ = −0.36 (p = 0.09) with the number
  of reactions of neighbouring types (L3 keys differing by one count).
- *Concrete reactions behind the worst types.* T11 is mostly nitrile to isonitrile
  rearrangements (204 of 377 reactions), with the isonitrile written in charge-separated form;
  both directions are over-predicted (by 24.5 forward and 18.0 reverse). In T20, 104 of 160
  reactions are alkyne to vinylidene rearrangements; their reverse (vinylidene to alkyne)
  has reference barriers of 13.1 on average and is predicted at 32.8, which is what makes T20
  much worse in reverse (18.34) than forward (9.87). The same reaction class (54 reactions)
  is part of the Singlet_Carbene_Intra_Disproportionation family, where its reverse is
  predicted at 42.2 for a reference of 11.8; the family's reverse rows overall are
  over-predicted by 13.8. In T21 the large forward error comes from aromatic rings closing to
  bicyclic valence isomers, whose high barriers are under-predicted (two such groups of 18 and
  12 reactions have mean reference barriers of 93.3 and 94.7 and mean predictions of 62.7 and
  56.2).
- *Worst single reactions.* 15 of the 20 worst LOTO rows are reverse rows of T09 in which a
  carbene adds to an alcohol or ether with insertion into the C–O bond (two reactant
  molecules); their reference barriers are 88 to 104 kcal/mol and the predictions 10 to 26,
  while the forward direction of the same reactions is predicted with errors of 7.5 to 18.8.
  17 of the 20 have a carbene on the reactant side (9 % of all LOTO test rows). These reverse
  barriers are derived values (see the limitations), and the 15 reactions stand out in the data
  itself: their forward reaction enthalpies are 19 to 42 kcal/mol, against a median of 70.5 for
  the type, which is low for a reaction drawn as forming a free carbene. A mismatch between the
  drawn product and the computed product energy would explain both the low enthalpy and the
  high derived reverse barrier; this has not been checked. Over all LOTO rows, a carbene on the
  reactant side raises the MAE only modestly (12.27 against 11.24 without a carbene), so this
  is concentrated in a few reaction classes. The 20 worst random-split rows look different:
  no type dominates, 8 have a reference barrier above 120 kcal/mol (2 % of all rows), 15 form
  or break a ring bond (54 % of all rows), and for 10 the other direction is also among the
  5 % worst rows, i.e. the whole reaction is mispredicted, not one direction.

### Results within the folds that qualify the averages

- On 1,3_Insertion_ROR the CGR model (10.94 ± 2.66) is worse than the mean-barrier baseline
  (9.79). The seeds give 7.94, 13.02 and 11.85; the forward direction is over-predicted by
  11.8 on average. The family's barriers lie close to the training mean (shift +1.5), which
  makes the mean baseline unusually strong there.
- Training budget: the best epoch is 40 or later (0-based, 50 epochs) in 74 of the 96 CGR runs
  (median 44), and the training loss at the last epoch is still 0.64 times its value ten
  epochs earlier, while the best validation loss is 0.98 times the validation loss ten epochs
  before the end. Under the fixed 50-epoch default budget the validation loss has nearly
  levelled off while the training loss is still falling; whether a longer budget changes the
  results was not tested.
- Seed-to-seed variation is small against fold-to-fold variation in LOTO (root-mean-square
  s.d. over seeds within a type 0.78; s.d. of the 23 type means 2.91; largest seed s.d. 1.75
  for T20). In LOFO the two are comparable (1.65 against 2.00), so the ranking of the four
  families is not reliable.

### Limitations

- Only 1,481 of the 11,926 reactions (12 %) carry an RMG family label, so leave-one-family-out
  covers 4 families; this is why reaction types defined by bond changes are the main test.
- The type definition (L3: counts of broken, formed and order-changed bonds) merges chemically
  different reactions, and formal-charge resonance forms are not normalised, so the same
  chemistry drawn neutral or charge-separated can fall into different types (T11 is an example
  of a type dominated by charge-separated products).
- Reverse barriers are the forward barrier minus the 298 K reaction enthalpy, not separate
  CCSD(T)-F12 barriers, and are approximate; 69 of them are negative.
- Coverage: each reaction in RDB7 has one reactant and at most three products, so bimolecular
  radical reactions are almost absent; none of these numbers says anything about them.
- Single models with default hyperparameters and no ensembling; the per-type numbers have 3
  seeds each.
- Duplicates are rare in RDB7 (59 reverse pairs), so the comparison of grouped and ungrouped
  random splits has little power: the ungrouped split gives 5.53 against 5.37, a difference of
  0.16 kcal/mol of the same size as the split-to-split s.d. (0.13 and 0.10).
- Scaffold test sets never contain acyclic reactants (that unit is always in training), so the
  scaffold MAE describes ring-containing reactants only.

### Not done

The easy, intermediate and difficult subsets of RDB7 from the 2025 PCCP study
(`RDB7_refined.xlsx`) have not been joined to the predictions, so the errors are not yet broken
down by that difficulty label.
