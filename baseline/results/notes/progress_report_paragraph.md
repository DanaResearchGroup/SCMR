# Draft paragraph for the course progress report

*Draft, not yet sent; revised 2026-12-28 after the gap to the published number was explained and the pretraining check finished. The numbers it uses and their sources are listed below the paragraph.*

We trained a default Chemprop condensed-graph-of-reaction model on CCSD(T)-F12 barrier heights
from RDB7 (11,926 reactions) and measured how its error grows on reactions of a kind not seen in
training. On random splits the test MAE is 5.37 ± 0.10 kcal/mol; on scaffold splits it is 8.04
kcal/mol, above the published 5.07. The difference comes from the split: on scaffold splits
computed on atom-mapped reactants, as Chemprop built them at the time, the same model with DFT
pretraining gives 4.75 ± 0.43, so our splits are the stricter test. Pretraining with the test
reactions held out lowers the 8.04 only to 7.60 and leaves the error on unseen reaction types
unchanged (10.98 against 11.08). The main problem is
the generalisation gap: when a whole reaction type is left out, the MAE rises to 11.08 kcal/mol,
2.06 times the random-split value, and up to 18.85 kcal/mol for single types. A second problem
is that RMG family labels cover only 12 % of RDB7, so reaction types were defined from the bond
changes in the atom maps (23 types with at least 100 reactions). Next, we will compare existing
reaction representations (reactant and product graphs, the condensed graph, reaction SMILES and
3D geometries, with transition-state geometries as an upper bound) on the same frozen splits and
budget, with leave-one-type-out as the main test. A near-term check is the published easy, intermediate
and difficult subsets of RDB7.

## Numbers used and where they come from

| number | meaning | file |
|---|---|---|
| 11,926 | reactions in RDB7 after preparation | `baseline/data/DATA_CARD.md` |
| 5.37 ± 0.10 kcal/mol | random-split CGR test MAE, mean ± s.d. over 5 splits | `baseline/results/summary.md` (also `headline.json`) |
| 8.04 kcal/mol | scaffold-split CGR test MAE, mean over 5 splits (± 0.59) | `baseline/results/summary.md` |
| 5.07 kcal/mol | published scaffold-split MAE, default settings, first fold | `baseline/results/RESULTS.md` (headline item 1) |
| 4.75 ± 0.43 kcal/mol | default model with DFT pretraining on scaffold splits of atom-mapped reactants, 5 splits | `baseline/diagnostics/REPORT.md` (addendum) |
| 7.60 kcal/mol | scaffold-split MAE with DFT pretraining that holds the test reactions out (± 0.48) | `baseline/pretrain/results/TABLES.md` |
| 10.98 kcal/mol | LOTO pooled MAE with DFT pretraining that holds the test type out, mean over 3 seeds (± 0.19; paired difference -0.09 ± 0.20) | `baseline/pretrain/results/TABLES.md`, `baseline/pretrain/REPORT.md` |
| 11.08 kcal/mol | LOTO CGR test MAE pooled over reactions, mean over 3 seeds (± 0.08) | `baseline/results/summary.md` |
| 2.06 | LOTO pooled MAE / random-split MAE | `baseline/results/headline.json` (`3_gap_ratios`), `RESULTS.md` |
| 18.85 kcal/mol | largest per-type LOTO MAE (type T11) | `baseline/results/loto_per_type.csv` |
| 12 % | 1,481 of 11,926 reactions with an RMG family label | `baseline/data/DATA_CARD.md` (Families) |
| 23 types | bond-change types with at least 100 reactions | `baseline/data/DATA_CARD.md` (Reaction types), `baseline/results/loto_folds.csv` |
