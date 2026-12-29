# Reaction representations: separate graphs and fingerprints against the CGR

## Question

The CGR baseline (`baseline/`) has a test MAE of 5.37 kcal/mol on random splits of RDB7 and
11.08 kcal/mol on reaction types left out of training (leave-one-type-out, LOTO), a ratio of
2.06. Does this out-of-distribution penalty depend on how the reaction is given to the model?

Four inputs are compared on the same frozen split files, with the same training budget:

| name | input | uses the atom mapping | the two sides meet | status |
|---|---|---|---|---|
| `cgr` | condensed graph of reaction (one graph, changed bonds marked) | yes | before message passing | done (`baseline/`) |
| `mapped_difference` | two separate molecular graphs, one shared encoder; atom embeddings subtracted atom by atom, then aggregated | yes | after message passing, per atom | this directory |
| `two_graph` | two separate molecular graphs, one shared encoder; pooled vectors concatenated | no | after pooling | this directory |
| `fp` | Morgan count difference fingerprint (products minus reactants) into the same feed-forward network | no | fixed, not learned | this directory |

`cgr` and `two_graph` differ in two things at once (the atom mapping, and where the two sides
are combined). `mapped_difference` separates them: it has the information of the CGR and the
encoder of `two_graph`.

Not in this comparison: reaction SMILES and 3D inputs.

## Design

- Data, row order, both reaction directions, split files and seeds: exactly those of the
  baseline (shared in `common/data`, `common/splits`; model seed = split seed).
- Regimes: `random` (5 splits), `scaffold` (5), `lofo` (4 families x 3 seeds), `loto`
  (23 types x 3 seeds): 91 runs per model. `random_ungrouped` is not run (it only measured
  duplicate leakage for the baseline).
- `two_graph` (`configs/two_graph_*.yaml`, trained by `common/src/train.py`): Chemprop 2.3.1
  multicomponent model. Each side of the reaction is one graph (several molecules of a side
  form one disconnected graph) with explicit hydrogens; the atom-map numbers are removed from
  the SMILES before featurisation. One bond-message-passing network encodes both sides
  (`mpn_shared`); the two pooled 300-vectors are concatenated, reactant first, and go to the
  feed-forward network. Every other setting equals the CGR configs (tested in
  `tests/test_rep_configs.py`). 408,301 parameters against 342,901 for the CGR model.
- `mapped_difference` (`configs/mapped_difference_*.yaml`, trained by `common/src/train.py`
  with the model of `common/src/mapped_difference.py`): the same two graphs and shared
  encoder as `two_graph`, but the atom-map numbers are kept and the atoms of both graphs are
  put in map-number order. The reactant embedding of every atom is subtracted from its product
  embedding, every difference vector goes through one dense layer (300 -> 300, ReLU), the
  results are aggregated over the atoms (Chemprop's `norm` aggregation) and go to the
  feed-forward network. This is the scheme of the dual-network model of Grambow, Pattanaik and
  Green (J. Phys. Chem. Lett. 11, 2992 (2020)); the dense layer is needed, since without it the
  sum over atoms of the differences would equal the difference of the two pooled vectors and
  the mapping would have no effect. 408,601 parameters.
- `fp` (`configs/fp_*.yaml`, trained by `src/train_fp.py`): RDKit Morgan count fingerprint,
  radius 3, 2048 entries, explicit hydrogens kept, computed for each side and subtracted. The
  network (one hidden layer of 300, ReLU), loss, optimiser, learning-rate schedule, batch size,
  50 epochs and the choice of the epoch with the lowest validation loss are those of the
  Chemprop models. Radius and length are not tuned. This model is a reference point (what a
  fixed, non-learned description of the change gives), not a candidate.
- No hyperparameter search, no pretraining and no ensembling for any model.

## Decision rule (fixed on 2026-12-27, before any full run of the new models)

Numbers are test MAE in kcal/mol, computed as in `baseline/results/RESULTS.md` ("pooled over
reactions": the test rows of all folds of a seed pooled, then mean over the 3 seeds).

1. **Error on unseen reaction types.** D = pooled LOTO MAE of `two_graph` minus that of `cgr`.
   The two models are said to differ only if both hold: |D| is at least 0.5 (the tolerance used
   for the reproduction criterion of the baseline; the seed-to-seed s.d. of the pooled CGR value
   is 0.08), and a two-sided Wilcoxon signed-rank test on the 23 per-type differences (per-type
   MAE averaged over seeds first) gives p < 0.05. Otherwise the result is "no detectable
   difference".
2. **Generalisation gap.** G = pooled LOTO MAE / mean random-split MAE, per model. The gaps
   are said to differ only if |G(`two_graph`) - G(`cgr`)| is at least 0.15 and larger than
   twice its standard error (propagated from the standard errors of the four means: s.d. over
   the 3 seeds and over the 5 random splits, divided by the square root of their number).
3. A smaller gap counts as better generalisation only together with rule 1: if `two_graph` has
   the smaller gap but is not better on unseen types (D not below -0.5), the smaller gap is
   reported as the consequence of a larger in-distribution error.
4. Everything else is descriptive and carries no verdict: LOFO (4 families), the scaffold
   regime, forward and reverse rows, per-type differences, and all `fp` numbers.

Added on 2026-12-27 at 17:10 UTC, when the two-graph runs had started but none had finished
(the first results came about 37 minutes after the start at 17:00) and before any
`mapped_difference` run:

5. **Error in distribution.** Two models are said to differ on random splits only if their
   mean random-split MAEs differ by at least 0.5 and by more than twice the standard error of
   the difference (s.d. over the 5 splits divided by the square root of 5, for each model).
6. Rules 1, 2, 3 and 5 are applied to three pairs: `two_graph` against `cgr`,
   `mapped_difference` against `cgr`, and `mapped_difference` against `two_graph`.
7. **What the mapped variant decides**, separately in distribution (rule 5) and on unseen
   types (rule 1):
   - `mapped_difference` does not differ from `cgr` and is better than `two_graph`: the atom
     mapping is what matters; combining the two sides before message passing adds nothing
     detectable.
   - `mapped_difference` does not differ from `two_graph` and is worse than `cgr`: combining
     the two sides before message passing is what matters; the atom mapping alone adds nothing
     detectable.
   - `mapped_difference` is better than `two_graph` and worse than `cgr`: both contribute.
   - Any other pattern is reported as it is, without this reading.

Known limits of the test, stated in advance:

- The reaction types of LOTO are defined by the bond changes, which are exactly what the CGR
  marks in its input. A left-out type is therefore new in the input features of the CGR in a
  way it is not for a model that never sees bond changes; LOTO may be the harder test for
  `cgr`. LOFO (RMG families) is reported next to it for this reason.
- All models get 50 epochs. In the CGR runs the best epoch was 40 or later in 74 of 96 runs. A
  model that converges more slowly is at a disadvantage under a fixed budget; the best-epoch
  statistics of every model are reported.
- Single models, 3 seeds per fold; the 23 types differ in size and chemistry.

## Expectations from the literature (written before the runs)

- In distribution `two_graph` should be worse than `cgr`. Heid and Green (J. Chem. Inf. Model.
  62, 2101 (2022)) report 6.35 against 4.84 kcal/mol for a dual-graph model against the CGR
  on the omegaB97X-D3 barrier set (default settings, scaffold split), and 7.55 for their best
  tuned fingerprint model against 4.25 for the tuned CGR. van Gerwen et al. (Digital Discovery
  3 (2024), DOI 10.1039/D3DD00175J) find all models without atom-mapping information above 5.9 kcal/mol on RDB7
  barriers (random splits), including Chemprop without atom maps.
- For unseen reaction types no published number for a separate-graph model was found. On a
  reaction-core split of RDB7 with tuned models (ChemTorch, J. Chem. Inf. Model., DOI
  10.1021/acs.jcim.5c02645), the CGR goes from 4.10 (random) to 5.88, a SMILES model from 10.36
  to 13.75 and a DRFP fingerprint model from 14.50 to 14.75: the less structured inputs lose
  less but stay worse.

## Commands

From the repository root with the environment of `common/README.md` active, after the data
steps described there (download, prepare):

```
python common/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --config representations/configs/two_graph_random.yaml --splits 'common/splits/random_seed*.json'
python common/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --config representations/configs/two_graph_loto.yaml --splits 'common/splits/loto_*_seed*.json'
python common/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --trainer representations/src/train_fp.py \
    --config representations/configs/fp_loto.yaml --splits 'common/splits/loto_*_seed*.json'
```

and likewise for `scaffold` (`scaffold_seed*.json`) and `lofo` (`lofo_*_seed*.json`), and for
the `mapped_difference_*.yaml` configs (same command as for `two_graph`). A batch that was
interrupted continues with the same command plus `--retry-failed`. Tables, figures and the
report: `python representations/analysis/compare.py`.

Tests: `python -m pytest representations/tests -q` (everything:
`python -m pytest common/tests baseline/tests representations/tests -q`).

Timing on 4 cores (four 1-thread jobs side by side): about 44 s per epoch for `two_graph`
(25 s for `cgr`), so about 37 min per run and about 14 h for the 91 runs; about 1 min per `fp`
run. Measured for the full sets (sum over runs / wall time): `fp` 1.7 h / 0.5 h, `two_graph`
55.3 h / 14.1 h, `mapped_difference` 66.6 h / 18.0 h (31 to 53 min per run; the machine was
slower during the second half of these runs).

## Results

All 273 runs completed (2026-12-27 to 2026-12-29), none failed. Full tables, verdicts, figures
and the interpretation: [`results/COMPARISON.md`](results/COMPARISON.md).

Test MAE in kcal/mol (random, scaffold: mean over 5 splits; left-out family and type: pooled
over reactions, mean over 3 seeds):

| model | random | scaffold | left-out family | left-out type | ratio type / random |
|---|---|---|---|---|---|
| `cgr` (baseline) | 5.37 | 8.04 | 11.00 | 11.08 | 2.06 |
| `mapped_difference` | 7.04 | 9.63 | 12.51 | 13.27 | 1.88 |
| `two_graph` | 9.94 | 12.12 | 15.46 | 14.91 | 1.50 |
| `fp` | 12.58 | 16.01 | 17.16 | 17.86 | 1.42 |

Verdicts of the decision rule:

- `two_graph` is worse than `cgr` on unseen reaction types (higher on 22 of 23 types, Wilcoxon
  p = 2.38e-06) and in distribution. Its smaller ratio is the consequence of its larger
  in-distribution error (rule 3), not of better predictions for unseen types.
- `mapped_difference` is worse than `cgr` (higher on 18 of 23 types, p = 4.03e-05) and better
  than `two_graph` (lower on 19 of 23 types, p = 0.00214), in distribution as well. By rule 7,
  both the atom mapping and combining the two sides before message passing contribute.
- The order of the four models is the same in all four regimes, and every model loses a similar
  absolute amount when the reaction type is new (5.0 to 6.2 kcal/mol). The out-of-distribution
  penalty is not specific to the CGR input.

![Test MAE per regime and model](results/figures/regime_summary.png)
