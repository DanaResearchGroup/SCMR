# Reaction representations: separate graphs and fingerprints against the CGR

## Question

The CGR baseline (`baseline/`) has a test MAE of 5.37 kcal/mol on random splits of RDB7 and
11.08 kcal/mol on reaction types left out of training (leave-one-type-out, LOTO), a ratio of
2.06. Does this out-of-distribution penalty depend on how the reaction is given to the model?

Three inputs are compared on the same frozen split files, with the same training budget:

| name | input | uses the atom mapping | status |
|---|---|---|---|
| `cgr` | condensed graph of reaction (one graph, changed bonds marked) | yes | done (`baseline/`) |
| `two_graph` | reactant side and product side as two separate molecular graphs, one shared encoder, pooled vectors concatenated | no | this directory |
| `fp` | Morgan count difference fingerprint (products minus reactants) into the same feed-forward network | no | this directory |

Not in this comparison (possible later additions): a mapped variant of the two-graph model
(atom embeddings of the two sides subtracted atom by atom), reaction SMILES and 3D inputs.

## Design

- Data, row order, both reaction directions, split files and seeds: exactly those of the
  baseline (`baseline/data`, `baseline/splits`; model seed = split seed).
- Regimes: `random` (5 splits), `scaffold` (5), `lofo` (4 families x 3 seeds), `loto`
  (23 types x 3 seeds): 91 runs per model. `random_ungrouped` is not run (it only measured
  duplicate leakage for the baseline).
- `two_graph` (`configs/two_graph_*.yaml`, trained by `baseline/src/train.py`): Chemprop 2.3.1
  multicomponent model. Each side of the reaction is one graph (several molecules of a side
  form one disconnected graph) with explicit hydrogens; the atom-map numbers are removed from
  the SMILES before featurisation. One bond-message-passing network encodes both sides
  (`mpn_shared`); the two pooled 300-vectors are concatenated, reactant first, and go to the
  feed-forward network. Every other setting equals the CGR configs (tested in
  `tests/test_rep_configs.py`). 408,301 parameters against 342,901 for the CGR model.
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

From the repository root with the environment of `baseline/README.md` active, after the data
steps of the baseline (download, prepare):

```
python baseline/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --config representations/configs/two_graph_random.yaml --splits 'baseline/splits/random_seed*.json'
python baseline/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --config representations/configs/two_graph_loto.yaml --splits 'baseline/splits/loto_*_seed*.json'
python baseline/src/run_batch.py --runs-dir representations/runs --jobs 4 --threads-per-job 1 \
    --trainer representations/src/train_fp.py \
    --config representations/configs/fp_loto.yaml --splits 'baseline/splits/loto_*_seed*.json'
```

and likewise for `scaffold` (`scaffold_seed*.json`) and `lofo` (`lofo_*_seed*.json`). A batch
that was interrupted continues with the same command plus `--retry-failed`.

Tests: `python -m pytest representations/tests -q` (the baseline suite is
`python -m pytest baseline/tests -q`).

Timing on 4 cores (four 1-thread jobs side by side): about 44 s per epoch for `two_graph`
(25 s for `cgr`), so about 37 min per run and about 14 h for the 91 runs; about 1 min per `fp`
run.

## Results

Not available yet.
