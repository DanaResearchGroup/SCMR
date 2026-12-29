# 3D geometries as model input for reaction barriers

## Question

None of the 2D inputs tested so far (`representations/`) keeps its accuracy on reaction types left
out of training. Do 3D geometries transfer better, and how much of the error is due to not
knowing the transition state?

One network is trained on three inputs:

| name | reactant and product coordinates | transition state (TS) | role |
|---|---|---|---|
| `geo_rdkit` | RDKit (ETKDG and force field), built from the SMILES | no | control: nothing beyond the 2D structure |
| `geo_dft` | DFT (wB97X-D3/def2-TZVP) | no | the fair 3D test |
| `geo_dft_ts` | DFT | DFT | upper bound: the TS of a new reaction is not known in advance |

References, already trained on the same splits: `mapped_difference` (2D, same way of combining the
two sides) and `cgr` (best 2D model).

## Design

- **Network** (`src/geometry_model.py`): PaiNN encoder (3 layers, 128 features, 5 Angstrom cutoff),
  shared by all structures. It sees elements and coordinates only: no bonds, bond orders or
  charges. Atoms are aligned by map number and their vectors subtracted, `h_B - h_A`, with
  `h_TS - h_A` next to it in `geo_dft_ts`; then a dense layer, a sum over the atoms and a
  feed-forward network. Trained from scratch: pretrained potentials have seen reactions close to
  the left-out types, so they would not be a clean test.
- **Data**: rows, both directions, split files and seeds are those of the 2D models. Reactions
  without usable geometries are left out for all three versions (`results/geometry_report.json`)
  and, in every comparison, removed from the test rows of the 2D models too.
- **Training**: loss, optimiser, rows per batch and checkpoint rule as for the 2D models;
  200 epochs and their own learning rates, fixed before the first run and not tuned.
- **Runs**: 5 random, 5 scaffold, 12 left-out-family and 69 left-out-type runs per input. The
  smallest set that allows a verdict is 5 random splits and the 23 types with seed 0.

## Decision rule (fixed on 2026-12-29, before any training on full splits)

MAE in kcal/mol, both models of a pair on the same rows and splits.

1. **Unseen reaction types.** Two models differ only if their pooled leave-one-type-out MAEs differ
   by at least 0.5 and a two-sided Wilcoxon signed-rank test on the 23 per-type differences gives
   p < 0.05. Otherwise: no detectable difference.
2. **In distribution.** Two models differ only if their mean random-split MAEs differ by at least 0.5
   and by more than twice the standard error of the paired difference over the 5 splits.
3. **What each pair decides on unseen types**
   - `geo_dft` better than `cgr`: 3D input transfers better than the best 2D input. This is put
     down to the geometry only if `geo_dft` is also better than `geo_rdkit`; otherwise it is an
     effect of the network.
   - `geo_dft` against `mapped_difference`: the same scheme with a 3D and with a 2D encoder.
   - `geo_dft_ts` better than `geo_dft`: the TS structure holds information that reactant and product
     geometries do not give the network.
   - `geo_dft_ts` not better than `geo_dft`: this network, or the amount of data, is the limit. It
     does not show that the TS geometry lacks the information (see below).
4. Everything else (scaffold, families, single types, ratios) is descriptive.

**Checks before the left-out-type runs**, on validation rows of the random splits only:

- each version memorises 50 reactions (`configs/sanity_overfit50_*.yaml`);
- `geo_dft` is in the range of the published reactant and product model (3DReact: 4.93 on random
  splits, forward reactions only) and `geo_dft_ts` is clearly below `geo_dft`. If not, the network
  or its training is looked at first; changes are chosen on these validation rows and logged.

## Expectations (written before the runs; guesses except where a source is given)

| input | random | unseen types |
|---|---|---|
| `cgr` (measured) | 5.37 | 11.08 |
| `mapped_difference` (measured) | 7.04 | 13.27 |
| `geo_dft` | 5 to 7 | 10.5 to 13 |
| `geo_dft_ts` | 3 to 5.5 | 6 to 9.5 |

- 3DReact, reactant and product geometries: 4.93 against 4.35 for the CGR (random splits;
  arXiv:2312.08307).
- Karwounopoulos et al. (Digital Discovery 2025, DOI 10.1039/D5DD00240K), CGR model with 3D
  descriptors: reactant and product coordinates 3.64 to 3.46; true TS on unseen reaction cores 4.64 to
  3.36, predicted TS 4.56.
- PARC (arXiv:2612.05372), a pretrained potential fine-tuned on RDB7 energies and given all three
  geometries: 0.72 for unseen reactants. The TS geometry therefore holds enough information.

## Limits known in advance

- The product geometries come from the reaction-path search that found the TS (separate products were
  re-optimised afterwards), so their conformers may carry a trace of it. The control covers this only
  in part.
- The network differs from the 2D models in more than its input; only `geo_rdkit` against `geo_dft`
  and `geo_dft` against `geo_dft_ts` isolate the geometry.
- A gain from the true TS is not a usable method: a new reaction needs a predicted TS.
- One conformer per molecule.

## Commands

From the repository root, with the environment and the data steps of `baseline/README.md`:

```
python baseline/data/download.py --files wb97xd3.tar.gz --raw-dir geometry/data/raw \
    --checksums geometry/data/checksums.json          # 1.4 GB
python geometry/src/prepare_geometries.py --jobs 4
python baseline/src/run_batch.py --trainer geometry/src/train_3d.py --runs-dir geometry/runs \
    --jobs 2 --threads-per-job 1 --config geometry/configs/geo_dft_random.yaml \
    --splits 'baseline/splits/random_seed*.json'
python geometry/analysis/compare.py
python -m pytest geometry/tests -q
```

A GPU is used when PyTorch finds one; `--jobs` is then the number of runs that share it. Add
`--retry-failed` to continue an interrupted batch. All paths to shared code and data are in
`src/paths.py`.
