# Logbook: coordinate-based models

## 2026-12-29

- Geometry archive (Zenodo 6618262, `wb97xd3.tar.gz`, 1.42 GB) downloaded and pinned in
  `data/checksums.json`: 39,541 logs; every one of the 11,926 reactions has reactant, TS and
  product logs.
- Atom order. Reactant, TS and single-product logs are in map order for all reactions. The logs of
  separate products (3,534 reactions) are numbered per molecule and are matched by bond graph.
- `prepare_geometries.py`: 11,889 reactions kept, 37 dropped (`results/geometry_report.json`).
  - 34: the bonds of a separately re-optimised product differ from the SMILES. Nearly all are
    carbenes that rearranged (e.g. into an alkene) when they were optimised alone; see "Products
    that are not the molecule of the SMILES" below.
  - 3: RDKit cannot embed a molecule.
- A first version also dropped 61 reactions whose single product has one short contact more than the
  SMILES draws (e.g. 1.72 Angstrom across a carbene ring). The atom order is not in doubt there,
  so the check now asks only that no bond of the SMILES is missing.
- RDKit control: MMFF94 for all reactants and 89 % of products, UFF for the rest (no MMFF
  parameters); 2 % of structures needed an embedding without enforced stereochemistry.
- `analysis/compare.py` checked on the existing 2D runs: it gives the committed values of the
  representation comparison (CGR 5.37 / 11.08, mapped difference 7.04 / 13.27, 5 of 23 types lower,
  p = 4.0e-5).
- Overfitting check (50 reactions, 300 epochs): training MAE 0.0000 (`geo_rdkit`), 0.0000 (`geo_dft`), 0.0000 (`geo_dft_ts`)
  kcal/mol. All three versions memorise the set.
- Speed with four one-thread processes on 4 cores: 0.5 s per batch of 32 reactions for reactant and
  product, 0.8 s with the TS (about 160 s and 270 s per epoch). The full run set needs a GPU.
- No run on a full training split has been made.

### Products that are not the molecule of the SMILES

- Question: do these 34 reactions explain the worst predictions on left-out types? In the baseline,
  15 of the 20 worst rows are reverse rows of T09 with a carbene, and a mismatch between the drawn
  and the computed product was suspected.
- All 15 are among the 34.
- The published enthalpies belong to the rearranged product. Recomputed from the logs (CCSD(T)-F12a
  energies and the thermal corrections of the re-optimised structures), the reaction enthalpies of the
  34 reactions agree with the table within 0.5 kcal/mol, as for all other reactions (within 2.9).
- Size of the error (`analysis/product_mismatch.py`, `results/PRODUCT_MISMATCH.md`): in 16 of the 34
  reactions all products occur with an intact structure elsewhere in RDB7. In 15 of these the drawn
  products lie 74 to 89 kcal/mol above the published value (e.g. the table gives 5.1 for
  propylidene, which is the value of propene; intact propylidene has 82.9). The exception,
  rxn003408 (+3.2), has at most a different contact, so a few of the 34 may be harmless.
- Consequence: the reverse barriers of these reactions, forward barrier minus reaction enthalpy, are
  about 80 kcal/mol too high in the data used by all models. Forward barriers do not depend on the
  product and are not affected.
- Effect on the 2D results without retraining, reverse rows of the 34 removed from the test rows:
  CGR on left-out types 11.08 to 11.00, T09 13.48 to 12.17; no other pooled value changes by more
  than 0.08, and the per-type comparison of the graph models is unchanged.

### New directory layout

- Shared code, data and splits moved from `baseline/` to `common/`; merged here. `geometry/runs`,
  `geometry/results` and `geometry/LOG.md` added to the paths the dirty check ignores.
