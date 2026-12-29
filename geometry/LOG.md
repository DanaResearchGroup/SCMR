# Logbook: coordinate-based models

## 2026-12-29

- Geometry archive (Zenodo 6618262, `wb97xd3.tar.gz`, 1.42 GB) downloaded and pinned in
  `data/checksums.json`: 39,541 logs; every one of the 11,926 reactions has reactant, TS and
  product logs.
- Atom order. Reactant, TS and single-product logs are in map order for all reactions. The logs of
  separate products (3,534 reactions) are numbered per molecule and are matched by bond graph.
- `prepare_geometries.py`: 11,889 reactions kept, 37 dropped (`results/geometry_report.json`).
  - 34: a separately re-optimised product is not the molecule of the SMILES. The cases looked at are
    carbenes that rearranged into an alkene or closed a ring (e.g. rxn004846, rxn005425,
    rxn004257). Whether the published reaction enthalpies of these reactions refer to the
    rearranged product was not checked; if so, their reverse barriers, which all models are trained
    on, are wrong. They are 0.3 % of the data.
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
