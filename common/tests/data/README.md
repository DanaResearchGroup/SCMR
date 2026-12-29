# Test data

## `tiny_reactions.csv`, `tiny_split.json` (training-code fixture)

A 100-reaction (200-row) table in the same schema as `baseline/data/processed/reactions.csv`, and
a matching split file. Used by `test_train_smoke.py`, `test_baseline_mean.py`,
`test_common_split_loading.py` and for quick mechanics checks of the training code.

Built by `make_tiny_fixture.py` (deterministic; run `python baseline/tests/data/make_tiny_fixture.py`
from the repository root).

**What is real:** the 100 atom-mapped reaction SMILES with explicit hydrogens and the forward
target values. They are copied unchanged from Chemprop's own test data,
`tests/data/regression/rxn/rxn.csv` at tag `v2.3.1`
(`https://raw.githubusercontent.com/chemprop/chemprop/v2.3.1/tests/data/regression/rxn/rxn.csv`,
sha256 `c52e987debb2e54c2ad07bafd5b96aa070dcac1d60c7a803dd6eaa5cb041ede4`), stored here as
`source/chemprop_v2.3.1_rxn.csv`. Chemprop is released under the MIT licence; the licence text is
in `source/CHEMPROP_LICENSE.txt`. The source column `ea` is used as the forward `barrier` and
treated as kcal/mol; the fixture does not rely on its physical meaning.

**What is invented (not real data):**
- `family`: four fake labels, `fake_family_A` to `fake_family_D`, assigned round-robin.
- `group_id`: unique per reaction, except five invented duplicate groups of two reactions each
  (`rxn000000`/`rxn000001`, `rxn000010`/`rxn000011`, `rxn000020`/`rxn000021`,
  `rxn000030`/`rxn000031`, `rxn000040`/`rxn000041`), so that group-leak checks can be tested.
- `dh` (forward reaction enthalpy): uniform random in [-20, 20] kcal/mol (seed 12345), capped so
  that the reverse barrier is at least 0.5 kcal/mol.
- Reverse rows: SMILES with reactants and products swapped, `barrier_reverse = barrier_forward - dh`
  and `dh_reverse = -dh`.
- `tiny_split.json`: a grouped random 80/10/10 split over the group IDs.

`rxn_type`, `rxn_type_key` and `rxn_change_key` are computed from the real SMILES with the code of
`baseline/data/prepare.py` (bond changes from the atom maps); the invented duplicate groups can
therefore join reactions of different types.

## `analysis_make_runs.py` (analysis fixture)

Writes, into a temporary directory, a complete set of synthetic run folders (`meta.json`,
`predictions.csv`, `metrics.json`, `learning_curve.csv`) for every regime, the mean baseline and
the two sanity checks, together with the fold and count tables, a small reactions file and a split
config that `baseline/analysis/make_figures.py` reads. Used by `test_analysis.py`. Nothing in it
is real data: 300 invented reactions with invented families (`family_A` to `family_C`) and
reaction types (`T01` to `T05`), and predictions whose test error per run has a fixed size, so
that every expected aggregate is known exactly. The design and the expected values are listed in
the module docstring. Variants (`full`, `failed`, `missing_seed`, `random_only`, `tampered`,
`no_reactions`) cover failed, renamed, running and missing runs, a wrong `metrics.json` and a
missing reactions file. Nothing is stored on disk; the folders are generated in each test run
(`python baseline/tests/data/analysis_make_runs.py <root> [--variant NAME]` writes them by hand).

## `prep_*` files

Fixtures for the data-preparation tests (`test_prepare.py`); see the notes in those files.
