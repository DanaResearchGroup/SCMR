# Test data of the baseline tests

The fixtures of the shared code (`tiny_reactions.csv`, `tiny_split.json`, `prep_*`) are in
`common/tests/data/`; the baseline tests read them from there.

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
