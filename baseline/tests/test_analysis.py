"""Tests for the analysis entry point (baseline/analysis/make_figures.py and make_tables.py).

The synthetic run folders come from tests/data/analysis_make_runs.py; its docstring lists the
injected errors from which every expected number below follows.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/analysis"))
sys.path.insert(0, str(ROOT / "baseline/tests/data"))
import analysis_make_runs as amr  # noqa: E402
import make_tables as mt  # noqa: E402

spec = importlib.util.spec_from_file_location("scmr_make_figures_an",
                                              ROOT / "baseline/analysis/make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

R = 1.987204e-3
TABLE_ITEMS = ["summary", "per_fold", "headline", "worst_reactions", "sanity", "results_md"]
TABLE_FILES = ["summary.csv", "summary.md", "lofo_per_family.csv", "loto_per_type.csv",
               "headline.json", "worst_reactions.csv", "sanity.csv", "RESULTS.md"]


def _argv(p, *extra):
    return ["--runs-dir", str(p["runs"]), "--results-dir", str(p["results"]),
            "--data", str(p["data"]), "--split-config", str(p["split_config"]), *extra]


def _run(tmp_path, variant, items=TABLE_ITEMS):
    p = amr.make(tmp_path / variant, variant)
    args = _argv(p) + (["--only", *items] if items else [])
    assert mf.main(args) == 0
    return p


def _summary(p):
    return pd.read_csv(p["results"] / "summary.csv", keep_default_na=False, na_values=[""])


def _row(s, regime, model="cgr", pooling=None, direction="all"):
    sel = (s["regime"] == regime) & (s["model"] == model) & (s["direction"] == direction)
    if pooling:
        sel &= s["pooling"] == pooling
    rows = s[sel]
    assert len(rows) == 1, rows
    return rows.iloc[0]


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """Full synthetic set, every table and every figure."""
    return _run(tmp_path_factory.mktemp("an"), "full", items=None)


# --------------------------------------------------------------------------------------------
# Aggregation arithmetic
# --------------------------------------------------------------------------------------------
def test_split_regimes_mean_and_sample_std(full):
    s = _summary(full)
    r = _row(s, "random", pooling="per split")
    assert r["mae_mean"] == pytest.approx(1.7)
    assert r["mae_std"] == pytest.approx(0.1 * math.sqrt(2.5), abs=1e-6)  # ddof = 1
    assert r["n_runs_found"] == 5 and r["n_runs_expected"] == 5
    assert r["n_test_rows_per_replicate"] == 60
    assert r["std_over"] == "5 splits"
    # forward 1 + 0.1k, reverse 2 + 0.1k
    assert _row(s, "random", direction="forward")["mae_mean"] == pytest.approx(1.2)
    assert _row(s, "random", direction="reverse")["mae_mean"] == pytest.approx(2.2)
    # RMSE per split = sqrt((cf^2 + cr^2) / 2), then averaged over splits
    rmse = sum(math.sqrt(((1 + 0.1 * k) ** 2 + (2 + 0.1 * k) ** 2) / 2) for k in range(5)) / 5
    assert r["rmse_mean"] == pytest.approx(rmse, abs=1e-5)
    assert _row(s, "scaffold")["mae_mean"] == pytest.approx(4.2)
    assert _row(s, "random_ungrouped")["mae_mean"] == pytest.approx(1.4)
    # validation rows (error 100) must not enter any test metric
    assert s["mae_mean"].max() < 20


def test_within_shares(full):
    s = _summary(full)
    r = _row(s, "random")
    # per split k: forward |e| = 1 + 0.1k (<= 1 only for k = 0), reverse 2 + 0.1k (<= 2 only k=0)
    assert r["within_1"] == pytest.approx((0.5 + 0 + 0 + 0 + 0) / 5)
    assert r["within_2"] == pytest.approx((1.0 + 0.5 * 4) / 5)
    assert r["within_5"] == pytest.approx(1.0)


def test_fold_regimes_two_poolings(full):
    s = _summary(full)
    # LOFO: family_A (120 rows) error 3 + s, family_B (80 rows) error 6 + s
    a = _row(s, "lofo", pooling="reactions")
    b = _row(s, "lofo", pooling="folds")
    assert a["mae_mean"] == pytest.approx((120 * 3 + 80 * 6) / 200 + 1)  # 5.2
    assert b["mae_mean"] == pytest.approx((3 + 6) / 2 + 1)  # 5.5
    assert a["mae_std"] == pytest.approx(1.0) and b["mae_std"] == pytest.approx(1.0)
    assert (a["fold_mae_min"], a["fold_mae_max"]) == (pytest.approx(4.0), pytest.approx(7.0))
    assert a["n_runs_found"] == 6 and a["n_runs_expected"] == 6
    assert a["n_test_rows_per_replicate"] == 200
    # LOTO: T0i with 2 * n_i rows, error 2i + s
    n = {1: 80, 2: 70, 3: 60, 4: 50}
    a = _row(s, "loto", pooling="reactions")
    b = _row(s, "loto", pooling="folds")
    assert a["mae_mean"] == pytest.approx(sum(n[i] * 2 * i for i in n) / sum(n.values()) + 1,
                                          abs=1e-6)
    assert b["mae_mean"] == pytest.approx(6.0)
    assert (a["fold_mae_min"], a["fold_mae_max"]) == (pytest.approx(3.0), pytest.approx(9.0))
    assert a["n_runs_found"] == 12 and a["n_runs_expected"] == 12


def test_rate_factors_use_mean_mae(full):
    s = _summary(full)
    r = _row(s, "random")
    assert r["rate_factor_300K"] == pytest.approx(math.exp(1.7 / (R * 300)), rel=1e-5)
    assert r["rate_factor_1000K"] == pytest.approx(math.exp(1.7 / (R * 1000)), rel=1e-5)


def test_mean_baseline_rows(full):
    s = _summary(full)
    assert _row(s, "random", "mean")["mae_mean"] == pytest.approx(10)
    assert _row(s, "scaffold", "mean")["mae_mean"] == pytest.approx(11)
    assert _row(s, "lofo", "mean", "reactions")["mae_mean"] == pytest.approx(12.4)
    assert _row(s, "lofo", "mean", "folds")["mae_mean"] == pytest.approx(12.5)
    assert _row(s, "loto", "mean", "reactions")["mae_mean"] == pytest.approx(14)


def test_headline(full):
    h = json.loads((full["results"] / "headline.json").read_text())
    rep = h["1_reproduction"]
    assert rep["random"]["mae_mean"] == pytest.approx(1.7)
    assert rep["scaffold"]["mae_mean"] == pytest.approx(4.2)
    assert rep["verdict"] == "reproduced"
    assert rep["paper_default_first_fold_mae"] == 5.07 and rep["paper_final_no_transfer_mae"] == 4.07
    ood = h["2_out_of_distribution"]
    assert ood["lofo"]["pooled_by_reactions"]["mae_mean"] == pytest.approx(5.2)
    assert ood["lofo"]["averaged_over_folds"]["mae_mean"] == pytest.approx(5.5)
    g = h["3_gap_ratios"]
    assert g["loto_over_random_folds"] == pytest.approx(6.0 / 1.7, abs=1e-5)
    assert g["lofo_over_random_reactions"] == pytest.approx(5.2 / 1.7, abs=1e-5)
    assert h["4_mean_baseline"]["loto"]["mae_mean"] == pytest.approx(14)
    rf = h["5_rate_factors"]["scaffold"]["cgr"]
    assert rf["rate_factor_300K"] == pytest.approx(math.exp(4.2 / (R * 300)), rel=1e-5)
    assert h["duplicate_leakage"]["difference_ungrouped_minus_grouped"] == pytest.approx(-0.3)
    assert h["git_commits"] == ["0123abc"]


@pytest.mark.parametrize("mae,complete,expected", [
    (5.0, True, "reproduced"), (5.57, True, "reproduced"), (5.6, True, "not reproduced"),
    (3.0, True, "leakage warning"), (None, True, "not available yet"),
    (5.0, False, "reproduced (provisional"),
])
def test_reproduction_verdict(mae, complete, expected):
    assert mt.reproduction_verdict(mae, complete).startswith(expected)


def test_per_fold_tables(full):
    lofo = pd.read_csv(full["results"] / "lofo_per_family.csv", keep_default_na=False,
                       na_values=[""])
    assert lofo["family"].tolist() == ["family_B", "family_A"]  # largest MAE first
    b = lofo.iloc[0]
    assert b["cgr_mae_mean"] == pytest.approx(7.0) and b["cgr_mae_std"] == pytest.approx(1.0)
    assert b["mean_baseline_mae"] == pytest.approx(13)
    assert b["ratio_to_random"] == pytest.approx(7.0 / 1.7, abs=1e-5)
    assert b["n_test_reactions"] == 40 and b["n_test_rows"] == 80 and b["n_seeds"] == 3
    assert lofo["worst_rank"].tolist() == [1, 2]
    loto = pd.read_csv(full["results"] / "loto_per_type.csv", keep_default_na=False,
                       na_values=[""])
    assert loto["rxn_type"].tolist() == ["T04", "T03", "T02", "T01"]  # T05 untested
    assert loto["cgr_mae_mean"].tolist() == pytest.approx([9, 7, 5, 3])
    assert loto.iloc[0]["rxn_type_key"] == "XH:b2f2"


def test_worst_reactions(full):
    w = pd.read_csv(full["results"] / "worst_reactions.csv", keep_default_na=False,
                    na_values=[""])
    rnd = w[w["regime"] == "random"]
    assert len(rnd) == 20
    # reverse rows of reactions 90-109 are tested only by split 4 (error 2.4); rows of
    # reactions 80-89 are tested by splits 3 and 4 and average to 2.35 at most
    assert rnd["abs_error_mean"].tolist() == pytest.approx([2.4] * 20)
    assert set(rnd["row_id"]) == {f"rxn{i:06d}_r" for i in range(90, 110)}
    assert (rnd["n_runs"] == 1).all()
    loto = w[w["regime"] == "loto"]
    assert len(loto) == 20 and loto["abs_error_mean"].tolist() == pytest.approx([9.0] * 20)
    assert (loto["n_runs"] == 3).all()
    assert w["rxn_smiles"].notna().all()


def test_sanity_table(full):
    s = pd.read_csv(full["results"] / "sanity.csv")
    s = s.set_index("config")
    assert s.loc["sanity_overfit50", "train_mae"] == pytest.approx(0.1)
    assert s.loc["sanity_overfit50", "test_mae"] == pytest.approx(6.0)
    assert s.loc["sanity_shuffled", "val_mae"] == pytest.approx(10.5)
    assert s.loc["sanity_shuffled", "mean_baseline_test_mae"] == pytest.approx(10.0)


def test_results_md(full):
    text = (full["results"] / "RESULTS.md").read_text()
    for needle in ("## Headline numbers", "Verdict: **reproduced**", "<!-- INTERPRETATION:",
                   "bimolecular radical reactions are almost absent",
                   "298 K reaction enthalpy", "![per_fold_error_loto](figures/per_fold_error_loto.png)",
                   "None: every expected run is present and completed."):
        assert needle in text, needle


def test_interpretation_included(tmp_path):
    p = amr.make(tmp_path / "x", "random_only")
    note = tmp_path / "interp.md"
    note.write_text("Hand-written text 12345.\n")
    assert mf.main(_argv(p, "--only", "results_md", "--interpretation", str(note))) == 0
    text = (p["results"] / "RESULTS.md").read_text()
    assert "Hand-written text 12345." in text
    assert "<!-- INTERPRETATION: hand-written interpretation" not in text


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def test_all_figures_written(full):
    fig = full["results"] / "figures"
    for name in mf.FIGURES:
        for ext in ("pdf", "png"):
            assert (fig / f"{name}.{ext}").stat().st_size > 1000, name
    assert "| T01 | `XH:b1f1` | 80 |" in (fig / "loto_type_legend.md").read_text()
    from PIL import Image

    import style
    for name in mf.FIGURES:
        width_cm = Image.open(fig / f"{name}.png").size[0] / style.DPI * 2.54
        assert abs(width_cm - style.SINGLE_COLUMN_CM) < 0.1, name


# --------------------------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------------------------
def test_outputs_are_deterministic(tmp_path):
    p = _run(tmp_path, "full")
    first = {f: (p["results"] / f).read_bytes() for f in TABLE_FILES}
    assert mf.main(_argv(p, "--only", *TABLE_ITEMS)) == 0
    for f in TABLE_FILES:
        assert (p["results"] / f).read_bytes() == first[f], f


def test_failed_and_running_runs_are_listed(tmp_path):
    p = _run(tmp_path, "failed")
    s = _summary(p)
    a = _row(s, "loto", pooling="reactions")
    assert a["n_runs_found"] == 11 and a["n_runs_expected"] == 12 and a["status"] == "incomplete"
    # seed 2 pools only T01, T03, T04
    n = {1: 80, 3: 60, 4: 50}
    s2 = sum(n[i] * (2 * i + 2) for i in n) / sum(n.values())
    s01 = [sum(m * (2 * i + k) for i, m in {1: 80, 2: 70, 3: 60, 4: 50}.items()) / 260
           for k in (0, 1)]
    assert a["mae_mean"] == pytest.approx((s01[0] + s01[1] + s2) / 3, abs=1e-5)
    # the running run is not counted as a random run
    assert _row(s, "random")["n_runs_found"] == 5
    loto = pd.read_csv(p["results"] / "loto_per_type.csv")
    assert loto.set_index("rxn_type").loc["T02", "status"] == "incomplete (2 of 3 seeds)"
    text = (p["results"] / "RESULTS.md").read_text()
    assert "loto / cgr: 1 of 12 runs missing (T02: seeds 2)" in text
    assert "`cgr_loto__loto_T02_seed2__seed2` not used: status failed" in text
    assert "`cgr_random__random_seed9__seed9` not used: status running" in text
    assert "__failed_20261220T000000Z" in text and "`batch_logs`" in text


def test_missing_seed(tmp_path):
    p = _run(tmp_path, "missing_seed")
    r = _row(_summary(p), "scaffold")
    assert r["n_runs_found"] == 4 and r["status"] == "incomplete"
    assert r["mae_mean"] == pytest.approx(4.15)
    assert r["mae_std"] == pytest.approx(pd.Series([4.0, 4.1, 4.2, 4.3]).std(), abs=1e-6)
    h = json.loads((p["results"] / "headline.json").read_text())
    assert "provisional" in h["1_reproduction"]["verdict"]
    assert "scaffold / cgr: 1 of 5 runs missing (seeds 4)" in (p["results"] / "RESULTS.md").read_text()


def test_only_random_present(tmp_path):
    p = _run(tmp_path, "random_only", items=None)
    s = _summary(p)
    assert _row(s, "random")["mae_mean"] == pytest.approx(1.7)
    for regime in ("random_ungrouped", "scaffold", "lofo", "loto"):
        assert (s.loc[s["regime"] == regime, "status"] == "not available yet").all()
    h = json.loads((p["results"] / "headline.json").read_text())
    assert h["1_reproduction"]["verdict"] == "not available yet"
    assert h["2_out_of_distribution"]["loto"] is None
    assert h["3_gap_ratios"]["loto_over_random_reactions"] is None
    fig = p["results"] / "figures"
    assert (fig / "parity_random.png").exists() and (fig / "error_histogram.png").exists()
    assert not (fig / "per_fold_error_loto.png").exists()
    assert not (fig / "parity_scaffold.png").exists()
    text = (p["results"] / "RESULTS.md").read_text()
    assert "loto / cgr: not available yet (0 of 12 runs)" in text
    assert "- `per_fold_error_loto`: not available yet." in text
    assert pd.read_csv(p["results"] / "sanity.csv").empty


def test_empty_runs_dir(tmp_path):
    p = amr.make(tmp_path / "e", "full")
    empty = tmp_path / "no_runs"
    empty.mkdir()
    out = tmp_path / "out"
    assert mf.main(_argv(p, "--runs-dir", str(empty), "--out-dir", str(out))) == 0
    assert (out / "RESULTS.md").exists() and (out / "figures" / "family_sizes.png").exists()
    assert (_summary({"results": out})["status"] == "not available yet").all()


def test_metrics_json_mismatch_warns(tmp_path):
    p = _run(tmp_path, "tampered")
    text = (p["results"] / "RESULTS.md").read_text()
    assert "metrics.json test/all/mae = 9.99 but predictions.csv gives 1.5" in text
    assert _row(_summary(p), "random")["mae_mean"] == pytest.approx(1.7)


def test_missing_reactions_file(tmp_path):
    p = _run(tmp_path, "no_reactions")
    w = pd.read_csv(p["results"] / "worst_reactions.csv")
    assert len(w) == 40 and w["rxn_smiles"].isna().all()
    assert "SMILES are missing" in (p["results"] / "RESULTS.md").read_text()
