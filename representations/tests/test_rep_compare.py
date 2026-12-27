"""representations/analysis/compare.py on synthetic runs with known errors, and on the real
CGR runs against the committed baseline tables."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "baseline" / "tests" / "data"))
import analysis_make_runs as synth  # noqa: E402

_spec = importlib.util.spec_from_file_location("rep_compare", REPO / "representations" / "analysis" / "compare.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

# Extra error of the two-graph model on each left-out type; the fingerprint model adds 5 everywhere.
DELTA = {"T01": 1.0, "T02": 1.0, "T03": -0.5, "T04": 2.0}
EXPECTED = {"random": 5, "scaffold": 5, "lofo": 6, "loto": 12}


def _add_model_runs(root: Path, stem: str, extra) -> None:
    """Runs of another model on the synthetic splits: CGR error plus ``extra(regime, fold)``."""
    rx = synth.reactions()
    for regime, name, fold, key, seed, test, c_f, c_r, _ in synth._split_runs(rx):
        if regime == "random_ungrouped":
            continue
        e = extra(regime, fold)
        pred = pd.concat([synth._rows(rx, synth.VAL, "val", 100, 100, seed),
                          synth._rows(rx, test, "test", c_f + e, c_r + e, seed)])
        meta = {"seed": seed, "split_name": name, "split_regime": regime,
                "test_family": fold if regime == "lofo" else None,
                "test_type": fold if regime == "loto" else None, "test_type_key": key}
        synth.write_run(root / "new_runs", f"{stem}_{regime}__{name}__seed{seed}", meta, pred, curve=True)


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    synth.make(root, "full")
    _add_model_runs(root, "two_graph", lambda regime, fold: {"random": 1.5, "scaffold": 1.0,
                                                               "lofo": 0.0}.get(regime, DELTA.get(fold)))
    _add_model_runs(root, "fp", lambda regime, fold: 5.0)
    _add_model_runs(root, "mapped_difference", lambda regime, fold: 0.25)
    mp = pytest.MonkeyPatch()
    mp.setattr(compare, "EXPECTED_RUNS", EXPECTED)
    out = compare.analyse([root / "runs", root / "new_runs"], root / "results")
    yield root, out
    mp.undo()


def test_model_of():
    assert compare.model_of("cgr_loto") == "cgr" and compare.model_of("mean") == "mean"
    assert compare.model_of("two_graph_random") == "two_graph" and compare.model_of("fp_lofo") == "fp"
    assert compare.model_of("mapped_difference_loto") == "mapped_difference"
    assert compare.model_of("sanity_overfit50") is None and compare.model_of("fpx") is None


def test_summary_values(analysis):
    _, (runs, messages, summary, *_rest) = analysis
    assert set(runs["model"]) == {"cgr", "mean", "two_graph", "mapped_difference", "fp"}
    assert "random_ungrouped" not in set(runs["regime"]) and not messages
    val = lambda *a, **k: compare._value(summary, *a, **k)  # noqa: E731
    assert val("random", "cgr") == pytest.approx(1.7)
    assert val("random", "two_graph") == pytest.approx(3.2)
    assert val("random", "fp") == pytest.approx(6.7)
    assert val("scaffold", "two_graph") == pytest.approx(5.2)
    # LOTO pooled over reactions: rows per type 160, 140, 120, 100; CGR error 2i + s.
    cgr = (160 * 2 + 140 * 4 + 120 * 6 + 100 * 8) / 520 + 1.0
    shift = (160 * 1.0 + 140 * 1.0 - 120 * 0.5 + 100 * 2.0) / 520
    assert val("loto", "cgr") == pytest.approx(cgr)
    assert val("loto", "two_graph") == pytest.approx(cgr + shift)
    assert val("loto", "cgr", col="mae_std") == pytest.approx(1.0)
    # averaged over folds: (2 + 4 + 6 + 8) / 4 + 1, shift (1 + 1 - 0.5 + 2) / 4
    assert val("loto", "two_graph", pooling="folds") == pytest.approx(6.0 + 0.875)
    row = compare._row(summary, "loto", "two_graph")
    assert row["ratio_to_random"] == pytest.approx((cgr + shift) / 3.2)
    assert row["n_runs_found"] == 12 and row["n_runs_expected"] == 12


def test_per_type_table(analysis):
    _, (_, _, _, per_type, per_family, *_rest) = analysis
    assert list(per_type["fold"]) == ["T04", "T03", "T02", "T01"]  # sorted by CGR MAE
    t = per_type.set_index("fold")
    for i, name in enumerate(synth.TESTED_TYPES, start=1):
        assert t.loc[name, "cgr_mae"] == pytest.approx(2 * i + 1)
        assert t.loc[name, "two_graph_minus_cgr"] == pytest.approx(DELTA[name])
        assert t.loc[name, "fp_minus_cgr"] == pytest.approx(5.0)
        assert t.loc[name, "mapped_difference_minus_cgr"] == pytest.approx(0.25)
        assert t.loc[name, "mapped_difference_minus_two_graph"] == pytest.approx(0.25 - DELTA[name])
        assert t.loc[name, "mean_mae"] == pytest.approx(14.0)
        assert t.loc[name, "type_key"] == synth.TYPE_KEYS[name]
        assert t.loc[name, "n_reactions"] == len(synth.TYPES[name])
    assert t.loc["T02", "two_graph_ratio_to_random"] == pytest.approx(6.0 / 3.2)
    f = per_family.set_index("fold")
    assert f.loc["family_A", "two_graph_minus_cgr"] == pytest.approx(0.0)
    assert f.loc["family_B", "cgr_mae"] == pytest.approx(7.0)


def test_decision_quantities(analysis):
    _, (*_x, dec_all) = analysis
    by_pair = {(d["model"], d["reference"]): d for d in dec_all}
    assert set(by_pair) == set(compare.PAIRS)
    pair = by_pair[("mapped_difference", "two_graph")]
    assert pair["rule5"]["difference"] == pytest.approx(1.95 - 3.2)
    assert pair["rule1"]["pooled_loto_mae"]["two_graph"] == pytest.approx(2400 / 520 + 1.0 + 440 / 520)
    dec = by_pair[("two_graph", "cgr")]
    assert dec["complete"] is True
    assert dec["rule5"]["difference"] == pytest.approx(1.5) and dec["rule5"]["differ"] is True
    assert "worse" in dec["verdicts"]["rule5"]
    r1, r2 = dec["rule1"], dec["rule2"]
    shift = (160 * 1.0 + 140 * 1.0 - 120 * 0.5 + 100 * 2.0) / 520
    cgr = 2400 / 520 + 1.0
    assert r1["difference"] == pytest.approx(shift)
    assert (r1["n_types"], r1["n_types_model_lower"], r1["n_types_model_higher"]) == (4, 1, 3)
    assert math.isnan(r1["wilcoxon_p"]) and r1["differ"] is False  # too few types for a test
    g_c, g_t = cgr / 1.7, (cgr + shift) / 3.2
    assert r2["gap"]["cgr"] == pytest.approx(g_c) and r2["gap"]["two_graph"] == pytest.approx(g_t)
    sd_random = np.std([1.5 + 0.1 * k for k in range(5)], ddof=1)
    se_c = g_c * math.hypot((1 / math.sqrt(3)) / cgr, (sd_random / math.sqrt(5)) / 1.7)
    assert r2["gap_se"]["cgr"] == pytest.approx(se_c)
    assert r2["difference"] == pytest.approx(g_t - g_c)
    assert "No detectable difference" in dec["verdicts"]["rule1"]


def _frames(random, loto, diffs):
    """Minimal summary and per-type frames for decision(): {model: (mean, std)}."""
    rows = []
    for regime, vals, pooling, n in (("random", random, "per split", 5), ("loto", loto, "reactions", 3)):
        for model, (mean, std) in vals.items():
            rows.append({"regime": regime, "model": model, "pooling": pooling, "direction": "all",
                         "mae_mean": mean, "mae_std": std, "n_replicates": n})
    runs = pd.DataFrame([{"model": m, "regime": r} for m in ("cgr", "two_graph")
                         for r in ("random", "loto") for _ in range(compare.EXPECTED_RUNS[r])])
    return pd.DataFrame(rows), pd.DataFrame({"two_graph_minus_cgr": diffs}), runs


def test_decision_verdicts():
    rng = np.random.default_rng(0)
    # Clearly worse on unseen types, smaller gap: rule 3 explains the gap by the random-split error.
    s, t, runs = _frames({"cgr": (5.4, 0.1), "two_graph": (8.0, 0.1)},
                         {"cgr": (11.1, 0.1), "two_graph": (12.6, 0.1)}, 1.5 + rng.normal(0, 0.3, 23))
    v = compare.decision(s, t, runs)
    assert v["rule1"]["differ"] and "worse" in v["verdicts"]["rule1"]
    assert v["rule2"]["differ"] and "smaller" in v["verdicts"]["rule2"]
    assert "consequence" in v["verdicts"]["rule3"]
    # Difference below the threshold: no verdict of a difference even with a tiny p-value.
    s, t, runs = _frames({"cgr": (5.4, 0.1), "two_graph": (5.5, 0.1)},
                         {"cgr": (11.1, 0.1), "two_graph": (11.4, 0.1)}, np.full(23, 0.3) + rng.normal(0, 0.01, 23))
    v = compare.decision(s, t, runs)
    assert v["rule1"]["wilcoxon_p"] < 0.05 and not v["rule1"]["differ"]
    assert "No detectable difference" in v["verdicts"]["rule1"]
    assert not v["rule2"]["differ"] and "does not apply" in v["verdicts"]["rule3"]
    # Large mean difference without consistency over types: no verdict of a difference.
    s, t, runs = _frames({"cgr": (5.4, 0.1), "two_graph": (5.4, 0.1)},
                         {"cgr": (11.1, 0.1), "two_graph": (9.9, 0.1)},
                         np.array([-12.0, -9.0] + [0.4, -0.3] * 10 + [0.2]))
    v = compare.decision(s, t, runs)
    assert abs(v["rule1"]["difference"]) >= 0.5 and not v["rule1"]["differ"]
    # Better on unseen types with a smaller gap.
    s, t, runs = _frames({"cgr": (5.4, 0.1), "two_graph": (5.4, 0.1)},
                         {"cgr": (11.1, 0.1), "two_graph": (9.0, 0.1)}, -2.1 + rng.normal(0, 0.3, 23))
    v = compare.decision(s, t, runs)
    assert "better" in v["verdicts"]["rule1"] and "lower error" in v["verdicts"]["rule3"]
    # Incomplete runs: numbers but no verdict.
    v = compare.decision(s, t, runs.iloc[:-1])
    assert v["complete"] is False and v["verdicts"] is None and "rule1" in v


def test_agreement_and_training_tables(analysis):
    _, (_, _, _, _, _, training, agreement, _) = analysis
    a = agreement.set_index(["model", "reference", "regime"])
    # Same sign pattern and a larger error: perfectly correlated, average of both in between.
    r = a.loc[("fp", "cgr", "scaffold")]  # same error size in both directions
    assert r["corr_signed_error"] == pytest.approx(1.0)
    assert r["mae_average_of_both"] == pytest.approx((r["mae_reference"] + r["mae_model"]) / 2)
    assert r["share_rows_model_better"] == 0.0 and r["n_rows"] == 60
    assert a.loc[("two_graph", "cgr", "loto"), "n_rows"] == 520
    assert a.loc[("mapped_difference", "two_graph", "random"), "share_rows_model_better"] == 1.0
    assert training.empty  # the synthetic learning curves have 5 epochs only


def test_report_and_figures(analysis, tmp_path):
    root, _ = analysis
    code = compare.main(["--run-dirs", str(root / "runs"), str(root / "new_runs"),
                         "--baseline-results", str(root / "results"), "--out", str(tmp_path)])
    assert code == 0
    text = (tmp_path / "COMPARISON.md").read_text()
    for needle in ("two graphs against CGR", "mapped difference against two graphs",
                   "## All regimes", "Left-out reaction type",
                   "Left-out family", "regime_summary.png"):
        assert needle in text, needle
    for name in ("summary.csv", "loto_per_type.csv", "lofo_per_family.csv", "decision.json",
                 "agreement.csv", "figures/regime_summary.png", "figures/loto_per_type_models.pdf"):
        assert (tmp_path / name).is_file(), name


def test_cgr_numbers_equal_the_committed_baseline_tables():
    """The CGR rows recomputed here must equal baseline/results/summary.csv."""
    runs_dir, ref_path = REPO / "baseline" / "runs", REPO / "baseline" / "results" / "summary.csv"
    if not ref_path.is_file() or not any(runs_dir.glob("cgr_loto__*")):
        pytest.skip("baseline runs or tables not present")
    runs, _ = compare.load_runs([runs_dir])
    runs = runs[runs["model"] == "cgr"]
    test = compare.load_test_rows(runs, [])
    summary = compare.summary_table(test, compare.mt.run_metrics(test), runs)
    ref = pd.read_csv(ref_path)
    ref = ref[ref["model"] == "cgr"]
    checked = 0
    for r in summary.itertuples():
        m = ref[(ref["regime"] == r.regime) & (ref["pooling"] == r.pooling) & (ref["direction"] == r.direction)]
        assert len(m) == 1
        for col in ("mae_mean", "mae_std", "rmse_mean"):
            assert getattr(r, col) == pytest.approx(float(m.iloc[0][col]), abs=1e-5), (r.regime, col)
        checked += 1
    assert checked == 18  # (2 split regimes x 1 pooling + 2 fold regimes x 2 poolings) x 3 directions
