"""Tests of baseline/pretrain/collect_results.py on made-up runs."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE / "pretrain"))
import collect_results as cr  # noqa: E402

TYPES = {"T01": 10, "T02": 30}  # reactions per held-out type


def make_run(runs, name, target, error, n=10, status="completed"):
    """A run whose test errors are +error on forward and -error on reverse rows."""
    d = runs / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"status": status, "run_time_s": 12.0, "test_type_key": "K"}))
    if status != "completed":
        return
    rows = []
    for i in range(n):
        for sign, direction in ((1, "forward"), (-1, "reverse")):
            rid = f"{target}_{i}"
            rows.append((f"{rid}_{direction[0]}", rid, "unlabelled", "T01", direction, 50.0 + i,
                         50.0 + i + sign * error, "test", 0))
    pd.DataFrame(rows, columns=["row_id", "reaction_id", "family", "rxn_type", "direction", "true", "predicted",
                                "split", "seed"]).to_csv(d / "predictions.csv", index=False)
    pd.DataFrame({"epoch": range(50), "val_loss": np.abs(np.arange(50) - 31.0)}).to_csv(
        d / "learning_curve.csv", index=False)


@pytest.fixture
def dirs(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    ids = [f"r{i}" for i in range(20)]
    for name in [*(f"loto_{t}_seed{k}" for t in TYPES for k in range(3)), *(f"scaffold_seed{k}" for k in range(5))]:
        regime = name.split("_")[0]
        (splits / f"{name}.json").write_text(json.dumps(
            {"name": name, "regime": regime, "seed": 0, "train": ids[:15], "val": [], "test": ids[15:]}))
    d = {k: tmp_path / k for k in ("pt", "ref", "processed", "out")}
    d["splits"] = splits
    return d


def collect(d):
    return cr.collect(d["pt"], d["ref"], d["splits"], d["processed"], d["out"])


def scaffold_runs(d, variant, errors):
    prefix, where = {"none": ("cgr_scaffold", "ref"), "strict": ("pt_strict_cc", "pt"),
                     "alldft": ("pt_alldft_cc", "pt")}[variant]
    for k, e in enumerate(errors):
        make_run(d[where], f"{prefix}__scaffold_seed{k}__seed{k}", f"s{k}", e)


def test_nothing_present_is_not_an_error(dirs):
    t = collect(dirs)
    assert t["n_usable"] == 0 and len(t["missing"]) == t["n_expected"] == 5 * 4 + 2 * 3 * 4 + 2 + 5 + 2
    text = (dirs["out"] / "TABLES.md").read_text()
    assert "not available yet" in text and "processed tables not found" in text


def test_scaffold_verdicts(dirs):
    scaffold_runs(dirs, "none", [8, 8, 8, 8, 8])
    scaffold_runs(dirs, "strict", [6, 6, 6, 6, 8.5])  # much lower on average, but not on all splits
    scaffold_runs(dirs, "alldft", [5, 5, 5, 5, 6])
    t = collect(dirs)
    s = t["scaffold_summary"].set_index("variant")
    assert s.loc["strict", "mae_mean"] == pytest.approx(6.5)
    assert s.loc["strict", "mae_sd"] == pytest.approx(np.std([6, 6, 6, 6, 8.5], ddof=1))
    assert s.loc["strict", "at_most_criterion"] == "no" and s.loc["strict", "helps_materially"] == "no"
    assert s.loc["alldft", "at_most_criterion"] == "yes" and s.loc["alldft", "helps_materially"] == "yes"
    assert s.loc["alldft", "difference_mean"] == pytest.approx(-2.8)
    assert s.loc["strict", "mae_forward_mean"] == s.loc["strict", "mae_reverse_mean"] == pytest.approx(6.5)
    assert t["scaffold_reading"].startswith("strict above 5.57 and alldft at most 5.57")
    st = t["stages"].set_index("run")
    assert st.loc["pt_strict_cc__scaffold_seed0__seed0", "best_epoch"] == 31
    assert st.loc["pt_strict_cc__scaffold_seed0__seed0", "test_mae"] == pytest.approx(6)


def test_no_verdict_from_an_incomplete_set(dirs):
    scaffold_runs(dirs, "none", [8] * 5)
    scaffold_runs(dirs, "strict", [2] * 4)
    make_run(dirs["pt"], "pt_strict_cc__scaffold_seed4__seed4", "s4", 2, status="failed")
    make_run(dirs["pt"], "pt_strict_cc__scaffold_seed4__seed4__failed_20270101T000000Z", "s4", 2, status="failed")
    t = collect(dirs)
    s = t["scaffold_summary"].set_index("variant")
    assert s.loc["strict", "helps_materially"] == "not available (4 of 5 pairs)"
    assert t["scaffold_reading"].startswith("not available yet")
    miss = dict(zip(t["missing"]["run"], t["missing"]["problem"]))
    assert miss["pt_strict_cc__scaffold_seed4__seed4"] == "status failed"
    assert any("ignored" in n for n in t["notes"])


def loto_run(d, variant, rxn_type, seed, error):
    prefix, where = {"none": ("cgr_loto", "ref"), "strict": ("pt_strict_cc", "pt")}[variant]
    make_run(d[where], f"{prefix}__loto_{rxn_type}_seed{seed}__seed{seed}", rxn_type, error, TYPES[rxn_type])


def test_loto_over_seeds(dirs):
    # (T01, T02) errors per seed; the T02 strict run of seed 2 is missing
    none = [(10, 12), (11, 12), (12, 13)]
    strict = [(8, 11.8), (10, 11), (11, None)]
    for k in range(3):
        for i, t in enumerate(TYPES):
            loto_run(dirs, "none", t, k, none[k][i])
            if strict[k][i] is not None:
                loto_run(dirs, "strict", t, k, strict[k][i])
    t = collect(dirs)
    s = t["loto_summary"]
    s = s[s["direction"] == "all"].set_index("seed")
    assert s.loc["0", "pooled_none"] == pytest.approx((10 * 10 + 30 * 12) / 40)
    assert s.loc["0", "pooled_strict"] == pytest.approx((10 * 8 + 30 * 11.8) / 40)
    assert s.loc["0", "averaged_none"] == pytest.approx(11) and s.loc["0", "averaged_strict"] == pytest.approx(9.9)
    assert s.loc["2", "n_types"] == 1 and s.loc["2", "pooled_none"] == pytest.approx(12)  # T01 only: paired
    diffs = [-0.65, -1.0, -1.0]
    assert s.loc[["0", "1", "2"], "pooled_difference"].tolist() == pytest.approx(diffs)
    assert s.loc["mean", "pooled_difference"] == pytest.approx(np.mean(diffs))
    assert s.loc["sd", "pooled_difference"] == pytest.approx(np.std(diffs, ddof=1))
    assert t["loto_verdict"].startswith("yes, provisional (mean difference -0.88 over 3 of 3 seeds, 2 of them")
    assert "5 of 6 chains" in t["loto_verdict"]

    p = t["loto_per_type"].set_index("rxn_type")
    assert p.loc["T01", "mae_none_mean"] == pytest.approx(11) and p.loc["T01", "mae_none_sd"] == pytest.approx(1)
    assert p.loc["T01", "difference_mean"] == pytest.approx(-4 / 3)
    assert (p.loc["T02", "n_seeds_none"], p.loc["T02", "n_seeds_difference"]) == (3, 2)
    assert p.loc["T02", "difference_mean"] == pytest.approx(-0.6)
    assert "both runs (without pretraining and strict stage 3): 5 of 6" in (dirs["out"] / "TABLES.md").read_text()

    loto_run(dirs, "strict", "T02", 2, 13)
    assert collect(dirs)["loto_verdict"].startswith("yes (mean")


def test_loto_single_seed_has_no_sd(dirs):
    loto_run(dirs, "none", "T01", 0, 10)
    loto_run(dirs, "strict", "T01", 0, 9.8)
    t = collect(dirs)
    assert np.isnan(t["loto_per_type"].set_index("rxn_type").loc["T01", "difference_sd"])
    assert t["loto_verdict"].startswith("no, provisional") and "over 1 of 3 seeds" in t["loto_verdict"]
    assert "-0.20 ± n/a" in (dirs["out"] / "TABLES.md").read_text()


def test_match_groups(dirs):
    scaffold_runs(dirs, "none", [8, 9])
    scaffold_runs(dirs, "strict", [6])
    scaffold_runs(dirs, "alldft", [5, 5])
    for t, error in (("T01", 10), ("T02", 12)):
        loto_run(dirs, "none", t, 0, error)
    loto_run(dirs, "strict", "T01", 0, 9)
    assert "reactions_b97d3.csv not found" in collect(dirs)["match_note"]  # skipped, not an error

    # lower the error of the matched T01 reactions 0 to 3 in the strict run
    path = dirs["pt"] / "pt_strict_cc__loto_T01_seed0__seed0" / "predictions.csv"
    pred = pd.read_csv(path)
    hit = pred["reaction_id"].isin([f"T01_{i}" for i in range(4)])
    pred.loc[hit, "predicted"] = pred.loc[hit, "true"] + 2
    pred.to_csv(path, index=False)
    dirs["processed"].mkdir()
    pd.DataFrame({"row_id": ["a", "b", "c"], "cc_match": ["T01_0;T01_1;T01_2", "", "T01_3;s0_0;s1_0;s1_1"]}).to_csv(
        dirs["processed"] / "reactions_b97d3.csv", index=False)
    g = collect(dirs)["match_groups"].set_index(["set", "replicate", "group"])
    a, b = (g.loc[("loto", "seed 0", x)] for x in ("with match", "without match"))
    assert (a["n_rows"], b["n_rows"]) == (8, 12)  # T02 has no strict run and is left out
    assert (a["none"], a["strict"], a["strict_difference"]) == pytest.approx((10, 2, -8))
    assert (b["none"], b["strict"], b["strict_difference"]) == pytest.approx((10, 9, -1))
    assert g.loc[("scaffold", "seed 1", "with match"), "n_rows"] == 4
    m = g.loc[("scaffold", "mean", "with match")]
    assert m["none"] == pytest.approx(8.5) and m["strict_difference"] == pytest.approx(-2)
    assert m["alldft_difference"] == pytest.approx(-3.5)


def test_run_on_other_test_rows_is_not_compared(dirs):
    scaffold_runs(dirs, "none", [8])
    make_run(dirs["pt"], "pt_strict_cc__scaffold_seed0__seed0", "other", 6)
    t = collect(dirs)
    assert any("differ from cgr_scaffold__scaffold_seed0__seed0" in n for n in t["notes"])
    assert "pt_strict_cc__scaffold_seed0__seed0" in set(t["missing"]["run"])


def test_no_training_references(dirs):
    dirs["processed"].mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        for s in "fr":
            rows.append({"row_id": f"r{i}_{s}", "reaction_id": f"r{i}", "group_id": i,
                         "direction": {"f": "forward", "r": "reverse"}[s], "family": "unlabelled", "rxn_type": "T01",
                         "rxn_type_key": "K", "rxn_change_key": "k", "rxn_smiles": "x>>y",
                         "barrier": rng.uniform(10, 90), "dh": 0.0})
    dft = pd.DataFrame(rows)
    dft.to_csv(dirs["processed"] / "reactions_wb97xd3.csv", index=False)
    dft.assign(barrier=0.5 * dft["barrier"] + 4).to_csv(dirs["processed"] / "reactions.csv", index=False)
    t = collect(dirs)["references"].set_index("target")
    r = t.loc["scaffold_seed0"]
    x = dft["barrier"].iloc[30:]
    assert (r["n_train_rows"], r["n_test_rows"]) == (30, 10)
    assert r["mae_raw"] == pytest.approx(np.abs(0.5 * x - 4).mean())
    assert r["mae_linear_fit"] == pytest.approx(0, abs=1e-9)
    assert (r["slope"], r["intercept"]) == (pytest.approx(0.5), pytest.approx(4))
