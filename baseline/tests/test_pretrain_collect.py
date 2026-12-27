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

TYPES = {"loto_T01_seed0": 10, "loto_T02_seed0": 30}  # reactions per held-out type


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
    for name in [*TYPES, *(f"scaffold_seed{k}" for k in range(5))]:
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
    assert t["n_usable"] == 0 and len(t["missing"]) == t["n_expected"] == 5 * 4 + 2 * 4 + 2 + 5 + 2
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


def test_loto_pooled_and_averaged(dirs):
    for (target, n), ref, strict in zip(TYPES.items(), (10, 12), (8, 11.8)):
        make_run(dirs["ref"], f"cgr_loto__{target}__seed0", target, ref, n)
        make_run(dirs["pt"], f"pt_strict_cc__{target}__seed0", target, strict, n)
    s = collect(dirs)["loto_summary"].set_index("direction").loc["all"]
    assert s["pooled_none"] == pytest.approx((10 * 10 + 30 * 12) / 40)
    assert s["pooled_strict"] == pytest.approx((10 * 8 + 30 * 11.8) / 40)
    assert s["averaged_none"] == pytest.approx(11) and s["averaged_strict"] == pytest.approx(9.9)
    assert s["pooled_difference"] == pytest.approx(-0.65) and s["narrows_error"] == "yes"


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
