"""End-to-end smoke tests on the 100-reaction fixture (2 epochs each)."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from common import METRIC_KEYS, PREDICTION_COLUMNS

REPO = Path(__file__).resolve().parents[2]
REP = REPO / "representations"
FIXTURE_DATA = REPO / "baseline" / "tests" / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = REPO / "baseline" / "tests" / "data" / "tiny_split.json"
TRAINERS = {
    "two_graph_random": REPO / "baseline" / "src" / "train.py",
    "mapped_difference_random": REPO / "baseline" / "src" / "train.py",
    "fp_random": REP / "src" / "train_fp.py",
}


@pytest.fixture(scope="module", params=sorted(TRAINERS))
def smoke_run(request, tmp_path_factory):
    stem = request.param
    runs = tmp_path_factory.mktemp(f"runs_{stem}")
    cmd = [sys.executable, str(TRAINERS[stem]), "--config", str(REP / "configs" / f"{stem}.yaml"),
           "--split", str(FIXTURE_SPLIT), "--data", str(FIXTURE_DATA), "--seed", "0",
           "--runs-dir", str(runs), "--epochs", "2", "--torch-threads", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    return stem, runs / f"{stem}__tiny_random_seed0__seed0"


def test_outputs(smoke_run):
    stem, run_dir = smoke_run
    for f in ("config.yaml", "meta.json", "predictions.csv", "metrics.json",
              "learning_curve.csv", "train.log"):
        assert (run_dir / f).is_file(), f
    assert len(list((run_dir / "checkpoints").iterdir())) == 1
    pred = pd.read_csv(run_dir / "predictions.csv")
    assert list(pred.columns) == PREDICTION_COLUMNS
    assert (pred.groupby("split").size() == 20).all() and set(pred["split"]) == {"val", "test"}
    assert pred["predicted"].notna().all()
    assert 2.0 < pred["predicted"].mean() < 20.0  # kcal/mol, not standard-scaled values
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert set(metrics["test"]["all"]) == set(METRIC_KEYS)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "completed" and meta["split_regime"] == "random"
    assert meta["n_rows"] == {"train": 160, "val": 20, "test": 20}
    lc = pd.read_csv(run_dir / "learning_curve.csv")
    assert list(lc.columns) == ["epoch", "train_loss", "val_loss", "val_rmse_kcal_mol", "epoch_time_s"]
    assert list(lc["epoch"]) == [0, 1] and lc[["train_loss", "val_loss"]].notna().all().all()


def test_two_graph_model_shares_one_encoder(smoke_run):
    stem, run_dir = smoke_run
    if stem != "two_graph_random":
        pytest.skip("two-graph model only")
    meta = json.loads((run_dir / "meta.json").read_text())
    # One bond-message-passing block (86->300, 300->300, 372->300 + bias) counted once, and a
    # feed-forward network on the two concatenated 300-vectors (600->300->1).
    encoder = 86 * 300 + 300 * 300 + 372 * 300 + 300
    head = 600 * 300 + 300 + 300 + 1
    assert meta["n_parameters"] == encoder + head


def test_mapped_difference_model_size(smoke_run):
    stem, run_dir = smoke_run
    if stem != "mapped_difference_random":
        pytest.skip("mapped-difference model only")
    meta = json.loads((run_dir / "meta.json").read_text())
    encoder = 86 * 300 + 300 * 300 + 372 * 300 + 300
    difference_layer = 300 * 300 + 300
    head = 300 * 300 + 300 + 300 + 1
    assert meta["n_parameters"] == encoder + difference_layer + head


def test_run_batch_with_other_trainer(tmp_path):
    cmd = [sys.executable, str(REPO / "baseline" / "src" / "run_batch.py"),
           "--trainer", str(REP / "src" / "train_fp.py"),
           "--config", str(REP / "configs" / "fp_random.yaml"), "--splits", str(FIXTURE_SPLIT),
           "--data", str(FIXTURE_DATA), "--runs-dir", str(tmp_path), "--epochs", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    meta = json.loads((tmp_path / "fp_random__tiny_random_seed0__seed0" / "meta.json").read_text())
    assert meta["status"] == "completed"
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0 and "skip (completed)" in res.stdout
