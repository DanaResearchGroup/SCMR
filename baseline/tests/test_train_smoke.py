"""End-to-end smoke test of train.py on the 100-reaction fixture (2 epochs)."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from common import METRIC_KEYS, PREDICTION_COLUMNS

SRC = Path(__file__).resolve().parents[1] / "src"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _train(tmp_path, data, split, config="cgr_random.yaml", extra=()):
    cmd = [sys.executable, str(SRC / "train.py"), "--config", str(CONFIGS / config),
           "--split", str(split), "--data", str(data), "--seed", "0",
           "--runs-dir", str(tmp_path), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    from conftest import FIXTURE_DATA, FIXTURE_SPLIT

    runs = tmp_path_factory.mktemp("runs")
    res = _train(runs, FIXTURE_DATA, FIXTURE_SPLIT, extra=("--epochs", "2"))
    assert res.returncode == 0, res.stderr[-3000:]
    return runs, runs / "cgr_random__tiny_random_seed0__seed0"


def test_outputs_exist(smoke_run):
    _, run_dir = smoke_run
    for f in ("config.yaml", "meta.json", "predictions.csv", "metrics.json",
              "learning_curve.csv", "train.log"):
        assert (run_dir / f).is_file(), f
    ckpts = list((run_dir / "checkpoints").glob("*.ckpt"))
    assert len(ckpts) == 1


def test_predictions(smoke_run):
    _, run_dir = smoke_run
    pred = pd.read_csv(run_dir / "predictions.csv")
    assert list(pred.columns) == PREDICTION_COLUMNS
    assert set(pred["split"]) == {"val", "test"}
    assert (pred.groupby("split").size() == 20).all()
    assert set(pred["direction"]) == {"forward", "reverse"}
    assert pred["predicted"].notna().all()
    assert (pred["seed"] == 0).all()
    # Unscaled (kcal/mol): predictions lie in the range of the training targets, not around 0.
    assert 2.0 < pred["predicted"].mean() < 20.0


def test_metrics_config_meta_curve(smoke_run):
    _, run_dir = smoke_run
    m = json.loads((run_dir / "metrics.json").read_text())
    for split in ("test", "val"):
        for part in ("all", "forward", "reverse"):
            assert set(m[split][part]) == set(METRIC_KEYS)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["chemprop"]["epochs"] == 2  # CLI override is recorded
    assert cfg["run"]["seed"] == 0
    assert cfg["chemprop_namespace"]["keep_h"] is True
    meta = json.loads((run_dir / "meta.json").read_text())
    for key in ("git_commit", "git_dirty", "seed", "split_name", "split_sha256", "data_sha256",
                "cpu_model", "cpu_count", "torch_threads", "device", "versions", "start_utc",
                "end_utc", "run_time_s", "hardware", "timing"):
        assert key in meta, key
    assert meta["versions"]["chemprop"] == "2.3.1"
    lc = pd.read_csv(run_dir / "learning_curve.csv")
    assert list(lc.columns[:3]) == ["epoch", "train_loss", "val_loss"]
    assert list(lc["epoch"]) == [0, 1]
    assert lc[["train_loss", "val_loss"]].notna().all().all()


def test_rerun_into_same_dir_fails(smoke_run):
    from conftest import FIXTURE_DATA, FIXTURE_SPLIT

    runs, run_dir = smoke_run
    before = (run_dir / "predictions.csv").read_bytes()
    res = _train(runs, FIXTURE_DATA, FIXTURE_SPLIT, extra=("--epochs", "2"))
    assert res.returncode != 0
    assert "refusing to overwrite" in res.stderr
    assert (run_dir / "predictions.csv").read_bytes() == before


def test_sanity_switches(tmp_path, tiny_data, tiny_split):
    res = _train(tmp_path, tiny_data, tiny_split, config="sanity_overfit50.yaml",
                 extra=("--epochs", "2", "--run-name", "overfit"))
    assert res.returncode == 0, res.stderr[-3000:]
    pred = pd.read_csv(tmp_path / "overfit" / "predictions.csv")
    assert (pred["split"] == "train").sum() == 100  # 50 reactions x 2 directions
    meta = json.loads((tmp_path / "overfit" / "meta.json").read_text())
    assert meta["sanity"]["train_subset_n_reactions"] == 50

    res = _train(tmp_path, tiny_data, tiny_split, config="sanity_shuffled.yaml",
                 extra=("--epochs", "2", "--run-name", "shuffled"))
    assert res.returncode == 0, res.stderr[-3000:]
    meta = json.loads((tmp_path / "shuffled" / "meta.json").read_text())
    assert meta["sanity"]["shuffle_labels"] is True


def test_regime_mismatch_rejected(tmp_path, tiny_data, tiny_split):
    res = _train(tmp_path, tiny_data, tiny_split, config="cgr_lofo.yaml", extra=("--epochs", "1"))
    assert res.returncode != 0
    assert "does not match" in res.stderr
