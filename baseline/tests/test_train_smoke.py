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


def test_meta_status_and_portable_paths(smoke_run):
    from conftest import REPO_ROOT

    runs, run_dir = smoke_run
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "completed" and "error" not in meta
    # fixture files lie inside the repository: stored relative to its root
    assert meta["data_file"] == "baseline/tests/data/tiny_reactions.csv"
    assert meta["split_file"] == "baseline/tests/data/tiny_split.json"
    assert meta["config_file"] == "baseline/configs/cgr_random.yaml"
    assert meta["argv"][0] == "baseline/src/train.py"
    assert "baseline/configs/cgr_random.yaml" in meta["argv"]
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["run"]["data_file"] == "baseline/tests/data/tiny_reactions.csv"
    assert cfg["run"]["config_file"] == "baseline/configs/cgr_random.yaml"
    assert cfg["run"]["split_file"] == "baseline/tests/data/tiny_split.json"
    # outside the repository: absolute
    assert Path(cfg["run"]["run_dir"]).is_absolute()
    text = (run_dir / "meta.json").read_text() + (run_dir / "config.yaml").read_text()
    assert str(REPO_ROOT) not in text


def test_failed_run_records_status(tmp_path, tiny_data, tiny_split):
    cfg = yaml.safe_load((CONFIGS / "sanity_overfit50.yaml").read_text())
    cfg["sanity"]["train_subset_n"] = 100000  # more than the training set: raises inside the run
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, str(SRC / "train.py"), "--config", str(bad), "--split", str(tiny_split),
           "--data", str(tiny_data), "--seed", "0", "--runs-dir", str(tmp_path / "runs"),
           "--run-name", "broken", "--epochs", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode != 0
    meta = json.loads((tmp_path / "runs" / "broken" / "meta.json").read_text())
    assert meta["status"] == "failed"
    assert meta["error"].startswith("ValueError: train_subset_n=100000")
    assert "end_utc" in meta and "run_time_s" in meta


def test_portable_argv_and_repo_rel(tmp_path):
    from common import REPO_ROOT, portable_argv, repo_rel

    assert repo_rel(REPO_ROOT / "baseline" / "README.md") == "baseline/README.md"
    assert repo_rel(tmp_path) == str(tmp_path.resolve())
    assert repo_rel(None) is None
    argv = [str(REPO_ROOT / "baseline/src/train.py"), "--seed", "0",
            "--config", str(REPO_ROOT / "baseline/configs/cgr_random.yaml")]
    assert portable_argv(argv) == ["baseline/src/train.py", "--seed", "0",
                                   "--config", "baseline/configs/cgr_random.yaml"]


def _loto_split(tmp_path, data, test_type="T01"):
    """A leave-one-type-out split of the fixture: test = every reaction of one type."""
    df = pd.read_csv(data)
    f = df[df["direction"] == "forward"]
    test = sorted(f.loc[f["rxn_type"] == test_type, "reaction_id"])
    test_groups = set(f.loc[f["rxn_type"] == test_type, "group_id"])
    rest = sorted(f.loc[~f["group_id"].isin(test_groups), "reaction_id"])
    split = {"name": f"tiny_loto_{test_type}_seed0", "regime": "loto", "seed": 0,
             "test_family": None, "test_type": test_type,
             "test_type_key": f.loc[f["rxn_type"] == test_type, "rxn_type_key"].iloc[0],
             "train": rest[10:], "val": rest[:10], "test": test}
    path = tmp_path / f"{split['name']}.json"
    path.write_text(json.dumps(split))
    return path, split


def test_loto_config_runs_on_loto_split(tmp_path, tiny_data):
    split_path, split = _loto_split(tmp_path, tiny_data)
    res = _train(tmp_path, tiny_data, split_path, config="cgr_loto.yaml", extra=("--epochs", "1"))
    assert res.returncode == 0, res.stderr[-3000:]
    run_dir = tmp_path / "cgr_loto__tiny_loto_T01_seed0__seed0"
    pred = pd.read_csv(run_dir / "predictions.csv")
    assert list(pred.columns) == PREDICTION_COLUMNS
    assert set(pred.loc[pred["split"] == "test", "rxn_type"]) == {"T01"}
    assert "T01" not in set(pred.loc[pred["split"] == "val", "rxn_type"])
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["split_regime"] == "loto" and meta["test_type"] == "T01"
    assert meta["test_type_key"] == split["test_type_key"] and meta["test_family"] is None
    # the other regime configs refuse a loto split, and the loto config refuses other regimes
    res = _train(tmp_path, tiny_data, split_path, config="cgr_lofo.yaml", extra=("--epochs", "1"))
    assert res.returncode != 0 and "does not match" in res.stderr


def test_loto_config_rejects_random_split(tmp_path, tiny_data, tiny_split):
    res = _train(tmp_path, tiny_data, tiny_split, config="cgr_loto.yaml", extra=("--epochs", "1"))
    assert res.returncode != 0 and "does not match" in res.stderr


def test_check_regime_unit():
    from train import check_regime

    check_regime({"regime": "loto"}, {"name": "x", "regime": "loto"})
    check_regime({"regime": "random"}, {"name": "x", "regime": "random_ungrouped"})
    check_regime({"regime": None}, {"name": "x", "regime": "loto"})
    for want, got in (("loto", "lofo"), ("lofo", "loto"), ("random", "loto")):
        with pytest.raises(ValueError, match="does not match"):
            check_regime({"regime": want}, {"name": "x", "regime": got})
