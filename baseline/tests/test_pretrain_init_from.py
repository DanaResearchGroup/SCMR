"""Tests of train.py --init-from on the 100-reaction fixture."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

import train as T
from common import sha256_file

SRC = Path(__file__).resolve().parents[2] / "common" / "src"
CONFIGS = Path(__file__).resolve().parents[1] / "pretrain" / "configs"
OUT = T.OUTPUT_TRANSFORM_PREFIX


def _train(runs, name, *extra, config="pt_stage1.yaml", data=None):
    from conftest import FIXTURE_DATA, FIXTURE_SPLIT

    cmd = [sys.executable, str(SRC / "train.py"), "--config", str(CONFIGS / config), "--split", str(FIXTURE_SPLIT),
           "--data", str(data or FIXTURE_DATA), "--seed", "0", "--epochs", "2", "--torch-threads", "1",
           "--runs-dir", str(runs), "--run-name", name, *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    runs = tmp_path_factory.mktemp("init")
    res = _train(runs, "source")
    assert res.returncode == 0, res.stderr[-3000:]
    return runs / "source"


def _checkpoint(run):
    return run / json.loads((run / "meta.json").read_text())["checkpoint"]["path"]


def _model(mean, std, hidden=300, depth=3):
    """A fresh model built the way train.py builds it, with a given target scaler."""
    from chemprop.cli.train import build_model
    from chemprop.nn.transforms import UnscaleTransform
    from conftest import FIXTURE_DATA

    cfg = T.load_config(CONFIGS / "pt_finetune.yaml")
    cfg["chemprop"].update(message_hidden_dim=hidden, depth=depth)
    args = T.build_chemprop_args(cfg, seed=5)
    part = pd.read_csv(FIXTURE_DATA).head(4)
    dset = T.make_reaction_dataset(part, part["barrier"].to_numpy(), args)
    torch.manual_seed(5)
    return build_model(args, dset, UnscaleTransform([mean], [std]), (None, [None], [None], [None]))


def test_parameters_from_checkpoint_output_transform_from_new_scaler(source_run):
    ckpt = _checkpoint(source_run)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    model = _model(mean=12.5, std=3.25)
    params = dict(model.named_parameters())
    assert any(not torch.equal(p, saved[k]) for k, p in params.items())  # different before
    T.init_model_from_checkpoint(model, ckpt)
    assert set(params) == {k for k in saved if not k.startswith(OUT) and "task_weights" not in k}
    for k, p in model.named_parameters():
        assert torch.equal(p, saved[k]), k
        assert p.requires_grad, k  # nothing frozen
    assert model.predictor.output_transform.mean.item() == 12.5
    assert model.predictor.output_transform.scale.item() == 3.25
    assert saved[OUT + "mean"].item() != 12.5
    # learning rates are those of the new config, not those of the checkpoint
    assert (model.init_lr, model.max_lr, model.final_lr) == (1e-5, 1e-4, 1e-5)


def test_mismatches_fail_loudly(source_run, tmp_path):
    ckpt = _checkpoint(source_run)
    with pytest.raises(ValueError, match="shape mismatch"):
        T.init_model_from_checkpoint(_model(0.0, 1.0, hidden=200), ckpt)
    with pytest.raises(ValueError, match="depth is 3, this config has 4"):
        T.init_model_from_checkpoint(_model(0.0, 1.0, depth=4), ckpt)


def test_run_with_init_from(source_run, tmp_path):
    from conftest import FIXTURE_DATA

    data = tmp_path / "shifted.csv"  # another "level of theory": other mean and spread
    df = pd.read_csv(FIXTURE_DATA)
    df.assign(barrier=2 * df["barrier"] + 30).to_csv(data, index=False)
    res = _train(tmp_path, "second", "--init-from", str(source_run), config="pt_finetune.yaml", data=data)
    assert res.returncode == 0, res.stderr[-3000:]
    run = tmp_path / "second"
    meta = json.loads((run / "meta.json").read_text())
    entry = meta["init_from"]
    assert entry["run_name"] == "source" and entry["data_file"] == "common/tests/data/tiny_reactions.csv"
    assert entry["source"] == str(source_run.resolve())
    assert entry["checkpoint_sha256"] == sha256_file(_checkpoint(source_run))
    assert yaml.safe_load((run / "config.yaml").read_text())["run"]["init_from"] == entry
    # the scaler of the second run is that of its own training rows, in meta and in its checkpoint
    first = json.loads((source_run / "meta.json").read_text())["target_scaler"]
    assert meta["target_scaler"]["mean_kcal_mol"] == pytest.approx(2 * first["mean_kcal_mol"] + 30)
    saved = torch.load(_checkpoint(run), map_location="cpu", weights_only=False)["state_dict"]
    assert saved[OUT + "mean"].item() == pytest.approx(meta["target_scaler"]["mean_kcal_mol"], rel=1e-5)


def test_run_without_init_from_records_nothing(source_run):
    meta = json.loads((source_run / "meta.json").read_text())
    assert "init_from" not in meta and "init_from" not in (source_run / "config.yaml").read_text()


def test_resolve_init_checkpoint(source_run, tmp_path):
    ckpt = _checkpoint(source_run)
    path, by_dir = T.resolve_init_checkpoint(source_run)
    assert path == ckpt
    path, by_file = T.resolve_init_checkpoint(ckpt)
    assert path == ckpt and by_file["run_name"] == "source"
    assert by_file["checkpoint_sha256"] == by_dir["checkpoint_sha256"]

    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(FileNotFoundError, match="no meta.json"):
        T.resolve_init_checkpoint(bad)
    (bad / "meta.json").write_text(json.dumps({"status": "failed"}))
    with pytest.raises(ValueError, match="not 'completed'"):
        T.resolve_init_checkpoint(bad)
    (bad / "meta.json").write_text(json.dumps({"status": "completed", "checkpoint": {"path": "checkpoints/x.ckpt"}}))
    with pytest.raises(FileNotFoundError, match="not found"):
        T.resolve_init_checkpoint(bad)
    with pytest.raises(ValueError, match="not a run directory"):
        T.resolve_init_checkpoint(tmp_path / "weights.pt")


def test_bad_init_from_leaves_no_run_directory(tmp_path):
    res = _train(tmp_path, "never", "--init-from", str(tmp_path / "nothing.ckpt"))
    assert res.returncode != 0 and "not found" in res.stderr
    assert not (tmp_path / "never").exists()
