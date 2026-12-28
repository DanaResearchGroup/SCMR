"""The configs of the pretraining check equal cgr_scaffold.yaml except where the design says so."""

from pathlib import Path

import pytest
import yaml

from train import build_chemprop_args, load_config

BASELINE = Path(__file__).resolve().parents[1]
REFERENCE = BASELINE / "configs" / "cgr_scaffold.yaml"
CONFIGS = BASELINE / "pretrain" / "configs"
FINETUNE_LR = {"init_lr": 1e-5, "max_lr": 1e-4, "final_lr": 1e-5}


@pytest.mark.parametrize("name, departures", [("pt_stage1.yaml", {}), ("pt_finetune.yaml", FINETUNE_LR)])
def test_config_equals_scaffold_config_except_learning_rates(name, departures):
    ref, cfg = (yaml.safe_load(p.read_text()) for p in (REFERENCE, CONFIGS / name))
    assert set(cfg) == set(ref)
    assert cfg["regime"] is None and ref["regime"] == "scaffold"
    assert set(cfg["chemprop"]) == set(ref["chemprop"])
    diff = {k: v for k, v in cfg["chemprop"].items() if v != ref["chemprop"][k]}
    assert diff == departures
    for section in set(ref) - {"chemprop", "regime", "description"}:
        assert cfg[section] == ref[section], section


def test_finetune_learning_rates_reach_chemprop_as_numbers():
    args = build_chemprop_args(load_config(CONFIGS / "pt_finetune.yaml"), seed=0)
    assert {k: getattr(args, k) for k in FINETUNE_LR} == FINETUNE_LR
    assert args.epochs == 50
