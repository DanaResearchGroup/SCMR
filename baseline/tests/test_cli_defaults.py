"""Our model configs must equal the `chemprop train` CLI defaults of the installed Chemprop
(v2.3.1), except for documented departures. This catches drift if Chemprop changes defaults."""

from pathlib import Path

import pytest
import yaml

import chemprop
from train import build_chemprop_args, cli_defaults, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REGIME_CONFIGS = ["cgr_random.yaml", "cgr_scaffold.yaml", "cgr_lofo.yaml", "cgr_loto.yaml"]
DEFAULT_CONFIGS = [*REGIME_CONFIGS, "sanity_shuffled.yaml"]
# Departures from the CLI defaults shared by every config, with the value we use.
DEPARTURES = {"keep_h": True}
# Additional, deliberate departures of the overfitting sanity check.
OVERFIT_DEPARTURES = {"batch_size": 10, "epochs": 300}


def _norm(v):
    return v[0] if isinstance(v, list) and len(v) == 1 else v


def test_chemprop_version():
    assert chemprop.__version__ == "2.3.1"


def test_known_cli_defaults():
    """Spot-check the defaults we rely on, so a silent change in Chemprop is visible here."""
    d = cli_defaults()
    expected = {
        "rxn_mode": "REAC_DIFF", "multi_hot_atom_featurizer_mode": "V2", "keep_h": False,
        "message_hidden_dim": [300], "depth": [3], "dropout": 0.0, "aggregation": "norm",
        "aggregation_norm": 100, "atom_messages": False, "message_bias": False,
        "undirected": False, "activation": "RELU", "ffn_hidden_dim": [300], "ffn_num_layers": 1,
        "batch_norm": False, "task_type": "regression", "loss_function": None, "metrics": None,
        "tracking_metric": "val_loss", "batch_size": 64, "warmup_epochs": 2, "init_lr": 1e-4,
        "max_lr": 1e-3, "final_lr": 1e-4, "epochs": 50, "patience": None, "min_delta": 0.0,
        "grad_clip": None, "num_workers": 0, "no_cache": False, "split_sizes": [0.8, 0.1, 0.1],
        "data_seed": 0, "pytorch_seed": None, "ensemble_size": 1,
    }
    for k, v in expected.items():
        assert d[k] == v, f"CLI default of {k} is {d[k]!r}, expected {v!r}"


@pytest.mark.parametrize("name", DEFAULT_CONFIGS)
def test_config_matches_cli_defaults(name):
    cfg = load_config(CONFIGS / name)
    defaults = cli_defaults()
    for key, value in cfg["chemprop"].items():
        assert key in defaults, f"{name}: '{key}' is not a chemprop train argument"
        if key in DEPARTURES:
            assert value == DEPARTURES[key], f"{name}: {key}"
        else:
            assert value == _norm(defaults[key]), f"{name}: {key}={value!r} != CLI {defaults[key]!r}"
    assert cfg["chemprop"]["epochs"] == 50
    assert cfg["training"]["checkpoint_selection"] == "best_val_loss"
    assert cfg["training"]["val_check_every_n_epochs"] == 1


@pytest.mark.parametrize("name", DEFAULT_CONFIGS)
def test_resolved_namespace_differs_only_where_intended(name):
    """The full namespace handed to Chemprop differs from the CLI defaults only in keys that do
    not change the model, plus the documented departures."""
    cfg = load_config(CONFIGS / name)
    ns = vars(build_chemprop_args(cfg, seed=3))
    defaults = cli_defaults()
    allowed = {"keep_h", "accelerator", "devices", "data_seed", "pytorch_seed",
               "reaction_columns", "target_columns", "num_workers"}
    diff = {k for k in defaults if ns[k] != defaults[k]}
    assert diff <= allowed, diff - allowed
    assert ns["data_seed"] == 3 and ns["pytorch_seed"] == 3


def test_overfit_departures_are_exactly_documented():
    cfg = load_config(CONFIGS / "sanity_overfit50.yaml")
    defaults = cli_defaults()
    diff = {k: v for k, v in cfg["chemprop"].items() if v != _norm(defaults[k])}
    assert diff == {**DEPARTURES, **OVERFIT_DEPARTURES}
    assert cfg["sanity"]["train_subset_n"] == 50 and cfg["sanity"]["predict_train"] is True
    assert cfg["training"]["checkpoint_selection"] == "last"


def test_regime_configs_identical_except_regime():
    raw = {n: yaml.safe_load((CONFIGS / n).read_text()) for n in REGIME_CONFIGS}
    regimes = {n: d.pop("regime") for n, d in raw.items()}
    assert regimes == {"cgr_random.yaml": "random", "cgr_scaffold.yaml": "scaffold",
                       "cgr_lofo.yaml": "lofo", "cgr_loto.yaml": "loto"}
    for d in raw.values():
        d.pop("description")
    first, *rest = raw.values()
    assert all(d == first for d in rest)
