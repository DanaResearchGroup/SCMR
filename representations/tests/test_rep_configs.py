"""The two-graph and fingerprint configs differ from the CGR baseline only where documented."""

from pathlib import Path

import pytest
import yaml

from train import build_chemprop_args, cli_defaults, load_config

REPO = Path(__file__).resolve().parents[2]
CGR = REPO / "baseline" / "configs"
REP = REPO / "representations" / "configs"
REGIMES = ["random", "scaffold", "lofo", "loto"]


@pytest.mark.parametrize("regime", REGIMES)
def test_two_graph_equals_cgr_except_documented(regime):
    cgr = yaml.safe_load((CGR / f"cgr_{regime}.yaml").read_text())
    two = yaml.safe_load((REP / f"two_graph_{regime}.yaml").read_text())
    assert two["regime"] == cgr["regime"] == regime
    assert two.pop("model") == {"representation": "two_graph"}
    assert two["chemprop"].pop("mpn_shared") is True
    for d in (cgr, two):
        d.pop("description")
    assert two == cgr


def test_two_graph_namespace_differs_from_cli_defaults_only_where_intended():
    cfg = load_config(REP / "two_graph_loto.yaml")
    ns = vars(build_chemprop_args(cfg, seed=2))
    defaults = cli_defaults()
    allowed = {"keep_h", "mpn_shared", "smiles_columns", "accelerator", "devices", "data_seed",
               "pytorch_seed", "target_columns", "num_workers"}
    diff = {k for k in defaults if ns[k] != defaults[k]}
    assert diff <= allowed, diff - allowed
    assert ns["smiles_columns"] == ["reactant_smiles", "product_smiles"]
    assert ns["reaction_columns"] is None and ns["mpn_shared"] is True


def test_cgr_config_still_gives_reaction_input():
    cfg = load_config(CGR / "cgr_loto.yaml")
    assert cfg["model"] == {"representation": "cgr"}
    ns = vars(build_chemprop_args(cfg, seed=0))
    assert ns["reaction_columns"] == ["rxn_smiles"] and ns["smiles_columns"] is None


def test_unknown_representation_is_rejected(tmp_path):
    cfg = yaml.safe_load((REP / "two_graph_random.yaml").read_text())
    cfg["model"]["representation"] = "three_graph"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="representation"):
        load_config(path)


def test_fp_configs_identical_except_regime_and_match_chemprop_training():
    import train_fp

    raw = {r: train_fp.load_config(REP / f"fp_{r}.yaml") for r in REGIMES}
    assert {r: d.pop("regime") for r, d in raw.items()} == {r: r for r in REGIMES}
    for d in raw.values():
        d.pop("description")
    first, *rest = raw.values()
    assert all(d == first for d in rest)
    cgr = load_config(CGR / "cgr_loto.yaml")["chemprop"]
    opt = first["optimisation"]
    for key in ("batch_size", "epochs", "warmup_epochs", "init_lr", "max_lr", "final_lr"):
        assert opt[key] == cgr[key], key
    assert first["network"] == {"hidden_dim": cgr["ffn_hidden_dim"],
                                "n_hidden_layers": cgr["ffn_num_layers"],
                                "dropout": cgr["dropout"]}


def test_fp_config_rejects_missing_and_unknown_keys(tmp_path):
    import train_fp

    cfg = yaml.safe_load((REP / "fp_random.yaml").read_text())
    del cfg["fingerprint"]["radius"]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="lacks"):
        train_fp.load_config(path)
    cfg = yaml.safe_load((REP / "fp_random.yaml").read_text())
    cfg["network"]["width"] = 5
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unknown"):
        train_fp.load_config(path)


@pytest.mark.parametrize("regime", REGIMES)
def test_mapped_difference_equals_cgr_except_documented(regime):
    cgr = yaml.safe_load((CGR / f"cgr_{regime}.yaml").read_text())
    new = yaml.safe_load((REP / f"mapped_difference_{regime}.yaml").read_text())
    assert new["regime"] == regime
    assert new.pop("model") == {"representation": "mapped_difference"}
    assert new["chemprop"].pop("mpn_shared") is True
    assert new["chemprop"].pop("reorder_atoms") is True and cgr["chemprop"].pop("reorder_atoms") is False
    for d in (cgr, new):
        d.pop("description")
    assert new == cgr


def test_mapped_difference_needs_reorder_atoms(tmp_path):
    cfg = yaml.safe_load((REP / "mapped_difference_random.yaml").read_text())
    cfg["chemprop"]["reorder_atoms"] = False
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="reorder_atoms"):
        load_config(path)
