"""Tests for baseline/splits/make_splits.py, run on the processed fixture."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "baseline/tests/data/prep_raw.csv"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load("scmr_prepare_for_splits", "baseline/data/prepare.py")
ms = _load("scmr_make_splits", "baseline/splits/make_splits.py")

CONFIG = {
    "ratios": [0.6, 0.2, 0.2],
    "random_seeds": [0, 1, 2],
    "scaffold_seeds": [0, 1],
    "lofo_seeds": [0, 1],
    "lofo_min_family_size": 5,
}


def rid(i: int) -> str:
    return f"rxn{i:06d}"


@pytest.fixture(scope="module")
def reactions(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("prep")
    prep.prepare(FIXTURE, tmp / "processed", tmp / "r.json", tmp / "c.md", tmp / "fc.csv", None)
    return tmp / "processed" / "reactions.csv"


def make(tmp: Path, reactions: Path, config: dict = CONFIG, extra=()):
    cfg = tmp / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(config))
    out, res = tmp / "splits", tmp / "results"
    code = ms.main(["--reactions", str(reactions), "--config", str(cfg), "--out-dir", str(out),
                    "--results-dir", str(res), *extra])
    return code, out, res


@pytest.fixture(scope="module")
def made(tmp_path_factory, reactions):
    tmp = tmp_path_factory.mktemp("splits")
    code, out, res = make(tmp, reactions)
    assert code == 0
    splits = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json"))}
    return out, res, splits


def test_expected_files(made):
    _, res, splits = made
    expected = {f"random_seed{k}" for k in range(3)} | {f"random_ungrouped_seed{k}" for k in range(3)}
    expected |= {f"scaffold_seed{k}" for k in range(2)}
    for fam in ["intra_H_migration", "R_Addition_MultipleBond", "Intra_R_Add_Endocyclic"]:
        expected |= {f"lofo_{fam}_seed{k}" for k in range(2)}
    assert set(splits) == expected
    folds = (res / "lofo_folds.csv").read_text().splitlines()
    assert folds[0] == "family,n_reactions,tested,reason"
    assert folds[-2].startswith("Intra_Disproportionation,2,False,below")
    assert folds[-1].startswith("unlabelled,1,False,no RMG family label")


def test_contract_fields(made):
    _, _, splits = made
    for s in splits.values():
        for key in ["name", "regime", "seed", "test_family", "val_scheme", "ratios", "train", "val",
                    "test", "excluded", "n", "reactions_sha256", "created_utc"]:
            assert key in s
        for part in ["train", "val", "test", "excluded"]:
            assert s[part] == sorted(s[part])
            assert s["n"][part] == len(s[part])


def _groups(reactions):
    import pandas as pd
    df = pd.read_csv(reactions, dtype={"reaction_id": str})
    f = df[df.direction == "forward"]
    return dict(zip(f.reaction_id, f.group_id)), dict(zip(f.reaction_id, f.family))


def test_invariants(made, reactions):
    _, _, splits = made
    group, family = _groups(reactions)
    all_ids = set(group)
    for name, s in splits.items():
        parts = [set(s[p]) for p in ("train", "val", "test", "excluded")]
        assert sum(len(p) for p in parts) == len(all_ids), name
        assert set().union(*parts) == all_ids, name
        where = {}
        straddle = 0
        for p in ("train", "val", "test"):
            for r in s[p]:
                where.setdefault(group[r], set()).add(p)
        straddle = sum(len(v) > 1 for v in where.values())
        if s["regime"] == "random_ungrouped":
            assert s["stats"]["n_groups_straddling"] == straddle
        else:
            assert straddle == 0, name
        if s["regime"] == "lofo":
            fam = s["test_family"]
            assert set(s["test"]) == {r for r in all_ids if family[r] == fam}
            assert not {r for r in s["train"] + s["val"] if family[r] == fam}
        else:
            assert s["excluded"] == []
        data = ms.Data(reactions)
        assert ms.check_split(s, data) == [], name


def test_random_sizes(made):
    _, _, splits = made
    # 36 reactions, ratios 0.6/0.2/0.2: ungrouped fill gives 21 (<= 21.6) / 7 (<= 7.2) / 8
    assert splits["random_ungrouped_seed0"]["n"] == {"train": 21, "val": 7, "test": 8, "excluded": 0}
    assert splits["random_seed0"]["ratios"] == [0.6, 0.2, 0.2]


def test_seeds_differ(made):
    _, _, splits = made
    tests = [tuple(splits[f"random_ungrouped_seed{k}"]["test"]) for k in range(3)]
    assert len(set(tests)) > 1


def test_lofo_excludes_other_family_duplicates(made):
    _, _, splits = made
    s = splits["lofo_R_Addition_MultipleBond_seed0"]
    # rxn000031 (Intra_Disproportionation) duplicates rxn000015 (R_Addition_MultipleBond)
    assert s["excluded"] == [rid(31)]
    assert s["stats"]["excluded_families"] == {"Intra_Disproportionation": 1}
    assert splits["lofo_intra_H_migration_seed0"]["excluded"] == []
    assert s["val_scheme"] == "random_fraction"
    assert s["ratios"] is None
    # seeds only change the validation set
    assert splits["lofo_R_Addition_MultipleBond_seed1"]["test"] == s["test"]


def test_scaffold_stats(made):
    _, _, splits = made
    st = splits["scaffold_seed0"]["stats"]
    assert st["largest_unit_scaffold"] == ""
    assert st["n_acyclic_reactions"] == 24
    assert sum(st["achieved_ratios"]) == pytest.approx(1.0, abs=1e-5)


def test_reactant_scaffold():
    assert ms.reactant_scaffold("[CH3:1][CH3:2]>>[CH3:1].[CH3:2]") == ""
    s = ms.reactant_scaffold(
        "[CH2:1]([c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1)[CH3:8]>>[CH2:1]=[CH2:8]")
    assert s == "c1ccccc1"
    assert ms.reactant_scaffold("C1CC1.c1ccccc1C>>C") == "C1CC1.c1ccccc1"


def test_fill_rule():
    units = [["a", "b", "c"], ["d"], ["e"], ["f", "g"]]
    parts = ms.fill(units, [0.5, 0.25, 0.25], 7)
    # train 3 (<=3.5), 'd' does not fit train (4 > 3.5) -> val (1 <= 1.75), 'e' -> test, 'f g' -> test
    assert parts == {"train": ["a", "b", "c"], "val": ["d"], "test": ["e", "f", "g"]}


def test_safe_name():
    assert ms.safe_name("1,3_Insertion_CO2") == "1_3_Insertion_CO2"
    assert ms.safe_name("1+2_Cycloaddition") == "1_2_Cycloaddition"


def test_deterministic(tmp_path, made, reactions):
    out1, _, splits = made
    code, out2, _ = make(tmp_path, reactions)
    assert code == 0
    for p in out2.glob("*.json"):
        a = ms.content_without_time(json.loads(p.read_text()))
        b = ms.content_without_time(splits[p.stem])
        assert a == b, p.name


def test_overwrite_refused(tmp_path, reactions):
    code, out, _ = make(tmp_path, reactions)
    assert code == 0
    before = {p.name: p.read_text() for p in out.glob("*.json")}
    code, _, _ = make(tmp_path, reactions)
    assert code == 1
    assert {p.name: p.read_text() for p in out.glob("*.json")} == before
    code, _, _ = make(tmp_path, reactions, extra=["--force"])
    assert code == 0


def test_check_mode(tmp_path, reactions):
    code, out, _ = make(tmp_path, reactions)
    assert code == 0
    check = ["--reactions", str(reactions), "--out-dir", str(out), "--check"]
    assert ms.main(check) == 0
    # move one test reaction to train: the check must fail
    path = out / "random_seed0.json"
    s = json.loads(path.read_text())
    moved = s["test"].pop()
    s["train"] = sorted(s["train"] + [moved])
    s["n"]["train"] += 1
    s["n"]["test"] -= 1
    ms.write_json(path, s)
    assert ms.main(check) == 1


def test_check_detects_changed_reactions(tmp_path, reactions):
    code, out, _ = make(tmp_path, reactions)
    changed = tmp_path / "changed.csv"
    changed.write_text(reactions.read_text() + "\n")  # same rows, different bytes
    data = ms.Data(changed)
    s = json.loads((out / "random_seed0.json").read_text())
    assert any("reactions_sha256" in p for p in ms.check_split(s, data))


def test_lofo_val_family_scheme(tmp_path, reactions):
    cfg = dict(CONFIG, lofo_val_scheme="family", lofo_val_family="Intra_R_Add_Endocyclic",
               lofo_seeds=[0], lofo_test_families=["intra_H_migration", "Intra_R_Add_Endocyclic"])
    code, out, res = make(tmp_path, reactions, cfg, extra=["--regimes", "lofo"])
    assert code == 0
    _, family = _groups(reactions)
    s = json.loads((out / "lofo_intra_H_migration_seed0.json").read_text())
    assert s["val_scheme"] == "family"
    assert {r for r in family if family[r] == "Intra_R_Add_Endocyclic"} <= set(s["val"])
    fb = json.loads((out / "lofo_Intra_R_Add_Endocyclic_seed0.json").read_text())
    assert fb["val_scheme"] == "random_fraction"
    assert "fell back" in fb["stats"]["val_scheme_note"]
    folds = (res / "lofo_folds.csv").read_text()
    assert "R_Addition_MultipleBond,10,False,not in lofo_test_families" in folds
    assert not (out / "lofo_R_Addition_MultipleBond_seed0.json").exists()


def test_unlabelled_is_never_a_test_fold(tmp_path, reactions):
    assert ms.NO_FAMILY_LABEL == prep.NO_FAMILY_LABEL
    cfg = dict(CONFIG, lofo_min_family_size=1, lofo_seeds=[0])
    code, out, res = make(tmp_path, reactions, cfg, extra=["--regimes", "lofo"])
    assert code == 0
    assert not list(out.glob("lofo_unlabelled_*.json"))
    assert (out / "lofo_Intra_Disproportionation_seed0.json").exists()
    _, family = _groups(reactions)
    unl = {r for r in family if family[r] == ms.NO_FAMILY_LABEL}
    assert unl
    for f in out.glob("lofo_*.json"):
        s = json.loads(f.read_text())
        assert unl <= set(s["train"]) | set(s["val"])
    (tmp_path / "x").mkdir()
    with pytest.raises(SystemExit):
        make(tmp_path / "x", reactions, dict(cfg, lofo_test_families=["unlabelled"]),
             extra=["--regimes", "lofo"])


def test_committed_config_defaults():
    cfg = ms.load_config(ROOT / "baseline/splits/split_config.yaml")
    assert cfg["ratios"] == [0.85, 0.05, 0.10]
    assert cfg["random_seeds"] == [0, 1, 2, 3, 4]
    assert cfg["scaffold_seeds"] == [0, 1, 2, 3, 4]
    assert cfg["lofo_seeds"] == [0, 1, 2]
    assert cfg["lofo_min_family_size"] == 100
    assert cfg["lofo_val_scheme"] == "random_fraction"
    assert cfg["lofo_val_fraction"] == 0.10
    assert cfg["lofo_test_families"] is None and cfg["lofo_val_family"] is None
