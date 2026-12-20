"""Tests for baseline/analysis/bond_change_groups.py on hand-checkable reactions."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/analysis"))
spec = importlib.util.spec_from_file_location(
    "scmr_bond_change_groups", ROOT / "baseline/analysis/bond_change_groups.py")
bcg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bcg)

# Acetaldehyde -> vinyl alcohol (keto-enol): H4 moves from C1 to O3.
KETO_ENOL = ("[C:1]([H:4])([H:5])([H:6])[C:2](=[O:3])[H:7]"
             ">>[C:1](=[C:2]([O:3][H:4])[H:7])([H:5])[H:6]")
# Buta-1,3-diene -> cyclobutene: ring closure C1-C4.
RING_CLOSURE = ("[C:1](=[C:2]([C:3](=[C:4]([H:9])[H:10])[H:8])[H:7])([H:5])[H:6]"
                ">>[C:1]1([H:5])([H:6])[C:2]([H:7])=[C:3]([H:8])[C:4]1([H:9])[H:10]")
# Benzene written with the two different Kekule structures on the two sides: no change.
BENZENE_SWAP = ("[CH:1]1=[CH:2][CH:3]=[CH:4][CH:5]=[CH:6]1"
                ">>[CH:1]1[CH:2]=[CH:3][CH:4]=[CH:5][CH:6]=1")


def reverse(rxn: str) -> str:
    r, p = rxn.split(">>")
    return f"{p}>>{r}"


def test_hydrogen_shift_keys():
    keys = bcg.reaction_keys(KETO_ENOL, "kekule_min")
    assert keys["L1"] == "C-C:1>2 C-H:1>0 C-O:2>1 H-O:0>1"
    # L2 is the minimum over the two directions: the enol -> keto direction sorts first.
    assert keys["L2"] == "C-C:down C-H:formed C-O:up H-O:broken"
    assert keys["L3"] == "XH:b1f1 XX:b0f0c2"


def test_ring_closure_keys():
    keys = bcg.reaction_keys(RING_CLOSURE, "kekule_min")
    assert keys["L1"] == "C-C:0>1 C-C:1>2 C-C:2>1 C-C:2>1"
    # L2 is the minimum over the two directions: the ring-opening direction sorts first.
    assert keys["L2"] == "C-C:broken C-C:down C-C:up C-C:up"
    assert keys["L3"] == "XX:b0f1c3"
    assert len(bcg.bond_changes(RING_CLOSURE)) == 4


@pytest.mark.parametrize("rxn", [KETO_ENOL, RING_CLOSURE, BENZENE_SWAP])
@pytest.mark.parametrize("mode", bcg.MODES)
def test_direction_invariance(rxn, mode):
    assert bcg.reaction_keys(rxn, mode) == bcg.reaction_keys(reverse(rxn), mode)


def test_kekule_non_uniqueness():
    # Aromatic orders and the minimal Kekule choice both see no change in an unchanged ring.
    assert bcg.bond_changes(BENZENE_SWAP, "aromatic") == []
    assert bcg.bond_changes(BENZENE_SWAP, "kekule_min") == []
    mol = bcg.parse_side(BENZENE_SWAP.split(">>")[0], kekulize=False)
    assert len(bcg.kekule_forms(mol)) == 2


def test_main_writes_outputs(tmp_path):
    rows = []
    for i, rxn in enumerate([KETO_ENOL, RING_CLOSURE]):
        for direction, s in (("forward", rxn), ("reverse", reverse(rxn))):
            rows.append({"row_id": f"r{i}_{direction[0]}", "reaction_id": f"r{i}", "group_id": i,
                         "direction": direction, "family": "ketoenol" if i == 0 else "unlabelled",
                         "rxn_smiles": s, "barrier": 50.0 + i, "dh": 0.0})
    data = tmp_path / "reactions.csv"
    pd.DataFrame(rows).to_csv(data, index=False)
    out = tmp_path / "out"
    assert bcg.main(["--data", str(data), "--out-dir", str(out)]) == 0
    rt = pd.read_csv(out / "reaction_types.csv")
    assert len(rt) == 2 and list(rt["n_bond_changes"]) == [4, 4]
    for name in ("summary.json", "SUMMARY.md", "type_counts_L1.csv", "type_counts_L2.csv",
                 "type_counts_L3.csv"):
        assert (out / name).is_file(), name


def test_uses_the_shared_bond_change_module():
    spec2 = importlib.util.spec_from_file_location("scmr_bc_module", ROOT / "baseline/data/bond_changes.py")
    mod = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod)
    assert bcg.MODES == mod.MODES and bcg.LEVELS == mod.LEVELS
    assert bcg.reaction_keys.__module__ == "bond_changes"
    for rxn in (KETO_ENOL, RING_CLOSURE):
        assert bcg.reaction_keys(rxn, "kekule_min") == mod.reaction_keys(rxn, "kekule_min")
