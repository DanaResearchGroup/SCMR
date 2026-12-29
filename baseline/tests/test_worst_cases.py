"""Tests for the helper functions of baseline/analysis/worst_cases.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/analysis"))
spec = importlib.util.spec_from_file_location("scmr_worst_cases",
                                              ROOT / "baseline/analysis/worst_cases.py")
wc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wc)


def test_key_counts():
    c = wc.key_counts("HH:b0f1 XH:b2f0 XX:b0f0c1")
    assert c[("HH", "f")] == 1 and c[("XH", "b")] == 2 and c[("XX", "c")] == 1
    assert sum(c.values()) == 4
    assert wc.key_counts("XX:b1f12")[("XX", "f")] == 12


def test_key_distance_direction_invariant():
    assert wc.key_distance("XX:b1f1", "XX:b1f1c1") == 1
    assert wc.key_distance("XX:b0f1c1", "XX:b1f0c1") == 0  # same change, other direction
    assert wc.key_distance("XH:b1f1", "XX:b1f1") == 4


def test_key_props():
    p = wc.key_props("XH:b1f1 XX:b0f0c2")
    assert p["h_transfer"] and p["n_bond_changes"] == 4 and p["n_heavy_bond_changes"] == 2
    assert not wc.key_props("XX:b1f2c1")["h_transfer"]


def test_reaction_traits_ring_and_fragments():
    # cyclopropane C-C bond broken -> propene-like diradical is one fragment; ring opened
    rxn = ("[C:1]1([H:4])([H:5])[C:2]([H:6])([H:7])[C:3]1([H:8])[H:9]>>"
           "[C:1]([H:4])([H:5])=[C:2]([H:6])[H:7].[C:3]([H:8])[H:9]")
    t = wc.reaction_traits(rxn)
    assert t["heavy_atoms"] == 3
    assert t["n_products"] == 2
    assert t["ring_count_change"] == -1
    assert t["ring_bond_formed_or_broken"]
    assert not t["charged_any"]


def test_spearman_perm_monotone():
    x = np.arange(10)
    rho, p, n = wc.spearman_perm(x, x ** 2, n_perm=2000)
    assert rho == pytest.approx(1.0) and n == 10 and p < 0.01
    rho, p, n = wc.spearman_perm([1, 1, 1, 1], [1, 2, 3, 4])
    assert np.isnan(rho)


def test_plain_smiles_and_carbene():
    rxn = "[C:1]([H:3])([H:4])([H:5])[O:2][H:6]>>[C:1]([H:3])[H:4].[O:2]([H:5])[H:6]"
    assert wc.plain_smiles(rxn) == "CO>>O.[CH2]"
    t = wc.reaction_traits(rxn)
    assert t["carbene_product"] and not t["carbene_reactant"]
    assert t["n_products"] == 2 and t["n_reactants_row"] == 1


def test_key_of_a_reaction_without_bond_change():
    # prepare.py stores this key for a reaction whose two sides have the same bonds
    spec_p = importlib.util.spec_from_file_location("scmr_prepare", ROOT / "common/data/prepare.py")
    prepare = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(prepare)
    assert wc.NO_CHANGE_KEY == prepare.NO_CHANGE_KEY
    assert sum(wc.key_counts(wc.NO_CHANGE_KEY).values()) == 0
    assert wc.key_distance(wc.NO_CHANGE_KEY, "XX:b1f1") == 2
    assert wc.key_distance(wc.NO_CHANGE_KEY, wc.NO_CHANGE_KEY) == 0
