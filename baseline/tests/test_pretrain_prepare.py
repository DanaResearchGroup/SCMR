"""Tests for baseline/pretrain/prepare_dft.py."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE / "pretrain"))
import prepare_dft as pdft  # noqa: E402

from common import REACTION_COLUMNS, load_reactions  # noqa: E402

FIXTURE = BASELINE.parent / "common" / "tests" / "data" / "prep_raw.csv"


# --- connectivity keys ---------------------------------------------------------------------
def test_side_connectivity_ignores_orders_charges_maps_and_stereo():
    key = pdft.side_connectivity
    # azide drawn neutral (cumulated) and charge-separated; other atom maps and atom order
    a = "[CH3:1][N:2]=[N+:3]=[N-:4]"
    b = "[N:7]#[N+:3][N-:2][CH3:9]"
    assert key(a) == key(b)
    # E and Z, and an unspecified double bond
    assert key("F/C([H])=C([H])/F") == key("F/C([H])=C([H])\\F") == key("FC([H])=C([H])F")
    # tetrahedral stereo
    assert key("[H][C@](F)(O[H])N([H])[H]") == key("[H][C@@](F)(O[H])N([H])[H]")
    # aromatic and Kekule input
    assert key("[H]c1nonc1[H]") == key("[H]C1=NON=C1[H]")
    # hydrogens are kept: different connectivity gives different keys
    assert key("[H]C([H])([H])O[H]") != key("[H]C([H])O[H]")
    assert "[H]" in key("[H]O[H]")


def test_side_connectivity_is_independent_of_atom_and_fragment_order():
    rng = random.Random(0)
    smiles = [s for r in load_reactions(BASELINE.parent / "common/tests/data/tiny_reactions.csv")["rxn_smiles"]
              for s in r.split(">>")]
    assert any("." in s for s in smiles)  # multi-fragment sides are covered
    for smi in smiles:
        mol = pdft.prep.parse_smiles(smi)
        for _ in range(3):
            order = list(range(mol.GetNumAtoms()))
            rng.shuffle(order)
            other = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
            assert pdft.side_connectivity(other) == pdft.side_connectivity(smi)


def test_match_keys_in_both_directions():
    cc = {"rxn1": "A>>B", "rxn2": "B>>A", "rxn3": "C>>D"}
    assert pdft.match_keys(["A>>B", "D>>C", "A>>D"], cc) == [["rxn1", "rxn2"], ["rxn3"], []]


# --- energies ------------------------------------------------------------------------------
def test_check_same_reactions():
    cc = pd.DataFrame({"idx": ["0", "1"], "rsmi": ["a", "b"], "psmi": ["c", "d"]})
    pdft.check_same_reactions(cc.iloc[::-1], cc)  # row order does not matter
    with pytest.raises(ValueError, match="different idx sets"):
        pdft.check_same_reactions(cc.iloc[:1], cc)
    with pytest.raises(ValueError, match="1 reactions have a different psmi"):
        pdft.check_same_reactions(cc.assign(psmi=["c", "x"]), cc)


def test_replace_energies_forward_and_reverse():
    cc = pd.DataFrame({"row_id": ["rxn000003_f", "rxn000003_r"], "reaction_id": ["rxn000003"] * 2,
                       "direction": ["forward", "reverse"], "barrier": ["1", "2"], "dh": ["3", "4"]})
    raw = pd.DataFrame({"idx": ["3"], "dE0": ["50.5"], "dHrxn298": ["-10"]})
    out = pdft.replace_energies(cc, raw)
    assert out["barrier"].tolist() == [50.5, 60.5]
    assert out["dh"].tolist() == [-10.0, 10.0]
    assert cc["barrier"].tolist() == ["1", "2"]


# --- whole script on the small raw fixture -------------------------------------------------
@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Raw fixture as the B97-D3 file; its valid rows (some removed) as the other two."""
    tmp = tmp_path_factory.mktemp("dft")
    raw_dir, processed, results = tmp / "raw", tmp / "processed", tmp / "results"
    raw_dir.mkdir()
    raw = pdft.read_text_table(FIXTURE).rename(columns={"ea": "dE0", "dh": "dHrxn298"})
    raw.to_csv(raw_dir / pdft.B97_RAW, index=False)
    pdft.prep.prepare(raw_dir / pdft.B97_RAW, tmp / "first", tmp / "r.json", tmp / "c.md", tmp / "f.csv", None)
    valid = load_reactions(tmp / "first" / "reactions.csv")["reaction_id"].unique()
    keep = raw[["rxn%06d" % int(i) in set(valid[3:]) for i in raw["idx"]]]
    keep.to_csv(raw_dir / pdft.CC_RAW, index=False)
    wb = keep.assign(dE0=(keep["dE0"].astype(float) + 3).map(str)).iloc[::-1]
    wb.to_csv(raw_dir / pdft.WB97_RAW, index=False)
    pdft.prep.prepare(raw_dir / pdft.CC_RAW, processed, tmp / "r2.json", tmp / "c2.md", tmp / "f2.csv", None)
    before = (processed / pdft.CC_TABLE).read_bytes()
    rep = pdft.run(raw_dir, processed, results)
    assert (processed / pdft.CC_TABLE).read_bytes() == before
    return rep, processed, results


def test_wb97_table_is_cc_table_with_other_energies(prepared):
    _, processed, _ = prepared
    cc, wb = (load_reactions(processed / t) for t in (pdft.CC_TABLE, pdft.WB97_TABLE))
    same = [c for c in REACTION_COLUMNS if c not in ("barrier", "dh")]
    pd.testing.assert_frame_equal(cc[same], wb[same])
    assert np.allclose(wb["barrier"], cc["barrier"] + 3)  # dh unchanged: reverse barriers shift too
    assert np.allclose(wb["dh"], cc["dh"])


def test_b97_table(prepared):
    rep, processed, results = prepared
    df = load_reactions(processed / pdft.B97_TABLE)
    assert list(df.columns) == REACTION_COLUMNS + pdft.EXTRA_COLUMNS
    assert df["reaction_id"].str.fullmatch(r"b97\d{6}").all()
    assert (df["row_id"] == df["reaction_id"] + df["direction"].map({"forward": "_f", "reverse": "_r"})).all()
    f, r = (df[df["direction"] == d].set_index("reaction_id") for d in ("forward", "reverse"))
    assert np.allclose(r["barrier"], f["barrier"] - f["dh"], atol=2e-6)
    cc = load_reactions(processed / pdft.CC_TABLE)
    ids = dict(zip(cc["rxn_type_key"], cc["rxn_type"]))
    assert (df["rxn_type"] == df["rxn_type_key"].map(ids).fillna(pdft.NOT_IN_CC)).all()

    fwd = pdft.load_b97_table(processed / pdft.B97_TABLE)
    assert fwd["cc_match"].isna().sum() == 0 and fwd["scaffold"].isna().sum() == 0
    # every reaction kept in the coupled-cluster file is matched, at least by itself
    for rid, match in zip(fwd["reaction_id"], fwd["cc_match"]):
        twin = "rxn" + rid[3:]
        if twin in set(cc["reaction_id"]):
            assert twin in match.split(";")
    m = rep["b97d3"]["matching"]
    assert m["b97_reactions_matched"] + m["b97_reactions_unmatched"] == m["b97_reactions"] == len(fwd)
    steps = {s["step"]: s for s in rep["b97d3"]["steps"]}
    assert steps["2_parse_and_values"]["dropped"] == {"nonfinite_barrier": 1, "unparsable_reactant_smiles": 1}
    assert json.loads((results / "prep_dft_report.json").read_text())["b97d3"]["matching"] == m
    assert "Generated by" in (results / "DFT_DATA.md").read_text()
