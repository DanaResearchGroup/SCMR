"""Tests of the hold-out rules in baseline/pretrain/make_pretrain_splits.py on hand-made tables."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE / "pretrain"))
import make_pretrain_splits as mps  # noqa: E402

from common import check_split, load_reactions, load_split  # noqa: E402

# Coupled-cluster reactions: connectivity key, reactant scaffold.
CC = mps.CCInfo(
    scaffold={"rxn1": "", "rxn2": "S_val", "rxn3": "S_test", "rxn4": "S_excl"},
    conn_key={"rxn1": "A>>B", "rxn2": "C>>D", "rxn3": "E>>F", "rxn4": "G>>H"},
)
# B97-D3: id, group, type key, scaffold, connectivity key, coupled-cluster matches.
B97 = pd.DataFrame(
    [("b1", 0, "K1", "", "A>>B", "rxn1"),              # matches a training reaction
     ("b2", 1, "K1", "x", "D>>C", "rxn2"),             # matches the validation reaction, reversed
     ("b3", 2, "K1", "x", "F>>E", "rxn3"),             # matches the test reaction, reversed
     ("b4", 3, "K1", "x", "G>>H", "rxn4"),             # matches the excluded reaction
     ("b5", 4, "K1", "S_test", "P>>Q", ""),            # scaffold of the test reaction only
     ("b6", 5, "K1", "S_val", "P>>R", ""),             # scaffold of the validation reaction only
     ("b7", 6, "K_out", "x", "P>>S", ""),              # held-out type only
     ("b8", 7, "K1", "S_excl", "P>>T", ""),            # scaffold of an excluded reaction: no rule
     ("b9", 8, "K1", "x", "P>>U", ""),                 # nothing
     ("b10", 9, "K1", "S_test", "C>>D", "rxn2")],      # val by match and test by scaffold: test wins
    columns=["reaction_id", "group_id", "rxn_type_key", "scaffold", "conn_key", "cc_match"])


def target(regime, **kw):
    return {"name": f"t_{regime}", "regime": regime, "seed": 0, "train": ["rxn1"], "val": ["rxn2"],
            "test": ["rxn3"], "excluded": ["rxn4"], "test_type_key": "K_out" if regime == "loto" else None, **kw}


def assign(regime, b97=B97, **kw):
    return mps.assign_strict(b97, target(regime, **kw), CC.scaffold)


def verify(parts, tgt, b97=B97):
    maps = [dict(zip(b97["reaction_id"], b97[c])) for c in ("conn_key", "scaffold", "rxn_type_key")]
    return mps.verify_strict(parts, tgt, *maps, CC)


def test_match_rule_random_regime():
    parts, counts = assign("random")
    assert parts["test"] == ["b3", "b4"]
    assert parts["val"] == ["b10", "b2"]
    assert set(parts["train"]) == {"b1", "b5", "b6", "b7", "b8", "b9"}
    assert counts["test_by_match"] == 2 and "test_by_scaffold" not in counts and "test_by_type" not in counts
    verify(parts, target("random"))


def test_multiple_matches_use_the_most_held_out_one():
    b97 = B97.copy()
    b97.loc[b97["reaction_id"] == "b1", "cc_match"] = "rxn1;rxn2;rxn3"
    assert "b1" in assign("random", b97)[0]["test"]
    b97.loc[b97["reaction_id"] == "b1", "cc_match"] = "rxn1;rxn2"
    assert "b1" in assign("random", b97)[0]["val"]


def test_scaffold_rule():
    parts, counts = assign("scaffold")
    assert parts["test"] == ["b10", "b3", "b4", "b5"]
    assert parts["val"] == ["b2", "b6"]
    assert set(parts["train"]) == {"b1", "b7", "b8", "b9"}
    assert counts["test_by_scaffold"] == 2 and counts["test_by_scaffold_only"] == 2
    assert counts["val_by_match"] == 1 and counts["val_by_scaffold_only"] == 1
    verify(parts, target("scaffold"))


def test_acyclic_test_reaction_holds_out_acyclic_reactants():
    """The empty scaffold is a scaffold like any other, as in the target splits."""
    parts, _ = assign("scaffold", train=["rxn3"], test=["rxn1"])
    assert "b1" in parts["test"]
    acyclic = B97.assign(scaffold=[""] * len(B97))
    parts, _ = assign("scaffold", acyclic, train=["rxn3"], test=["rxn1"])
    assert parts["train"] == [] and parts["val"] == []


def test_type_rule():
    parts, counts = assign("loto")
    assert parts["test"] == ["b3", "b4", "b7"]
    assert parts["val"] == ["b10", "b2"]
    assert counts["test_by_type"] == 1 and counts["test_by_type_only"] == 1
    verify(parts, target("loto"))


def test_group_moves_to_most_held_out_part():
    b97 = B97.copy()
    b97.loc[b97["reaction_id"].isin(["b9", "b2", "b3"]), "group_id"] = 50  # train, val, test
    b97.loc[b97["reaction_id"].isin(["b1", "b10"]), "group_id"] = 51       # train, val
    parts, counts = assign("random", b97)
    assert {"b9", "b2", "b3"} <= set(parts["test"]) and {"b1", "b10"} <= set(parts["val"])
    assert (counts["groups_straddling"], counts["moved_to_test_by_group"], counts["moved_to_val_by_group"]) == (2, 2, 1)
    where = {r: p for p in parts for r in parts[p]}
    assert b97.groupby("group_id")["reaction_id"].agg(lambda s: len({where[r] for r in s})).max() == 1


@pytest.mark.parametrize("regime, leaked, message", [
    ("random", "b3", "match a held-out"), ("random", "b2", "match a held-out"),
    ("random", "b4", "match a held-out"), ("scaffold", "b5", "held-out scaffold"),
    ("scaffold", "b6", "held-out scaffold"), ("loto", "b7", "held-out type key")])
def test_verification_catches_leaks(regime, leaked, message):
    parts, _ = assign(regime)
    parts = {p: [r for r in ids if r != leaked] for p, ids in parts.items()}
    parts["train"].append(leaked)
    with pytest.raises(mps.HoldoutError, match=message):
        verify(parts, target(regime))


def test_verification_does_not_rely_on_cc_match():
    blind = B97.assign(cc_match="")
    parts, _ = assign("random", blind)
    with pytest.raises(mps.HoldoutError, match="match a held-out"):
        verify(parts, target("random"))


@pytest.mark.parametrize("regime", ["lofo", "random_ungrouped"])
def test_other_regimes_are_refused(regime):
    with pytest.raises(ValueError, match="no hold-out rules for regime"):
        assign(regime)


def test_loto_without_type_key_is_refused():
    with pytest.raises(ValueError, match="without test_type_key"):
        assign("loto", test_type_key=None)


def test_alldft_parts():
    groups = {f"r{i:03d}": i // 2 for i in range(400)}  # pairs
    parts = mps.alldft_parts(groups)
    assert parts == mps.alldft_parts(groups)
    assert (len(parts["train"]), len(parts["val"]), parts["test"]) == (380, 20, [])
    assert not {groups[r] for r in parts["train"]} & {groups[r] for r in parts["val"]}


def test_script_writes_checked_files_once(tmp_path, tiny_data):
    """Command line on the training fixture, used as coupled-cluster and as B97-D3 table."""
    df = pd.read_csv(tiny_data, dtype=str, keep_default_na=False)
    processed, out = tmp_path / "processed", tmp_path / "splits"
    processed.mkdir()
    df.to_csv(processed / "reactions.csv", index=False)
    df.to_csv(processed / "reactions_wb97xd3.csv", index=False)
    b97 = df.assign(reaction_id=df["reaction_id"].str.replace("rxn", "b97"),
                    row_id=df["row_id"].str.replace("rxn", "b97"))
    fwd = b97[b97["direction"] == "forward"]
    keys = {r: mps.pdft.connectivity_key(s) for r, s in zip(fwd["reaction_id"], fwd["rxn_smiles"])}
    cc_keys = {"rxn" + r[3:]: k for r, k in keys.items()}
    match = dict(zip(keys, (";".join(m) for m in mps.pdft.match_keys(list(keys.values()), cc_keys))))
    scaffold = {r: mps.ms.reactant_scaffold(s) for r, s in zip(fwd["reaction_id"], fwd["rxn_smiles"])}
    for col, values in (("scaffold", scaffold), ("conn_key", keys), ("cc_match", match)):
        b97[col] = b97["reaction_id"].map(values)
    b97.to_csv(processed / "reactions_b97d3.csv", index=False)

    split = BASELINE.parent / "common" / "tests" / "data" / "tiny_split.json"
    argv = ["--targets", str(split), "--alldft", "--processed-dir", str(processed), "--out-dir", str(out)]
    assert mps.main(argv) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "b97_alldft.json", "b97_strict__tiny_random_seed0.json", "wb97_alldft.json"]
    s = load_split(out / "b97_strict__tiny_random_seed0.json")
    check_split(load_reactions(processed / "reactions_b97d3.csv"), s)
    tgt = json.loads(split.read_text())
    assert s["regime"] == "random" and s["target_split"]["name"] == "tiny_random_seed0"
    assert {"b97" + r[3:] for r in tgt["test"]} <= set(s["test"])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert mps.main(argv) == 1  # refuses to overwrite
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert mps.main([*argv, "--force"]) == 0
