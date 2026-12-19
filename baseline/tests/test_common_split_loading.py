import json

import pytest

from common import (
    RunDirExistsError,
    SplitLeakError,
    check_split,
    load_reactions,
    load_reactions_with_split,
    make_run_dir,
)


def _write_split(tmp_path, **kw):
    split = {"name": "t", "regime": "random", "seed": 0, "test_family": None,
             "train": [], "val": [], "test": []}
    split.update(kw)
    p = tmp_path / "split.json"
    p.write_text(json.dumps(split))
    return p


def test_fixture_split_loads_both_directions(tiny_data, tiny_split):
    df, split, summary = load_reactions_with_split(tiny_data, tiny_split)
    assert summary["n_rows"] == {"train": 160, "val": 20, "test": 20}
    per_rxn = df.groupby("reaction_id")["direction"].apply(set)
    assert (per_rxn == {"forward", "reverse"}).all()
    # Every row of a reaction carries the reaction's split.
    assert (df.groupby("reaction_id")["split"].nunique() == 1).all()
    assert summary["group_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_reaction_leak_raises(tmp_path, tiny_data):
    p = _write_split(tmp_path, train=["rxn000005", "rxn000006"], test=["rxn000006"])
    with pytest.raises(SplitLeakError, match="reaction_id"):
        load_reactions_with_split(tiny_data, p)


def test_reaction_leak_raises_even_when_ungrouped(tmp_path, tiny_data):
    p = _write_split(tmp_path, regime="random_ungrouped", train=["rxn000005"], val=["rxn000005"])
    with pytest.raises(SplitLeakError):
        load_reactions_with_split(tiny_data, p)


def test_group_leak_raises(tmp_path, tiny_data):
    # rxn000000 and rxn000001 share group_id 0 in the fixture.
    p = _write_split(tmp_path, train=["rxn000000"], test=["rxn000001"])
    with pytest.raises(SplitLeakError, match="groups"):
        load_reactions_with_split(tiny_data, p)


@pytest.mark.parametrize("regime", ["scaffold", "lofo"])
def test_group_leak_raises_other_regimes(tmp_path, tiny_data, regime):
    p = _write_split(tmp_path, regime=regime, train=["rxn000010"], val=["rxn000011"])
    with pytest.raises(SplitLeakError):
        load_reactions_with_split(tiny_data, p)


def test_group_overlap_allowed_and_counted_when_ungrouped(tmp_path, tiny_data):
    p = _write_split(tmp_path, regime="random_ungrouped",
                     train=["rxn000000", "rxn000010"], val=["rxn000011"], test=["rxn000001"])
    df, _, summary = load_reactions_with_split(tiny_data, p)
    assert summary["group_overlap"] == {"train_val": 1, "train_test": 1, "val_test": 0}
    assert len(df) == 8


def test_unknown_reaction_id(tmp_path, tiny_data):
    p = _write_split(tmp_path, train=["rxn999999"])
    with pytest.raises(ValueError, match="not in the reactions file"):
        load_reactions_with_split(tiny_data, p)


def test_unknown_regime(tmp_path, tiny_data):
    p = _write_split(tmp_path, regime="weird")
    with pytest.raises(ValueError, match="regime"):
        load_reactions_with_split(tiny_data, p)


def test_check_split_direct(tiny_data):
    df = load_reactions(tiny_data)
    split = {"name": "x", "regime": "random", "train": ["rxn000002"], "val": [], "test": ["rxn000003"]}
    s = check_split(df, split)
    assert s["n_reactions"] == {"train": 1, "val": 0, "test": 1}
    assert s["n_reactions_unassigned"] == 98


def test_run_dir_refuses_overwrite(tmp_path):
    d = make_run_dir(tmp_path, "run1")
    assert d.is_dir()
    with pytest.raises(RunDirExistsError):
        make_run_dir(tmp_path, "run1")
