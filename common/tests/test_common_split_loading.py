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


def test_new_run_dir_is_marked_running(tmp_path):
    """A run directory never exists without meta.json: it is created with a placeholder that names
    this process, so a batch started with --retry-failed sees a live run, not a meta-less one."""
    import json
    import os
    import socket

    from common import read_status, run_is_stale

    d = make_run_dir(tmp_path, "run1")
    meta = json.loads((d / "meta.json").read_text())
    assert read_status(d) == "running"
    assert meta["pid"] == os.getpid() and meta["hostname"] == socket.gethostname()
    assert not run_is_stale(meta)


def test_loto_regime_accepted(tmp_path, tiny_data):
    p = _write_split(tmp_path, regime="loto", test_family=None, test_type="T01",
                     test_type_key="x", train=["rxn000002"], test=["rxn000003"])
    df, split, _ = load_reactions_with_split(tiny_data, p)
    assert split["regime"] == "loto" and len(df) == 4


def test_reaction_type_columns_required(tmp_path, tiny_data):
    import pandas as pd

    df = pd.read_csv(tiny_data).drop(columns=["rxn_type"])
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="rxn_type"):
        load_reactions(bad)
    df = load_reactions(tiny_data)
    assert (df.groupby("reaction_id")["rxn_type"].nunique() == 1).all()


def test_start_meta_records_split_fields_and_process(tmp_path, tiny_data):
    import os
    import socket

    from common import start_meta

    p = _write_split(tmp_path, regime="loto", test_family=None, test_type="T03",
                     test_type_key="XX:b1f1")
    meta = start_meta(seed=0, split_path=p, split=json.loads(p.read_text()), data_path=tiny_data)
    assert (meta["test_family"], meta["test_type"], meta["test_type_key"]) == (None, "T03", "XX:b1f1")
    assert meta["split_regime"] == "loto"
    assert meta["pid"] == os.getpid() and meta["hostname"] == socket.gethostname()
    p = _write_split(tmp_path, regime="lofo", test_family="F")
    meta = start_meta(seed=0, split_path=p, split=json.loads(p.read_text()), data_path=tiny_data)
    assert (meta["test_family"], meta["test_type"], meta["test_type_key"]) == ("F", None, None)


def _dead_pid() -> int:
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_run_is_stale():
    import os
    import socket

    from common import utc_now, run_is_stale

    host = socket.gethostname()
    running = {"status": "running", "start_utc": utc_now()}
    assert run_is_stale({**running, "pid": _dead_pid(), "hostname": host})
    assert run_is_stale({**running, "pid": os.getpid(), "hostname": host + "-elsewhere"})
    assert not run_is_stale({**running, "pid": os.getpid(), "hostname": host})
    assert not run_is_stale(running)  # no PID or hostname recorded: may be live
    assert not run_is_stale({"status": "failed", "pid": _dead_pid(), "hostname": host})


def test_reused_pid_counts_as_gone():
    import os
    import socket

    from common import run_is_stale

    pytest.importorskip("psutil")
    # the PID now belongs to a process (this one) started after the run began
    meta = {"status": "running", "start_utc": "2000-01-01T00:00:00+00:00", "pid": os.getpid(),
            "hostname": socket.gethostname()}
    assert run_is_stale(meta)
