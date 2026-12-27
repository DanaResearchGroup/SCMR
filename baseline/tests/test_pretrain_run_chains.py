"""Tests of baseline/pretrain/run_chains.py: order, skipping, stopping, and one real tiny chain."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

BASELINE = Path(__file__).resolve().parents[1]
SCRIPT = BASELINE / "pretrain" / "run_chains.py"
sys.path.insert(0, str(BASELINE / "pretrain"))
import run_chains as rc  # noqa: E402

STRICT = ["pt_strict_b97d3", "pt_strict_wb97xd3", "pt_strict_cc"]


@pytest.fixture
def inputs(tmp_path, tiny_data, tiny_split):
    """Data and split directories built from the fixture (one table used at every level)."""
    data, splits, targets = tmp_path / "data", tmp_path / "splits", tmp_path / "targets"
    for d in (data, splits, targets):
        d.mkdir()
    df = pd.read_csv(tiny_data, dtype=str, keep_default_na=False)
    for name, shift in ((rc.CC_TABLE, 0.0), (rc.WB97_TABLE, 3.0), (rc.B97_TABLE, -7.0)):
        df.assign(barrier=(df["barrier"].astype(float) + shift).map("{:.6f}".format)).to_csv(data / name, index=False)
    base = json.loads(Path(tiny_split).read_text())
    for k in (0, 1):
        t = dict(base, name=f"tiny_seed{k}", seed=k)
        (targets / f"tiny_seed{k}.json").write_text(json.dumps(t))
        (splits / f"b97_strict__tiny_seed{k}.json").write_text(json.dumps(dict(t, name=f"b97_strict__tiny_seed{k}")))
    whole = dict(base, train=base["train"] + base["test"], test=[], seed=0)
    for name in ("b97_alldft", "wb97_alldft"):
        (splits / f"{name}.json").write_text(json.dumps(dict(whole, name=name)))
    return tmp_path


def argv(inputs, *extra, targets="tiny_seed*.json"):
    return ["--targets", str(inputs / "targets" / targets), "--data-dir", str(inputs / "data"),
            "--splits-dir", str(inputs / "splits"), "--runs-dir", str(inputs / "runs"), *extra]


def fake_run(runs, name, init_from=None, status="completed", checkpoint=True):
    """A run directory as train.py leaves it (as far as run_chains.py looks at it)."""
    d = runs / name
    (d / "checkpoints").mkdir(parents=True)
    meta = {"status": status, "checkpoint": {"path": "checkpoints/best.ckpt"}}
    if init_from is not None:
        up = rc.checkpoint_file(init_from, runs)
        meta["init_from"] = {"run_name": init_from, "checkpoint_sha256": rc.sha256_file(up) if up else None}
    (d / "meta.json").write_text(json.dumps(meta))
    if checkpoint:
        (d / "checkpoints" / "best.ckpt").write_text(name)
    return d


@pytest.fixture
def fake_jobs(monkeypatch):
    """Replace run_batch.run_jobs: record each job and make its run directory; names in ``fail`` fail."""
    calls, fail = [], set()

    def run_jobs(jobs, args, say):
        (job,) = jobs
        opts = dict(zip(job.cmd[2::2], job.cmd[3::2]))
        calls.append((job.name, opts, args.threads_per_job))
        ok = job.name not in fail
        init = Path(opts["--init-from"]).name if "--init-from" in opts else None
        fake_run(Path(args.runs_dir), job.name, init, "completed" if ok else "failed")
        return {"completed": int(ok), "failed": int(not ok)}

    monkeypatch.setattr(rc.rb, "run_jobs", run_jobs)
    return calls, fail


def names(calls):
    return [c[0] for c in calls]


def test_strict_chain_order_and_arguments(inputs, fake_jobs):
    calls, _ = fake_jobs
    assert rc.main(argv(inputs, "--variants", "strict", targets="tiny_seed1.json")) == 0
    assert names(calls) == [f"{s}__tiny_seed1__seed1" for s in STRICT]
    o1, o2, o3 = (c[1] for c in calls)
    assert [Path(o["--config"]).stem for o in (o1, o2, o3)] == ["pt_stage1", "pt_finetune", "pt_finetune"]
    assert [Path(o["--data"]).name for o in (o1, o2, o3)] == [rc.B97_TABLE, rc.WB97_TABLE, rc.CC_TABLE]
    assert [Path(o["--split"]).name for o in (o1, o2, o3)] == [
        "b97_strict__tiny_seed1.json", "tiny_seed1.json", "tiny_seed1.json"]
    assert "--init-from" not in o1
    assert Path(o2["--init-from"]).name == names(calls)[0] and Path(o3["--init-from"]).name == names(calls)[1]
    assert {o["--seed"] for o in (o1, o2, o3)} == {"1"}


def test_alldft_shared_stages_run_first(inputs, fake_jobs):
    calls, _ = fake_jobs
    assert rc.main(argv(inputs, "--variants", "strict", "alldft", "--jobs", "4", "--threads-shared", "3")) == 0
    assert names(calls)[:2] == [rc.SHARED_B97, rc.SHARED_WB97]
    assert [c[2] for c in calls[:2]] == [3, 3] and {c[2] for c in calls[2:]} == {1}
    assert len(calls) == 2 + 2 * 3 + 2
    by_name = {c[0]: c[1] for c in calls}
    assert by_name[rc.SHARED_B97]["--split"].endswith("b97_alldft.json")
    assert Path(by_name[rc.SHARED_WB97]["--init-from"]).name == rc.SHARED_B97
    for k in (0, 1):
        o = by_name[f"pt_alldft_cc__tiny_seed{k}__seed{k}"]
        assert Path(o["--init-from"]).name == rc.SHARED_WB97 and Path(o["--config"]).stem == "pt_finetune"
        order = [names(calls).index(f"{s}__tiny_seed{k}__seed{k}") for s in STRICT]
        assert order == sorted(order)


def test_failed_shared_stage_blocks_alldft_but_not_strict(inputs, fake_jobs, capsys):
    calls, fail = fake_jobs
    fail.add(rc.SHARED_B97)
    assert rc.main(argv(inputs, "--variants", "strict", "alldft")) == 1
    assert rc.SHARED_WB97 not in names(calls) and not any("alldft_cc" in n for n in names(calls))
    assert sum(n.startswith("pt_strict_cc__") for n in names(calls)) == 2
    assert "2 alldft chain(s) not started" in capsys.readouterr().out


def test_completed_stages_are_skipped(inputs, fake_jobs, capsys):
    calls, _ = fake_jobs
    fake_run(inputs / "runs", "pt_strict_b97d3__tiny_seed0__seed0")
    args = argv(inputs, "--variants", "strict", targets="tiny_seed0.json")
    assert rc.main(args) == 0
    assert names(calls) == [f"{s}__tiny_seed0__seed0" for s in STRICT[1:]]
    calls.clear()
    assert rc.main(args) == 0
    assert calls == [] and capsys.readouterr().out.count("skip (completed)") == 4


def test_failed_stage_stops_its_chain_only_and_can_be_retried(inputs, fake_jobs):
    calls, fail = fake_jobs
    bad = "pt_strict_wb97xd3__tiny_seed0__seed0"
    fail.add(bad)
    args = argv(inputs, "--variants", "strict")
    assert rc.main(args) == 1
    assert "pt_strict_cc__tiny_seed0__seed0" not in names(calls)
    assert "pt_strict_cc__tiny_seed1__seed1" in names(calls)
    calls.clear(), fail.clear()
    assert rc.main(args) == 1 and calls == []  # a failed directory needs --retry-failed
    assert rc.main([*args, "--retry-failed"]) == 0
    assert names(calls) == [bad, "pt_strict_cc__tiny_seed0__seed0"]
    assert len(list((inputs / "runs").glob(f"{bad}__failed_*"))) == 1


def test_missing_checkpoint_stops_the_chain(inputs, fake_jobs, capsys):
    calls, _ = fake_jobs
    runs = inputs / "runs"
    up = fake_run(runs, "pt_strict_b97d3__tiny_seed0__seed0", checkpoint=False)
    before = sorted(p.name for p in runs.iterdir())
    args = argv(inputs, "--variants", "strict", "--retry-failed", targets="tiny_seed0.json")
    assert rc.main(args) == 1
    out = capsys.readouterr().out
    assert calls == [] and "checkpoint file is gone" in out and str(up) in out
    assert [n for n in sorted(p.name for p in runs.iterdir()) if n != "batch_log.tsv"] == before


def test_missing_checkpoints_of_a_finished_chain_do_not_matter(inputs, fake_jobs):
    calls, _ = fake_jobs
    args = argv(inputs, "--variants", "strict", targets="tiny_seed0.json")
    assert rc.main(args) == 0
    calls.clear()
    for ckpt in (inputs / "runs").glob("*/checkpoints/*.ckpt"):
        ckpt.unlink()
    assert rc.main(args) == 0 and calls == []


def test_inconsistent_chains_are_stopped(inputs, fake_jobs, capsys):
    calls, _ = fake_jobs
    runs = inputs / "runs"
    args = argv(inputs, "--variants", "strict", targets="tiny_seed0.json")
    assert rc.main(args) == 0
    calls.clear()
    first = runs / "pt_strict_b97d3__tiny_seed0__seed0"
    (first / "checkpoints" / "best.ckpt").write_text("another model")
    assert rc.main(args) == 1 and calls == []
    assert "another checkpoint" in capsys.readouterr().out
    first.rename(runs / "aside")
    assert rc.main(args) == 1 and calls == []
    assert "is completed but the earlier stage" in capsys.readouterr().out


def test_stage3_default_lr(inputs, fake_jobs, capsys):
    calls, _ = fake_jobs
    args = argv(inputs, "--stage3-default-lr", targets="tiny_seed0.json")
    assert rc.main(args) == 1 and calls == []
    assert "not completed (state: new)" in capsys.readouterr().out
    fake_run(inputs / "runs", "pt_strict_wb97xd3__tiny_seed0__seed0")
    assert rc.main(args) == 0
    ((name, opts, _),) = calls
    assert name == "pt_strict_cc_fulllr__tiny_seed0__seed0" and Path(opts["--config"]).stem == "pt_stage1"
    assert Path(opts["--init-from"]).name == "pt_strict_wb97xd3__tiny_seed0__seed0"


def test_dry_run_lists_states_and_runs_nothing(inputs, fake_jobs, capsys):
    calls, _ = fake_jobs
    fake_run(inputs / "runs", "pt_strict_b97d3__tiny_seed0__seed0", checkpoint=False)
    assert rc.main(argv(inputs, "--variants", "strict", "--dry-run", targets="tiny_seed0.json")) == 0
    lines = [x.split("\t") for x in capsys.readouterr().out.splitlines() if not x.startswith("#")]
    assert [x[1] for x in lines] == ["completed", "new", "new"]
    assert lines[0][2] == "checkpoint file missing" and "checkpoint file is gone" in lines[1][2]
    assert calls == []


def test_missing_input_files_are_an_error(inputs, fake_jobs):
    (inputs / "splits" / "b97_strict__tiny_seed0.json").unlink()
    with pytest.raises(SystemExit) as exc:
        rc.main(argv(inputs, "--variants", "strict", targets="tiny_seed0.json"))
    assert exc.value.code == 2


def test_real_chain_end_to_end(inputs):
    """All stages of both variants with real training on the fixture (2 epochs each)."""
    cmd = [sys.executable, str(SCRIPT), *argv(inputs, "--variants", "strict", "alldft", "--epochs", "2",
                                             "--threads-shared", "1", "--jobs", "2", targets="tiny_seed0.json")]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stdout + res.stderr
    runs = inputs / "runs"
    chain = [f"{s}__tiny_seed0__seed0" for s in STRICT]
    links = {chain[0]: None, chain[1]: chain[0], chain[2]: chain[1], rc.SHARED_B97: None,
             rc.SHARED_WB97: rc.SHARED_B97, "pt_alldft_cc__tiny_seed0__seed0": rc.SHARED_WB97}
    for name, up in links.items():
        meta = json.loads((runs / name / "meta.json").read_text())
        assert meta["status"] == "completed" and (meta.get("init_from") or {}).get("run_name") == up
        if up:
            assert meta["init_from"]["checkpoint_sha256"] == rc.sha256_file(rc.checkpoint_file(up, runs))
    pred = pd.read_csv(runs / chain[2] / "predictions.csv")
    assert set(pred["split"]) == {"val", "test"} and pred["predicted"].notna().all()
    assert set(pd.read_csv(runs / rc.SHARED_B97 / "predictions.csv")["split"]) == {"val"}  # no test rows
    log = [x.split("\t") for x in (runs / "batch_log.tsv").read_text().splitlines()]
    assert log[0][1] == "run_name" and sorted(x[1] for x in log[1:]) == sorted(links)
    assert len(list((runs / "batch_logs").glob("*.out"))) == 6
