"""Tests for common/src/run_batch.py on the 100-reaction fixture (1 epoch)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "common" / "src"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _split_copies(tmp_path, tiny_split, seeds=(0, 1)):
    """Copies of the fixture split under new names and seeds."""
    base = json.loads(Path(tiny_split).read_text())
    d = tmp_path / "splits"
    d.mkdir()
    for k in seeds:
        (d / f"tiny_seed{k}.json").write_text(json.dumps(dict(base, name=f"tiny_seed{k}", seed=k)))
    return d


def _batch(runs, data, splits_glob, *extra):
    cmd = [sys.executable, str(SRC / "run_batch.py"), "--splits", splits_glob, "--data", str(data),
           "--runs-dir", str(runs), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    from conftest import FIXTURE_DATA, FIXTURE_SPLIT

    tmp = tmp_path_factory.mktemp("batch")
    splits = _split_copies(tmp, FIXTURE_SPLIT)
    runs = tmp / "runs"
    res = _batch(runs, FIXTURE_DATA, str(splits / "tiny_seed*.json"), "--config",
                 str(CONFIGS / "cgr_random.yaml"), "--epochs", "1", "--jobs", "2",
                 "--threads-per-job", "1")
    return tmp, splits, runs, res


def test_batch_runs_jobs_in_parallel(batch):
    _, _, runs, res = batch
    assert res.returncode == 0, res.stdout + res.stderr
    for k in (0, 1):
        run_dir = runs / f"cgr_random__tiny_seed{k}__seed{k}"
        meta = json.loads((run_dir / "meta.json").read_text())
        assert meta["status"] == "completed" and meta["seed"] == k
        assert meta["hardware"]["torch_threads"] == 1
    lines = (runs / "batch_log.tsv").read_text().splitlines()
    assert lines[0].split("\t") == ["end_utc", "run_name", "status", "test_mae_kcal_mol",
                                    "run_time_s", "exit_code"]
    rows = [line.split("\t") for line in lines[1:]]
    assert sorted(r[1] for r in rows) == ["cgr_random__tiny_seed0__seed0", "cgr_random__tiny_seed1__seed1"]
    assert all(r[2] == "completed" and float(r[3]) > 0 and r[5] == "0" for r in rows)
    assert len(list((runs / "batch_logs").glob("*.out"))) == 2


def test_completed_jobs_are_skipped(batch):
    from conftest import FIXTURE_DATA

    _, splits, runs, _ = batch
    before = (runs / "cgr_random__tiny_seed0__seed0" / "predictions.csv").read_bytes()
    res = _batch(runs, FIXTURE_DATA, str(splits / "tiny_seed*.json"), "--config",
                 str(CONFIGS / "cgr_random.yaml"), "--epochs", "1")
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.count("skip (completed)") == 2
    assert (runs / "cgr_random__tiny_seed0__seed0" / "predictions.csv").read_bytes() == before


def test_failed_dir_skipped_then_retried(tmp_path, tiny_data, tiny_split):
    splits = _split_copies(tmp_path, tiny_split, seeds=(0,))
    runs = tmp_path / "runs"
    failed = runs / "cgr_random__tiny_seed0__seed0"
    failed.mkdir(parents=True)
    (failed / "meta.json").write_text(json.dumps({"status": "failed", "error": "X"}))
    args = (str(splits / "*.json"), "--config", str(CONFIGS / "cgr_random.yaml"), "--epochs", "1")

    res = _batch(runs, tiny_data, *args)
    assert res.returncode == 1
    assert "skip (run directory exists, status failed" in res.stdout
    assert json.loads((failed / "meta.json").read_text())["status"] == "failed"

    res = _batch(runs, tiny_data, *args, "--retry-failed")
    assert res.returncode == 0, res.stdout + res.stderr
    kept = list(runs.glob("cgr_random__tiny_seed0__seed0__failed_*"))
    assert len(kept) == 1 and json.loads((kept[0] / "meta.json").read_text())["error"] == "X"
    assert json.loads((failed / "meta.json").read_text())["status"] == "completed"


def test_running_dir_is_never_touched(tmp_path, tiny_data, tiny_split):
    splits = _split_copies(tmp_path, tiny_split, seeds=(0,))
    runs = tmp_path / "runs"
    busy = runs / "cgr_random__tiny_seed0__seed0"
    busy.mkdir(parents=True)
    (busy / "meta.json").write_text(json.dumps({"status": "running"}))
    res = _batch(runs, tiny_data, str(splits / "*.json"), "--config", str(CONFIGS / "cgr_random.yaml"),
                 "--epochs", "1", "--retry-failed")
    assert res.returncode == 1
    assert not list(runs.glob("*__failed_*"))
    assert json.loads((busy / "meta.json").read_text())["status"] == "running"


def test_failing_job_gives_nonzero_exit(tmp_path, tiny_data, tiny_split):
    splits = _split_copies(tmp_path, tiny_split, seeds=(0,))
    runs = tmp_path / "runs"
    # the LOFO config refuses a random split: the job fails
    res = _batch(runs, tiny_data, str(splits / "*.json"), "--config", str(CONFIGS / "cgr_lofo.yaml"),
                 "--epochs", "1")
    assert res.returncode == 1
    row = (runs / "batch_log.tsv").read_text().splitlines()[1].split("\t")
    assert row[1] == "cgr_lofo__tiny_seed0__seed0" and row[2] == "failed" and row[5] != "0"


def test_mean_baseline_batch(tmp_path, tiny_data, tiny_split):
    splits = _split_copies(tmp_path, tiny_split)
    runs = tmp_path / "runs"
    res = _batch(runs, tiny_data, str(splits / "*.json"), "--mean-baseline", "--jobs", "2")
    assert res.returncode == 0, res.stdout + res.stderr
    for k in (0, 1):
        meta = json.loads((runs / f"mean__tiny_seed{k}" / "meta.json").read_text())
        assert meta["status"] == "completed"


def test_missing_glob_is_an_error(tmp_path, tiny_data):
    res = _batch(tmp_path / "runs", tiny_data, str(tmp_path / "none_*.json"), "--mean-baseline")
    assert res.returncode != 0 and "no split file matches" in res.stderr


def _running_dir(runs, name, **meta):
    d = runs / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"status": "running",
                                             "start_utc": "2026-01-01T00:00:00+00:00", **meta}))
    return d


def test_stale_running_dir_is_retried(tmp_path, tiny_data, tiny_split):
    """A 'running' directory whose process is gone (dead PID on this host, or another host) is
    handled like a failed run: skipped without --retry-failed, renamed and rerun with it."""
    import socket

    splits = _split_copies(tmp_path, tiny_split, seeds=(0, 1))
    runs = tmp_path / "runs"
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    _running_dir(runs, "mean__tiny_seed0", pid=proc.pid, hostname=socket.gethostname())
    _running_dir(runs, "mean__tiny_seed1", pid=1, hostname="another-machine")
    args = (str(splits / "*.json"), "--mean-baseline")

    res = _batch(runs, tiny_data, *args)
    assert res.returncode == 1
    assert res.stdout.count("running, but its process is gone; use --retry-failed") == 2
    assert not list(runs.glob("*__failed_*"))

    res = _batch(runs, tiny_data, *args, "--retry-failed")
    assert res.returncode == 0, res.stdout + res.stderr
    for k in (0, 1):
        kept = list(runs.glob(f"mean__tiny_seed{k}__failed_*"))
        assert len(kept) == 1 and json.loads((kept[0] / "meta.json").read_text())["status"] == "running"
        assert json.loads((runs / f"mean__tiny_seed{k}" / "meta.json").read_text())["status"] == "completed"


def test_live_running_dir_is_never_touched(tmp_path, tiny_data, tiny_split):
    import os
    import socket

    splits = _split_copies(tmp_path, tiny_split, seeds=(0,))
    runs = tmp_path / "runs"
    # this test process is alive and was started before the recorded start time
    busy = _running_dir(runs, "mean__tiny_seed0", pid=os.getpid(), hostname=socket.gethostname(),
                        start_utc="2999-01-01T00:00:00+00:00")
    res = _batch(runs, tiny_data, str(splits / "*.json"), "--mean-baseline", "--retry-failed")
    assert res.returncode == 1
    assert "status running)" in res.stdout
    assert not list(runs.glob("*__failed_*"))
    assert json.loads((busy / "meta.json").read_text())["status"] == "running"


def test_meta_records_pid_and_hostname(tmp_path, tiny_data, tiny_split):
    import socket

    splits = _split_copies(tmp_path, tiny_split, seeds=(0,))
    runs = tmp_path / "runs"
    res = _batch(runs, tiny_data, str(splits / "*.json"), "--mean-baseline")
    assert res.returncode == 0, res.stdout + res.stderr
    meta = json.loads((runs / "mean__tiny_seed0" / "meta.json").read_text())
    assert isinstance(meta["pid"], int) and meta["hostname"] == socket.gethostname()
