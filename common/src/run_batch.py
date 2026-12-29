"""Run a batch of training (or mean-baseline) jobs, N at a time, as separate processes.

Usage (from the repository root):

    python common/src/run_batch.py --config baseline/configs/cgr_lofo.yaml \
        --splits 'common/splits/lofo_*_seed*.json' --jobs 4 --threads-per-job 1
    python common/src/run_batch.py --mean-baseline --splits 'common/splits/*.json'

One job per split file (glob patterns are expanded here, so quote them). The model seed is
the split file's ``seed`` field (model seed = split seed). Run names are those train.py and
baseline_mean.py use by default: ``<config stem>__<split name>__seed<k>`` and
``mean__<split name>``.

Before a job starts, its run directory is inspected:
  * meta.json with status "completed": skipped;
  * any other existing run directory (status "failed", "running", no meta.json, ...):
    reported and skipped. With --retry-failed, a directory whose status is "failed", that
    has no meta.json, or that is a stale "running" directory is renamed to
    ``<name>__failed_<UTC timestamp>`` (kept, never deleted) and the job runs again.
  * "running" is stale when its process is gone: meta.json records the PID and hostname of
    the process that runs the job; the directory is stale when the hostname differs from this
    machine's, or when it matches and no process with that PID is alive (with psutil, a
    process started after the run began does not count). A "running" directory whose
    process is alive, or whose meta.json records no PID and hostname, is never touched.
    This lets a batch resume after the machine restarted. Because a run recorded on another
    host is taken to be dead, do not use --retry-failed while another machine is still working
    in the same runs directory.
Nothing is ever overwritten or deleted.

Each job runs as ``python train.py ... --torch-threads T`` with OMP_NUM_THREADS and
MKL_NUM_THREADS set to T. ``--trainer PATH`` runs another training script with the same
arguments instead of train.py (e.g. representations/src/train_fp.py). Console output of each job goes to
``<runs-dir>/batch_logs/<run name>__<UTC timestamp>.out``. One tab-separated line per finished
job (UTC end time, run name, status, test MAE in kcal/mol, run time in s, exit code) is
appended to ``<runs-dir>/batch_log.tsv``.

Exit status: 0 if every job completed or was already complete; 1 if any job failed or was
skipped because of an incomplete run directory; 2 on bad arguments.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, DEFAULT_RUNS_DIR, read_status, run_is_stale  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
LOG_HEADER = "end_utc\trun_name\tstatus\ttest_mae_kcal_mol\trun_time_s\texit_code\n"
POLL_S = 0.5


@dataclass
class Job:
    name: str
    split: Path
    seed: int | None
    cmd: list[str] = field(default_factory=list)


def utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def expand_splits(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise SystemExit(f"run_batch.py: no split file matches {pat!r}")
        files += [Path(h) for h in hits]
    seen, out = set(), []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            out.append(f)
    return out


def make_jobs(args) -> list[Job]:
    jobs = []
    for split_path in expand_splits(args.splits):
        split = json.loads(split_path.read_text())
        name, seed = split["name"], split.get("seed")
        if args.mean_baseline:
            run_name = f"mean__{name}"
            cmd = [sys.executable, str(SRC_DIR / "baseline_mean.py"), "--split", str(split_path),
                   "--data", str(args.data), "--runs-dir", str(args.runs_dir)]
        else:
            if seed is None:
                raise SystemExit(f"run_batch.py: {split_path} has no 'seed' field")
            run_name = f"{args.config.stem}__{name}__seed{int(seed)}"
            cmd = [sys.executable, str(args.trainer), "--config", str(args.config),
                   "--split", str(split_path), "--seed", str(int(seed)), "--data", str(args.data),
                   "--runs-dir", str(args.runs_dir), "--torch-threads", str(args.threads_per_job)]
            if args.epochs is not None:
                cmd += ["--epochs", str(args.epochs)]
        jobs.append(Job(run_name, split_path, seed, cmd))
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("run_batch.py: two split files give the same run name")
    return jobs


def test_mae(run_dir: Path) -> float | None:
    try:
        return float(json.loads((run_dir / "metrics.json").read_text())["test"]["all"]["mae"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_time(run_dir: Path) -> float | None:
    try:
        return json.loads((run_dir / "meta.json").read_text()).get("run_time_s")
    except (OSError, ValueError):
        return None


def append_log(path: Path, name: str, status: str, mae, seconds, code) -> None:
    new = not path.exists()
    with open(path, "a") as fh:
        if new:
            fh.write(LOG_HEADER)
        mae_s = "" if mae is None else f"{mae:.4f}"
        sec_s = "" if seconds is None else f"{seconds:.1f}"
        code_s = "" if code is None else str(code)
        fh.write(f"{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}\t{name}\t"
                 f"{status}\t{mae_s}\t{sec_s}\t{code_s}\n")


def read_meta(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


def dir_state(run_dir: Path) -> str | None:
    """Status from meta.json, with 'running' split into 'running' and 'stale'."""
    status = read_status(run_dir)
    if status == "running" and run_is_stale(read_meta(run_dir)):
        return "stale"
    return status


def triage(jobs: list[Job], runs_dir: Path, retry_failed: bool, say) -> tuple[list[Job], int, int]:
    """Return (jobs to run, number already completed, number skipped as incomplete)."""
    todo, n_done, n_incomplete = [], 0, 0
    for job in jobs:
        run_dir = runs_dir / job.name
        if not run_dir.exists():
            todo.append(job)
            continue
        status = dir_state(run_dir)
        label = {None: "no meta.json", "stale": "running, but its process is gone"}.get(status, status)
        if status == "completed":
            say(f"skip (completed): {job.name}")
            n_done += 1
        elif retry_failed and status in (None, "failed", "stale"):
            target = run_dir.with_name(f"{job.name}__failed_{utc_stamp()}")
            run_dir.rename(target)
            say(f"retry: moved {run_dir} ({label}) to {target.name}")
            todo.append(job)
        else:
            hint = ("" if status == "running" else "; use --retry-failed to keep it aside and rerun")
            say(f"skip (run directory exists, status {label}{hint}): {job.name}")
            n_incomplete += 1
    return todo, n_done, n_incomplete


def run_jobs(jobs: list[Job], args, say) -> dict[str, int]:
    runs_dir = Path(args.runs_dir)
    out_dir = runs_dir / "batch_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.batch_log) if args.batch_log else runs_dir / "batch_log.tsv"
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.threads_per_job)
    env["MKL_NUM_THREADS"] = str(args.threads_per_job)

    pending = list(jobs)
    running: list[tuple[Job, subprocess.Popen, object, float]] = []
    counts = {"completed": 0, "failed": 0}
    while pending or running:
        while pending and len(running) < args.jobs:
            job = pending.pop(0)
            fh = open(out_dir / f"{job.name}__{utc_stamp()}.out", "w")
            say(f"start: {job.name}")
            proc = subprocess.Popen(job.cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running.append((job, proc, fh, time.perf_counter()))
        time.sleep(POLL_S)
        still = []
        for job, proc, fh, t0 in running:
            code = proc.poll()
            if code is None:
                still.append((job, proc, fh, t0))
                continue
            fh.close()
            run_dir = runs_dir / job.name
            status = read_status(run_dir)
            ok = code == 0 and status == "completed"
            final = "completed" if ok else "failed"
            counts[final] += 1
            seconds = run_time(run_dir) or round(time.perf_counter() - t0, 1)
            mae = test_mae(run_dir) if ok else None
            append_log(log_path, job.name, final, mae, seconds, code)
            say(f"{final}: {job.name} (exit {code}, {seconds:.0f} s"
                + (f", test MAE {mae:.3f} kcal/mol)" if mae is not None else ")"))
        running = still
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run train.py or baseline_mean.py jobs in parallel")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--config", type=Path, help="train.py config (one job per split file)")
    what.add_argument("--mean-baseline", action="store_true", help="run baseline_mean.py instead")
    ap.add_argument("--splits", nargs="+", required=True, help="split files or glob patterns")
    ap.add_argument("--jobs", type=int, default=1, help="jobs at the same time (default 1)")
    ap.add_argument("--threads-per-job", type=int, default=1, help="torch threads per job (default 1)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--epochs", type=int, default=None, help="override chemprop.epochs (train.py only)")
    ap.add_argument("--trainer", type=Path, default=SRC_DIR / "train.py",
                    help="training script run for each job (default: train.py); it must accept "
                         "the arguments of train.py")
    ap.add_argument("--retry-failed", action="store_true",
                    help="rename failed, meta-less and stale running run dirs to "
                         "<name>__failed_<UTC> and rerun them; a running dir recorded on another "
                         "host counts as stale, so not while another machine uses this runs dir")
    ap.add_argument("--batch-log", type=Path, default=None, help="default: <runs-dir>/batch_log.tsv")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and their state only")
    args = ap.parse_args(argv)
    if args.jobs < 1 or args.threads_per_job < 1:
        ap.error("--jobs and --threads-per-job must be at least 1")
    if args.config is not None and not args.config.exists():
        ap.error(f"config {args.config} not found")
    if not args.trainer.is_file():
        ap.error(f"trainer {args.trainer} not found")

    def say(msg: str) -> None:
        print(f"[{_dt.datetime.now(_dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)

    jobs = make_jobs(args)
    if args.dry_run:
        for job in jobs:
            d = Path(args.runs_dir) / job.name
            status = dir_state(d) if d.exists() else "new"
            print(f"{job.name}\t{status or 'no meta.json'}")
        return 0
    todo, n_done, n_incomplete = triage(jobs, Path(args.runs_dir), args.retry_failed, say)
    say(f"{len(jobs)} jobs: {len(todo)} to run, {n_done} already completed, "
        f"{n_incomplete} skipped (incomplete run directory); {args.jobs} at a time, "
        f"{args.threads_per_job} thread(s) each")
    counts = run_jobs(todo, args, say) if todo else {"completed": 0, "failed": 0}
    say(f"done: {counts['completed']} completed, {counts['failed']} failed, "
        f"{n_done} already completed, {n_incomplete} skipped")
    return 1 if counts["failed"] or n_incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
