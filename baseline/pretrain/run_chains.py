"""Run the pretraining chains, N target splits at a time, resumable.

Usage (from the repository root):

    python baseline/pretrain/run_chains.py --variants strict alldft \
        --targets 'common/splits/scaffold_seed*.json' --jobs 4 --threads-per-job 1
    python baseline/pretrain/run_chains.py --stage3-default-lr \
        --targets common/splits/scaffold_seed0.json common/splits/scaffold_seed1.json --jobs 2

A chain is a list of train.py runs (stages) for one target split; each stage starts from the best
checkpoint of the one before (train.py --init-from). Stages of a chain run one after the other;
chains run side by side. The seed of every stage is the target split's ``seed``. Run names:

  strict      pt_strict_b97d3__<target>__seed<k>    config pt_stage1, split b97_strict__<target>.json
              pt_strict_wb97xd3__<target>__seed<k>  config pt_finetune, the target split
              pt_strict_cc__<target>__seed<k>       config pt_finetune, the target split
  alldft      pt_alldft_b97d3__seed0, pt_alldft_wb97xd3__seed0: shared by all targets, run first, one
              after the other, with --threads-shared threads, before any parallel job
              pt_alldft_cc__<target>__seed<k>       config pt_finetune, the target split
  --stage3-default-lr
              pt_strict_cc_fulllr__<target>__seed<k>  config pt_stage1, from the existing strict stage 2

Existing run directories are handled as in common/src/run_batch.py, whose functions are used: a
completed stage is skipped; a failed, stale or meta-less directory stops the chain unless
--retry-failed is given (then it is renamed to ``<name>__failed_<UTC>`` and the stage runs again); a
live "running" directory is never touched. A chain also stops, with a message and without changing
anything, when
  * the stage it has to start from is completed but its checkpoint file is gone (checkpoints are not
    in git);
  * a stage still has to run although a later stage of the chain is already completed;
  * a completed stage was started from another checkpoint than the one now in the stage before it.
When a stage fails, the rest of its chain is not run.

Logs as in run_batch.py: one line per finished stage in ``<runs-dir>/batch_log.tsv``, console output in
``<runs-dir>/batch_logs/``. Exit status: 0 if every stage completed or was already complete, 1 if any
chain failed or was stopped, 2 on bad arguments.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "common" / "src"))
import run_batch as rb  # noqa: E402
from common import repo_rel, sha256_file  # noqa: E402

HERE = REPO / "baseline" / "pretrain"
CONFIGS = HERE / "configs"
B97_TABLE, WB97_TABLE, CC_TABLE = "reactions_b97d3.csv", "reactions_wb97xd3.csv", "reactions.csv"
VARIANTS = ("strict", "alldft")
SHARED_B97, SHARED_WB97 = "pt_alldft_b97d3__seed0", "pt_alldft_wb97xd3__seed0"


@dataclass
class Stage:
    name: str
    config: str               # stem in baseline/pretrain/configs/
    table: str                # file in --data-dir
    split: Path
    seed: int
    init_from: str | None     # run name in --runs-dir


@dataclass
class Chain:
    name: str
    stages: list[Stage]
    threads: int


# --------------------------------------------------------------------------------------------
# Chains
# --------------------------------------------------------------------------------------------
def strict_name(level: str, target: str, seed: int) -> str:
    return f"pt_strict_{level}__{target}__seed{seed}"


def shared_chain(splits_dir: Path, threads: int) -> Chain:
    return Chain("alldft, shared stages", [
        Stage(SHARED_B97, "pt_stage1", B97_TABLE, splits_dir / "b97_alldft.json", 0, None),
        Stage(SHARED_WB97, "pt_finetune", WB97_TABLE, splits_dir / "wb97_alldft.json", 0, SHARED_B97),
    ], threads)


def target_chain(kind: str, target_path: Path, splits_dir: Path, threads: int) -> Chain:
    """kind: strict, alldft or fulllr."""
    target = json.loads(target_path.read_text())
    t = target["name"]
    if target.get("seed") is None:
        raise SystemExit(f"run_chains.py: {target_path} has no 'seed' field")
    k = int(target["seed"])
    s1, s2 = strict_name("b97d3", t, k), strict_name("wb97xd3", t, k)
    if kind == "strict":
        stages = [Stage(s1, "pt_stage1", B97_TABLE, splits_dir / f"b97_strict__{t}.json", k, None),
                  Stage(s2, "pt_finetune", WB97_TABLE, target_path, k, s1),
                  Stage(strict_name("cc", t, k), "pt_finetune", CC_TABLE, target_path, k, s2)]
    elif kind == "alldft":
        stages = [Stage(f"pt_alldft_cc__{t}__seed{k}", "pt_finetune", CC_TABLE, target_path, k, SHARED_WB97)]
    elif kind == "fulllr":
        stages = [Stage(strict_name("cc_fulllr", t, k), "pt_stage1", CC_TABLE, target_path, k, s2)]
    else:
        raise ValueError(kind)
    return Chain(f"{kind} {t}", stages, threads)


def stage_job(stage: Stage, args, threads: int) -> rb.Job:
    cmd = [sys.executable, str(rb.SRC_DIR / "train.py"), "--config", str(CONFIGS / f"{stage.config}.yaml"),
           "--split", str(stage.split), "--seed", str(stage.seed),
           "--data", str(args.data_dir / stage.table), "--runs-dir", str(args.runs_dir),
           "--run-name", stage.name, "--torch-threads", str(threads)]
    if stage.init_from is not None:
        cmd += ["--init-from", str(args.runs_dir / stage.init_from)]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    return rb.Job(stage.name, stage.split, stage.seed, cmd)


# --------------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------------
def stage_state(name: str, runs_dir: Path) -> str:
    """new, completed, failed, running, stale, unknown or 'no meta.json'."""
    run_dir = runs_dir / name
    return (rb.dir_state(run_dir) or "no meta.json") if run_dir.exists() else "new"


def checkpoint_file(name: str, runs_dir: Path) -> Path | None:
    """Checkpoint of a completed run, or None when meta.json names none or the file is gone."""
    rel = (rb.read_meta(runs_dir / name).get("checkpoint") or {}).get("path")
    path = runs_dir / name / rel if rel else None
    return path if path is not None and path.is_file() else None


def upstream_problem(stage: Stage, runs_dir: Path) -> str | None:
    """Why ``stage`` cannot start from its upstream run now (None = it can)."""
    if stage.init_from is None:
        return None
    up_dir = runs_dir / stage.init_from
    state = stage_state(stage.init_from, runs_dir)
    if state != "completed":
        return f"{stage.name} starts from {repo_rel(up_dir)}, which is not completed (state: {state})"
    if checkpoint_file(stage.init_from, runs_dir) is None:
        return (f"{stage.name} starts from {repo_rel(up_dir)}, which is completed but its checkpoint "
                "file is gone (checkpoints are not in git); nothing was deleted or rerun. Restore the "
                "file, or move that directory (and later stages of the chain) aside to train it again")
    return None


def chain_problem(chain: Chain, runs_dir: Path) -> str | None:
    """Inconsistencies among the existing runs of a chain (None = none found)."""
    pending = None
    for stage in chain.stages:
        if stage_state(stage.name, runs_dir) != "completed":
            pending = pending or stage.name
            continue
        if pending is not None:
            return (f"{stage.name} is completed but the earlier stage {pending} is not; move the later "
                    "run directory aside to run the chain again")
        used = (rb.read_meta(runs_dir / stage.name).get("init_from") or {}).get("checkpoint_sha256")
        ckpt = checkpoint_file(stage.init_from, runs_dir) if stage.init_from else None
        if used and ckpt is not None and sha256_file(ckpt) != used:
            return (f"{stage.name} was started from another checkpoint than the one now in "
                    f"{repo_rel(runs_dir / stage.init_from)}")
    return None


# --------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------
def run_chain(chain: Chain, args, say, stop: threading.Event) -> dict[str, int | bool]:
    """Run the stages in order. Returns counts of stages and ``ok`` for the chain."""
    out = {"completed": 0, "skipped": 0, "ok": False}
    runs_dir = args.runs_dir
    problem = chain_problem(chain, runs_dir)
    if problem:
        say(f"STOP chain [{chain.name}]: {problem}")
        return out
    for stage in chain.stages:
        if stop.is_set():
            return out
        if stage_state(stage.name, runs_dir) == "completed":
            say(f"skip (completed): {stage.name}")
            out["skipped"] += 1
            continue
        problem = upstream_problem(stage, runs_dir)
        if problem:
            say(f"STOP chain [{chain.name}]: {problem}")
            return out
        todo, _, _ = rb.triage([stage_job(stage, args, chain.threads)], runs_dir, args.retry_failed, say)
        if not todo:
            say(f"STOP chain [{chain.name}]: run directory of {stage.name} is not usable")
            return out
        batch = SimpleNamespace(runs_dir=runs_dir, batch_log=None, jobs=1, threads_per_job=chain.threads)
        if rb.run_jobs(todo, batch, say)["failed"]:
            say(f"STOP chain [{chain.name}]: stage {stage.name} failed")
            return out
        out["completed"] += 1
    out["ok"] = True
    return out


def run_all(shared: Chain | None, chains: list[Chain], args, say) -> int:
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    log = args.runs_dir / "batch_log.tsv"
    if not log.exists():  # written here once, so that parallel chains do not race for the header
        log.write_text(rb.LOG_HEADER)
    stop = threading.Event()
    results: list[tuple[Chain, dict]] = []
    if shared is not None:
        results.append((shared, run_chain(shared, args, say, stop)))
        if not results[0][1]["ok"]:
            blocked = [c for c in chains if c.stages[0].init_from == SHARED_WB97]
            chains = [c for c in chains if c not in blocked]
            results += [(c, {"completed": 0, "skipped": 0, "ok": False}) for c in blocked]
            say(f"{len(blocked)} alldft chain(s) not started: the shared stages are not complete")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [(c, pool.submit(run_chain, c, args, say, stop)) for c in chains]
        try:
            results += [(c, f.result()) for c, f in futures]
        except BaseException:
            stop.set()  # running stages end on their own (Ctrl-C reaches them too); no new stage starts
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    n_bad = sum(not r["ok"] for _, r in results)
    say(f"done: {len(results)} chains, {len(results) - n_bad} complete, {n_bad} failed or stopped; "
        f"{sum(r['completed'] for _, r in results)} stages run, "
        f"{sum(r['skipped'] for _, r in results)} already completed")
    return 1 if n_bad else 0


def dry_run(chains: list[Chain], args) -> None:
    """One line per stage: run name, state, and whether a needed checkpoint is there."""
    for chain in chains:
        problem = chain_problem(chain, args.runs_dir)
        names = {s.name for s in chain.stages}
        print(f"# {chain.name} ({chain.threads} thread(s))" + (f"  PROBLEM: {problem}" if problem else ""))
        for stage in chain.stages:
            state = stage_state(stage.name, args.runs_dir)
            note = ""
            if state == "completed" and checkpoint_file(stage.name, args.runs_dir) is None:
                note = "checkpoint file missing"
            elif state != "completed" and stage.init_from is not None:
                pending = stage_state(stage.init_from, args.runs_dir) != "completed"
                in_plan = stage.init_from in names or stage.init_from == SHARED_WB97
                if not (pending and in_plan):
                    note = upstream_problem(stage, args.runs_dir) or ""
            print(f"{stage.name}\t{state}" + (f"\t{note}" if note else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the DFT pretraining chains")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--variants", nargs="+", choices=VARIANTS, help="chains to run")
    what.add_argument("--stage3-default-lr", action="store_true",
                      help="only an extra stage 3 of the strict variant with the default learning rates")
    ap.add_argument("--targets", nargs="+", required=True, help="target split files or glob patterns")
    ap.add_argument("--jobs", type=int, default=1, help="chains at the same time (default 1)")
    ap.add_argument("--threads-per-job", type=int, default=1, help="torch threads per chain (default 1)")
    ap.add_argument("--threads-shared", type=int, default=4,
                    help="torch threads of the two shared alldft stages (default 4)")
    ap.add_argument("--data-dir", type=Path, default=REPO / "common" / "data" / "processed")
    ap.add_argument("--splits-dir", type=Path, default=HERE / "splits", help="B97-D3 and alldft splits")
    ap.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    ap.add_argument("--epochs", type=int, default=None, help="override chemprop.epochs (tests only)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="rename failed, meta-less and stale running run dirs to "
                         "<name>__failed_<UTC> and rerun them; a running dir recorded on another "
                         "host counts as stale, so not while another machine uses this runs dir")
    ap.add_argument("--dry-run", action="store_true", help="list every stage and its state only")
    args = ap.parse_args(argv)
    if min(args.jobs, args.threads_per_job, args.threads_shared) < 1:
        ap.error("--jobs, --threads-per-job and --threads-shared must be at least 1")

    lock = threading.Lock()

    def say(msg: str) -> None:
        with lock:
            print(f"[{_dt.datetime.now(_dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)

    targets = rb.expand_splits(args.targets)
    kinds = ["fulllr"] if args.stage3_default_lr else list(dict.fromkeys(args.variants))
    shared = shared_chain(args.splits_dir, args.threads_shared) if "alldft" in kinds else None
    chains = [target_chain(k, t, args.splits_dir, args.threads_per_job) for k in kinds for t in targets]
    every = ([shared] if shared else []) + chains
    names = [s.name for c in every for s in c.stages]
    if len(set(names)) != len(names):
        raise SystemExit("run_chains.py: two target splits give the same run name")
    inputs = {s.split for c in every for s in c.stages} | {args.data_dir / s.table for c in every for s in c.stages}
    missing = sorted(str(p) for p in inputs if not p.is_file())
    if missing:
        ap.error(f"input files not found (run prepare_dft.py and make_pretrain_splits.py first): {', '.join(missing)}")
    if args.dry_run:
        dry_run(every, args)
        return 0
    say(f"{len(every)} chains, {len(names)} stages; {args.jobs} chains at a time, "
        f"{args.threads_per_job} thread(s) each")
    return run_all(shared, chains, args, say)


if __name__ == "__main__":
    raise SystemExit(main())
