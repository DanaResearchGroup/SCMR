"""Shared helpers for the SCMR experiments: metrics, data and split loading, run metadata, run dirs.

All energies are in kcal/mol.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "common"
DEFAULT_DATA = COMMON_DIR / "data" / "processed" / "reactions.csv"
# Runs go to the baseline experiment unless --runs-dir is given; other experiments pass their own.
DEFAULT_RUNS_DIR = REPO_ROOT / "baseline" / "runs"

# Gas constant in kcal/(mol K).
R_KCAL = 1.987204e-3

REACTION_COLUMNS = [
    "row_id",
    "reaction_id",
    "group_id",
    "direction",
    "family",
    "rxn_type",
    "rxn_type_key",
    "rxn_change_key",
    "rxn_smiles",
    "barrier",
    "dh",
]
SPLIT_PARTS = ("train", "val", "test")
REGIMES = ("random", "random_ungrouped", "scaffold", "lofo", "loto")
METRIC_KEYS = (
    "n",
    "mae",
    "rmse",
    "within_1",
    "within_2",
    "within_5",
    "rate_factor_300K",
    "rate_factor_1000K",
)


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def rate_factor(mae: float, temperature: float) -> float:
    """Multiplicative rate-constant error implied by a barrier error: exp(MAE / (R T))."""
    return float(np.exp(mae / (R_KCAL * temperature)))


def compute_metrics(y_true, y_pred) -> dict[str, Any]:
    """Regression metrics for barrier predictions (kcal/mol).

    Returns n, MAE, RMSE, the fraction of rows with |error| <= 1, 2, 5 kcal/mol, and the rate
    factor exp(MAE/(R T)) at 300 K and 1000 K. With n == 0 every value except n is None.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    n = int(y_true.size)
    if n == 0:
        return {k: (0 if k == "n" else None) for k in METRIC_KEYS}
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        raise ValueError("non-finite values in y_true or y_pred")
    err = np.abs(y_pred - y_true)
    mae = float(err.mean())
    return {
        "n": n,
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "within_1": float(np.mean(err <= 1.0)),
        "within_2": float(np.mean(err <= 2.0)),
        "within_5": float(np.mean(err <= 5.0)),
        "rate_factor_300K": rate_factor(mae, 300.0),
        "rate_factor_1000K": rate_factor(mae, 1000.0),
    }


# --------------------------------------------------------------------------------------------
# Data and splits
# --------------------------------------------------------------------------------------------
class SplitLeakError(AssertionError):
    """A reaction or a duplicate group appears in more than one of train/val/test."""


def load_reactions(path: str | Path) -> pd.DataFrame:
    """Read the processed reactions CSV and check its schema."""
    df = pd.read_csv(
        path,
        dtype={"row_id": str, "reaction_id": str, "direction": str, "family": str,
               "rxn_type": str, "rxn_type_key": str, "rxn_change_key": str},
        keep_default_na=False,
        na_values=[""],
    )
    missing = [c for c in REACTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["row_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated row_id values")
    bad_dir = set(df["direction"]) - {"forward", "reverse"}
    if bad_dir:
        raise ValueError(f"{path}: unexpected direction values {sorted(bad_dir)}")
    df["group_id"] = df["group_id"].astype(int)
    df["barrier"] = df["barrier"].astype(float)
    df["dh"] = df["dh"].astype(float)
    if df["barrier"].isna().any():
        raise ValueError(f"{path}: missing barrier values")
    for col in ("family", "rxn_type", "rxn_type_key", "rxn_change_key"):
        if df[col].isna().any():
            raise ValueError(f"{path}: missing values in '{col}'")
    # Both directions of one reaction must share group, family and reaction type.
    per_rxn = df.groupby("reaction_id").agg(g=("group_id", "nunique"), f=("family", "nunique"),
                                            t=("rxn_type", "nunique"))
    if (per_rxn[["g", "f", "t"]] > 1).any().any():
        raise ValueError(f"{path}: a reaction_id maps to more than one group_id, family or rxn_type")
    return df


def load_split(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        split = json.load(fh)
    for key in ("name", "regime", *SPLIT_PARTS):
        if key not in split:
            raise ValueError(f"{path}: split file lacks key '{key}'")
    if split["regime"] not in REGIMES:
        raise ValueError(f"{path}: unknown regime '{split['regime']}' (expected one of {REGIMES})")
    return split


def check_split(df: pd.DataFrame, split: dict[str, Any]) -> dict[str, Any]:
    """Check a split against the reactions table; raise SplitLeakError on leakage.

    No reaction_id may appear in more than one part. No group_id may appear in more than one part,
    except for the regime ``random_ungrouped``, where group overlap is allowed and only counted.
    Returns a summary dict that is stored in the run metadata.
    """
    parts = {p: list(map(str, split[p])) for p in SPLIT_PARTS}
    for p, ids in parts.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"split '{split['name']}': duplicated reaction_id within '{p}'")
    sets = {p: set(ids) for p, ids in parts.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise SplitLeakError(
                f"split '{split['name']}': {len(overlap)} reaction_id(s) in both {a} and {b}, "
                f"e.g. {sorted(overlap)[:5]}"
            )
    known = set(df["reaction_id"])
    unknown = set().union(*sets.values()) - known
    if unknown:
        raise ValueError(
            f"split '{split['name']}': {len(unknown)} reaction_id(s) not in the reactions file, "
            f"e.g. {sorted(unknown)[:5]}"
        )

    rxn_group = df.drop_duplicates("reaction_id").set_index("reaction_id")["group_id"]
    groups = {p: set(rxn_group.loc[list(sets[p])]) if sets[p] else set() for p in SPLIT_PARTS}
    group_overlap = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        group_overlap[f"{a}_{b}"] = len(groups[a] & groups[b])
    n_overlap = sum(group_overlap.values())
    if n_overlap and split["regime"] != "random_ungrouped":
        raise SplitLeakError(
            f"split '{split['name']}' (regime {split['regime']}): duplicate groups straddle parts "
            f"{group_overlap}"
        )
    return {
        "n_reactions": {p: len(sets[p]) for p in SPLIT_PARTS},
        "n_reactions_unassigned": len(known - set().union(*sets.values())),
        "group_overlap": group_overlap,
    }


def load_reactions_with_split(
    data_path: str | Path, split_path: str | Path
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load reactions and a split; return rows that belong to the split with a ``split`` column.

    Both directions of a reaction follow its reaction_id. Rows of reactions not named in the
    split are dropped. Returns (rows, split dict, split check summary).
    """
    df = load_reactions(data_path)
    split = load_split(split_path)
    summary = check_split(df, split)
    part_of = {}
    for p in SPLIT_PARTS:
        for rid in split[p]:
            part_of[str(rid)] = p
    df = df[df["reaction_id"].isin(part_of)].copy()
    df["split"] = df["reaction_id"].map(part_of)
    summary["n_rows"] = {p: int((df["split"] == p).sum()) for p in SPLIT_PARTS}
    return df.reset_index(drop=True), split, summary


# --------------------------------------------------------------------------------------------
# Run directories and metadata
# --------------------------------------------------------------------------------------------
class RunDirExistsError(FileExistsError):
    pass


def make_run_dir(runs_dir: str | Path, name: str) -> Path:
    """Create ``runs_dir/name``; refuse if it already exists (never overwrite a run)."""
    run_dir = Path(runs_dir) / name
    if run_dir.exists():
        raise RunDirExistsError(
            f"run directory already exists, refusing to overwrite: {run_dir}\n"
            "Delete it yourself or choose another --run-name/--runs-dir."
        )
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    # Placeholder until the caller writes the full meta.json (which takes a few seconds in train.py:
    # imports, git, file hashes). Without it a second batch started with --retry-failed in that
    # interval would see a directory without meta.json and move the live run aside.
    write_json(run_dir / "meta.json", {"status": "running", "start_utc": utc_now(),
                                       "pid": os.getpid(), "hostname": socket.gethostname()})
    return run_dir


def exit_if_run_dir_exists(runs_dir: str | Path, name: str) -> Path:
    """CLI wrapper around make_run_dir: print the error and exit with status 2."""
    try:
        return make_run_dir(runs_dir, name)
    except RunDirExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


def repo_rel(path: str | Path | None) -> str | None:
    """Path as a string relative to the repository root when it lies inside the repository,
    otherwise absolute. Keeps committed run folders free of machine-specific paths."""
    if path is None:
        return None
    p = Path(path).expanduser()
    absolute = (p if p.is_absolute() else Path.cwd() / p).resolve()
    try:
        return absolute.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(absolute)


def portable_argv(argv: list[str]) -> list[str]:
    """sys.argv with every argument that names an existing file or directory inside the
    repository (or the script itself) made relative to the repository root."""
    out = []
    for i, arg in enumerate(argv):
        is_path = arg and not arg.startswith("-") and (i == 0 or os.path.exists(arg))
        out.append(repo_rel(arg) if is_path else arg)
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def git_info() -> dict[str, Any]:
    """Commit hash and dirty flag of the repository (read-only git calls)."""

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    # Tracked files only, and not the files that runs and analysis themselves write.
    status = _git(
        "status", "--porcelain", "--untracked-files=no", "--", ".",
        ":(exclude)baseline/runs", ":(exclude)baseline/results", ":(exclude)baseline/LOG.md",
        ":(exclude)baseline/pretrain/runs", ":(exclude)baseline/pretrain/results",
        ":(exclude)representations/runs", ":(exclude)representations/results",
        ":(exclude)representations/LOG.md",
        ":(exclude)geometry/runs", ":(exclude)geometry/results", ":(exclude)geometry/LOG.md",
    )
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            ).stdout.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def package_versions() -> dict[str, str | None]:
    from importlib import metadata

    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("chemprop", "rdkit", "torch", "lightning", "numpy", "pandas"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def start_meta(
    *,
    seed: int | None,
    split_path: str | Path,
    split: dict[str, Any],
    data_path: str | Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Metadata captured at the start of a run. Finish it with finish_meta()."""
    try:
        import torch

        torch_threads = torch.get_num_threads()
    except ImportError:  # pragma: no cover
        torch_threads = None
    meta = {
        **git_info(),
        "seed": seed,
        "split_name": split["name"],
        "split_regime": split["regime"],
        "test_family": split.get("test_family"),
        "test_type": split.get("test_type"),
        "test_type_key": split.get("test_type_key"),
        "split_file": repo_rel(split_path),
        "split_sha256": sha256_file(split_path),
        "data_file": repo_rel(data_path),
        "data_sha256": sha256_file(data_path),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch_threads,
        "device": device,
        "platform": platform.platform(),
        "versions": package_versions(),
        "argv": portable_argv(sys.argv),
        "status": "running",
        "start_utc": utc_now(),
        # Process that runs the job: lets run_batch.py tell a live run from one whose process died.
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    meta["_t0"] = _dt.datetime.now(_dt.timezone.utc).timestamp()
    return meta


def finish_meta(meta: dict[str, Any], status: str = "completed",
                error: BaseException | None = None) -> dict[str, Any]:
    """Close the metadata: status ('completed' or 'failed'), end time, run time, and the error
    (type and message) of a failed run. Returns a copy; the input keeps its start time."""
    out = {k: v for k, v in meta.items() if k != "_t0"}
    out["status"] = status
    if error is not None:
        out["error"] = f"{type(error).__name__}: {error}"
    out["end_utc"] = utc_now()
    out["run_time_s"] = round(_dt.datetime.now(_dt.timezone.utc).timestamp() - meta["_t0"], 3)
    return out


def public_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Metadata as written while a run is in progress (no private keys)."""
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def read_status(run_dir: str | Path) -> str | None:
    """Status recorded in run_dir/meta.json: 'running', 'completed', 'failed', 'unknown'
    (meta.json without a status or unreadable), or None when there is no meta.json."""
    path = Path(run_dir) / "meta.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text()).get("status") or "unknown"
    except (OSError, ValueError):
        return "unknown"


def process_alive(pid: int, started_utc: str | None = None) -> bool:
    """True if a process with this PID exists on this machine (and, when psutil is available and
    ``started_utc`` is given, it was started no later than ``started_utc``, so a PID reused by a
    later process does not count). When in doubt, True."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # exists, owned by another user
    except (OverflowError, ValueError, TypeError, OSError):
        return True
    if started_utc:
        try:
            import psutil

            created = psutil.Process(int(pid)).create_time()
            start = _dt.datetime.fromisoformat(started_utc).timestamp()
            if created > start + 5.0:  # started after the run began: the PID was reused
                return False
        except ImportError:
            pass
        except Exception:  # psutil.NoSuchProcess and friends: the process is gone
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                return False
            except OSError:
                pass
    return True


def run_is_stale(meta: dict[str, Any], hostname: str | None = None) -> bool:
    """True when meta.json says 'running' but its process is gone: recorded on another host, or
    on this host with a PID that is no longer alive. Without a recorded PID and hostname the
    answer is False (the run may be live).

    A run recorded on another host counts as gone because its process cannot be checked from
    here. That is right when a new machine takes over the runs folder of one that was shut down
    (how batches are resumed), and wrong when two machines work in one runs folder at the same
    time, which is therefore not supported."""
    if meta.get("status") != "running":
        return False
    pid, host = meta.get("pid"), meta.get("hostname")
    if pid is None or not host:
        return False
    if host != (hostname or socket.gethostname()):
        return True
    return not process_alive(pid, meta.get("start_utc"))


def write_json(path: str | Path, obj: Any) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=str)
        fh.write("\n")


def write_yaml(path: str | Path, obj: Any) -> None:
    import yaml

    with open(path, "w") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False, default_flow_style=False)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (and lightning when available)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import lightning.pytorch as pl

        pl.seed_everything(seed, workers=True, verbose=False)
    except ImportError:  # pragma: no cover
        pass


PREDICTION_COLUMNS = [
    "row_id",
    "reaction_id",
    "family",
    "rxn_type",
    "direction",
    "true",
    "predicted",
    "split",
    "seed",
]
