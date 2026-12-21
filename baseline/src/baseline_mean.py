"""Mean-barrier reference model.

Predicts, for every validation and test row, the mean barrier over all training rows (both
directions). Usage (from the repository root):

    python baseline/src/baseline_mean.py --split baseline/splits/random_seed0.json \
        [--data baseline/data/processed/reactions.csv] [--runs-dir baseline/runs]

Writes runs/mean__<split name>/ with predictions.csv, metrics.json, config.yaml, meta.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_RUNS_DIR,
    PREDICTION_COLUMNS,
    exit_if_run_dir_exists,
    finish_meta,
    load_reactions_with_split,
    public_meta,
    repo_rel,
    start_meta,
    write_json,
    write_yaml,
)
from evaluate import evaluate_file  # noqa: E402


def run(split_path: Path, data_path: Path, runs_dir: Path) -> Path:
    df, split, summary = load_reactions_with_split(data_path, split_path)
    run_dir = exit_if_run_dir_exists(runs_dir, f"mean__{split['name']}")
    meta = start_meta(seed=split.get("seed"), split_path=split_path, split=split, data_path=data_path)
    meta["run_name"] = run_dir.name
    meta["split_check"] = summary
    write_json(run_dir / "meta.json", public_meta(meta))
    try:
        _fit_predict(df, split, split_path, data_path, runs_dir, run_dir)
    except BaseException as exc:
        write_json(run_dir / "meta.json", finish_meta(meta, status="failed", error=exc))
        raise
    write_json(run_dir / "meta.json", finish_meta(meta, status="completed"))
    return run_dir


def _fit_predict(df, split, split_path, data_path, runs_dir, run_dir) -> None:
    train = df[df["split"] == "train"]
    if train.empty:
        raise ValueError("training set is empty")
    mean_barrier = float(train["barrier"].mean())

    out = df[df["split"].isin(["val", "test"])].copy()
    out["true"] = out["barrier"]
    out["predicted"] = mean_barrier
    out["seed"] = split.get("seed")
    out["_order"] = out["split"].map({"val": 0, "test": 1})
    out = out.sort_values(["_order", "row_id"])
    out[PREDICTION_COLUMNS].to_csv(run_dir / "predictions.csv", index=False)

    write_yaml(
        run_dir / "config.yaml",
        {
            "model": "mean_barrier",
            "description": "Predicts the mean training barrier (both directions) for every row.",
            "split": repo_rel(split_path),
            "data": repo_rel(data_path),
            "runs_dir": repo_rel(runs_dir),
            "train_mean_barrier_kcal_mol": mean_barrier,
            "n_train_rows": int(len(train)),
        },
    )
    evaluate_file(run_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mean-barrier reference model")
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    args = ap.parse_args(argv)
    run_dir = run(args.split, args.data, args.runs_dir)
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
