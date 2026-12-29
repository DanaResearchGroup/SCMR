"""Compute metrics.json from a predictions.csv.

Usage (from the repository root):
    python baseline/src/evaluate.py <run_dir or predictions.csv>

Writes metrics.json next to predictions.csv. For every split present among (test, val, train)
it reports metrics over all rows and separately over forward and reverse rows:

    {"test": {"all": {...}, "forward": {...}, "reverse": {...}}, "val": {...}, ...}

Each inner dict has the keys n, mae, rmse, within_1, within_2, within_5, rate_factor_300K,
rate_factor_1000K (energies in kcal/mol). If predictions.csv holds several seeds, metrics are
computed over all rows together; evaluate one run (one seed) per file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREDICTION_COLUMNS, compute_metrics, write_json  # noqa: E402

SPLIT_ORDER = ("test", "val", "train")


def evaluate_predictions(pred: pd.DataFrame) -> dict:
    missing = [c for c in PREDICTION_COLUMNS if c not in pred.columns]
    if missing:
        raise ValueError(f"predictions lack columns {missing}")
    out: dict = {}
    for split in SPLIT_ORDER:
        part = pred[pred["split"] == split]
        if part.empty:
            continue
        out[split] = {"all": compute_metrics(part["true"], part["predicted"])}
        for direction in ("forward", "reverse"):
            sub = part[part["direction"] == direction]
            out[split][direction] = compute_metrics(sub["true"], sub["predicted"])
    return out


def resolve_predictions_path(target: str | Path) -> Path:
    target = Path(target)
    if target.is_dir():
        target = target / "predictions.csv"
    if not target.is_file():
        raise FileNotFoundError(f"no predictions file at {target}")
    return target


def evaluate_file(target: str | Path) -> dict:
    """Evaluate a run directory or a predictions.csv and write metrics.json beside it."""
    path = resolve_predictions_path(target)
    pred = pd.read_csv(path, dtype={"row_id": str, "reaction_id": str})
    metrics = evaluate_predictions(pred)
    write_json(path.parent / "metrics.json", metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", help="run directory or predictions.csv")
    args = ap.parse_args(argv)
    metrics = evaluate_file(args.target)
    for split, block in metrics.items():
        m = block["all"]
        print(f"{split:5s} n={m['n']:6d}  MAE={m['mae']:.3f}  RMSE={m['rmse']:.3f} kcal/mol")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
