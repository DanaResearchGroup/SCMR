"""Compare the coordinate-based models with each other and with the 2D models.

    python geometry/analysis/compare.py            # writes geometry/results/COMPARISON.md

Reads the predictions.csv files of completed runs only. For every pair, both models are evaluated
on the same test rows and the same splits: reactions without usable geometries are removed from the
2D models too, and a split counts only when both models have it. Numbers for the 2D models can
therefore differ in the last digit from those of the representation comparison.
Decision rule: geometry/README.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import GEOMETRY_DIR, REPO_ROOT, RUNS  # noqa: E402

REGIMES = ("random", "scaffold", "lofo", "loto")
LABELS = {"geo_rdkit": "3D, RDKit (control)", "geo_dft": "3D, reactant + product",
          "geo_dft_ts": "3D, + transition state", "mapped_difference": "2D, mapped difference",
          "cgr": "2D, CGR"}
SOURCES = {"geo_rdkit": RUNS, "geo_dft": RUNS, "geo_dft_ts": RUNS,
           "mapped_difference": REPO_ROOT / "representations" / "runs",
           "cgr": REPO_ROOT / "baseline" / "runs"}
# (model, reference): rule 1 (unseen types) and rule 2 (random splits) are applied to each.
PAIRS = (("geo_dft", "geo_rdkit"), ("geo_dft", "mapped_difference"), ("geo_dft", "cgr"),
         ("geo_dft_ts", "geo_dft"), ("geo_dft_ts", "cgr"))
MIN_DIFFERENCE = 0.5  # kcal/mol
ALPHA = 0.05
N_TYPES, N_RANDOM = 23, 5


def load(sources: dict[str, Path] = SOURCES) -> pd.DataFrame:
    """Test rows of all completed runs: model, regime, split, seed, fold, row_id, error."""
    frames = []
    for model, runs in sources.items():
        for regime in REGIMES:
            for d in sorted(runs.glob(f"{model}_{regime}__{regime}_*__seed*")):
                meta_file = d / "meta.json"
                if "__failed_" in d.name or not meta_file.is_file():
                    continue
                meta = json.loads(meta_file.read_text())
                if meta.get("status") != "completed" or meta["split_regime"] != regime \
                        or "ungrouped" in meta["split_name"]:
                    continue
                p = pd.read_csv(d / "predictions.csv",
                                usecols=["row_id", "true", "predicted", "split"])
                p = p[p["split"] == "test"]
                frames.append(pd.DataFrame({
                    "model": model, "regime": regime, "split": meta["split_name"],
                    "seed": meta["seed"],
                    "fold": meta.get("test_type") or meta.get("test_family") or "all",
                    "row_id": p["row_id"], "error": (p["predicted"] - p["true"]).abs()}))
    if not frames:
        return pd.DataFrame(columns=["model", "regime", "split", "seed", "fold", "row_id", "error"])
    return pd.concat(frames, ignore_index=True)


def paired(rows: pd.DataFrame, regime: str, a: str, b: str) -> pd.DataFrame:
    keys = ["split", "seed", "fold", "row_id"]
    r = rows[rows["regime"] == regime]
    return r[r["model"] == a][[*keys, "error"]].merge(
        r[r["model"] == b][[*keys, "error"]], on=keys, suffixes=("_a", "_b"))


def compare(rows: pd.DataFrame, a: str, b: str) -> dict:
    """Rules 1 and 2 for model ``a`` against reference ``b``."""
    from scipy.stats import wilcoxon

    out: dict = {"model": a, "reference": b}
    m = paired(rows, "loto", a, b)
    if len(m):
        pooled = m.groupby("seed")[["error_a", "error_b"]].mean().mean()
        per_type = m.groupby(["fold", "seed"])[["error_a", "error_b"]].mean().groupby("fold").mean()
        diff = (per_type["error_a"] - per_type["error_b"]).to_numpy()
        p = float(wilcoxon(diff).pvalue) if len(diff) >= 6 and np.any(diff != 0) else math.nan
        d = float(pooled["error_a"] - pooled["error_b"])
        out["loto"] = {"mae": float(pooled["error_a"]), "reference_mae": float(pooled["error_b"]),
                       "difference": d, "n_types": len(diff), "n_seeds": int(m["seed"].nunique()),
                       "n_lower": int((diff < 0).sum()), "p": p,
                       "complete": len(diff) == N_TYPES
                       and bool((m.groupby("seed")["fold"].nunique() == N_TYPES).all()),
                       "differ": abs(d) >= MIN_DIFFERENCE and p < ALPHA}
    m = paired(rows, "random", a, b)
    if len(m):
        s = m.groupby("split")[["error_a", "error_b"]].mean()
        diff = s["error_a"] - s["error_b"]
        d, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(len(diff)))
        out["random"] = {"mae": float(s["error_a"].mean()), "reference_mae": float(s["error_b"].mean()),
                         "difference": d, "se": se, "n_splits": len(s),
                         "complete": len(s) == N_RANDOM,
                         "differ": abs(d) >= MIN_DIFFERENCE and abs(d) > 2 * se}
    return out


def verdict(part: dict) -> str:
    if not part["complete"]:
        return "incomplete, no verdict"
    if not part["differ"]:
        return "no detectable difference"
    return "better" if part["difference"] < 0 else "worse"


def report(rows: pd.DataFrame) -> str:
    lines = ["# Coordinate-based models: results", "",
             "Generated by `python geometry/analysis/compare.py`; do not edit. "
             "Decision rule: [../README.md](../README.md). MAE in kcal/mol.", "",
             "## Test MAE", "", "| model | " + " | ".join(REGIMES) + " |",
             "|---|" + "---|" * len(REGIMES)]
    for model, label in LABELS.items():
        cells = []
        for regime in REGIMES:
            r = rows[(rows["model"] == model) & (rows["regime"] == regime)]
            if r.empty:
                cells.append("")
                continue
            v = r.groupby("seed")["error"].mean()
            sd = f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else ""
            cells.append(f"{v.mean():.2f}{sd} ({r['split'].nunique()} runs)")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Mean over seeds (left-out regimes: test rows of all folds of a seed pooled). Every "
              "model on all its own test rows; the pairs below use common rows and splits only.", "",
              "## Pairs", "",
              "| model | reference | unseen types | difference | types lower | p | verdict (rule 1) | "
              "random | difference | verdict (rule 2) |", "|---|" + "---|" * 9]
    for a, b in PAIRS:
        c = compare(rows, a, b)
        lo, ra = c.get("loto"), c.get("random")
        left = ([f"{lo['mae']:.2f} / {lo['reference_mae']:.2f}", f"{lo['difference']:+.2f}",
                 f"{lo['n_lower']} of {lo['n_types']}", f"{lo['p']:.2g}", verdict(lo)]
                if lo else ["", "", "", "", "no runs"])
        right = ([f"{ra['mae']:.2f} / {ra['reference_mae']:.2f}",
                  f"{ra['difference']:+.2f} (s.e. {ra['se']:.2f})", verdict(ra)]
                 if ra else ["", "", "no runs"])
        lines.append(f"| {LABELS[a]} | {LABELS[b]} | " + " | ".join(left + right) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare coordinate-based and 2D models")
    ap.add_argument("--out", type=Path, default=GEOMETRY_DIR / "results" / "COMPARISON.md")
    a = ap.parse_args(argv)
    text = report(load())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
