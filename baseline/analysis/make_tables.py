"""Read every saved run and compute the result tables.

This module does the arithmetic; ``make_figures.py`` is the single entry point that writes the
tables, the figures and RESULTS.md:

    python baseline/analysis/make_figures.py

Every number is recomputed from the ``predictions.csv`` of each completed run with
``compute_metrics`` from ``common/src/common.py``; ``metrics.json`` is only used as a
cross-check (a mismatch gives a warning). Energies are in kcal/mol.

Definitions (also written into summary.md and RESULTS.md, see LEGEND):

* Split regimes (random, random_ungrouped, scaffold): one model per split. Each metric is
  computed on the test rows of one run; the table gives the mean and the sample standard
  deviation (ddof = 1) over the splits.
* Fold regimes (lofo, loto): one model per fold and seed. Two pooled values per seed s:
  (a) "reactions": all test rows of all folds of seed s pooled into one set, metric computed on
      that set (folds weighted by their number of rows);
  (b) "folds": the plain average over the folds of seed s of the per-fold metric (every fold
      weighted equally).
  The table gives the mean and sample standard deviation over seeds of (a) or (b). The fold
  range is min and max over folds of the per-fold MAE, each first averaged over seeds.
* Rate factors are exp(MAE / (R T)) of the mean MAE in the row.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_SRC = Path(__file__).resolve().parents[2] / "common" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from common import compute_metrics, rate_factor  # noqa: E402

REGIME_ORDER = ("random", "random_ungrouped", "scaffold", "lofo", "loto")
SPLIT_REGIMES = ("random", "random_ungrouped", "scaffold")
FOLD_REGIMES = ("lofo", "loto")
MODELS = ("cgr", "mean")
MODEL_LABELS = {"cgr": "Chemprop CGR", "mean": "mean barrier"}
DIRECTIONS = ("all", "forward", "reverse")
FOLD_NOUN = {"lofo": "family", "loto": "reaction type"}
DEFAULT_SEEDS = {
    "random": [0, 1, 2, 3, 4],
    "random_ungrouped": [0, 1, 2, 3, 4],
    "scaffold": [0, 1, 2, 3, 4],
    "lofo": [0, 1, 2],
    "loto": [0, 1, 2],
}
SEED_KEYS = {
    "random": "random_seeds",
    "random_ungrouped": "random_seeds",
    "scaffold": "scaffold_seeds",
    "lofo": "lofo_seeds",
    "loto": "loto_seeds",
}
NO_FAMILY_LABEL = "unlabelled"
METRICS_TOL = 1e-6
N_WORST_ROWS = 20
N_WORST_FOLDS = 5

# Published comparison values (Spiekermann, Pattanaik, Green, J. Phys. Chem. A 126, 3976 (2022);
# scaffold splits, CCSD(T)-F12a).
PAPER = {
    "default_first_fold_mae": 5.07,
    "final_no_transfer_mae": 4.07,
    "full_model_mae": 2.6,
    "criterion_max_mae": 5.57,
    "leakage_warning_below_mae": 3.6,
}

PREDICTION_DTYPES = {"row_id": str, "reaction_id": str, "family": str, "rxn_type": str,
                     "direction": str, "split": str}

LEGEND = """\
How to read the numbers (all energies in kcal/mol, all metrics on test rows only):

- random, random_ungrouped, scaffold ("per split"): one model per split; the metric is computed
  on the test rows of each split, and "a ± b" is the mean ± sample standard deviation (ddof = 1)
  over the splits.
- lofo, loto, pooling "reactions": for each seed, the test rows of all folds are pooled and the
  metric is computed on the pooled set (each fold weighted by its number of rows); "a ± b" is
  the mean ± sample standard deviation over seeds.
- lofo, loto, pooling "folds": for each seed, the plain average of the per-fold metrics (each
  fold weighted equally); "a ± b" is the mean ± sample standard deviation over seeds.
- fold MAE range: smallest and largest per-fold MAE, each averaged over seeds first.
- within 1 / 2 / 5: share of test rows with absolute error at most 1, 2, 5 kcal/mol (averaged
  in the same way as the MAE).
- rate factor: exp(MAE / (R T)) of the mean MAE in the row, at 300 K and 1000 K: the factor by
  which a rate constant is off for a barrier error equal to the MAE, assuming the
  pre-exponential factor is unaffected.
- runs: completed runs found / runs expected (splits or folds x seeds). "n/a" for a standard
  deviation means fewer than two replicates.
"""


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------
@dataclass
class Inputs:
    runs_dir: Path
    results_dir: Path
    data_path: Path
    split_config: Path


def read_split_config(path: Path) -> dict[str, Any]:
    if path is not None and Path(path).is_file():
        return yaml.safe_load(Path(path).read_text()) or {}
    return {}


def expected_seeds(cfg: dict[str, Any]) -> dict[str, list[int]]:
    out = {}
    for regime in REGIME_ORDER:
        val = cfg.get(SEED_KEYS[regime])
        if val is None and regime == "loto":
            val = cfg.get("lofo_seeds")
        out[regime] = [int(s) for s in val] if val is not None else list(DEFAULT_SEEDS[regime])
    return out


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"family": str,
                                                                            "rxn_type": str})


def _tested(df: pd.DataFrame | None, key: str) -> list[str] | None:
    if df is None or "tested" not in df.columns:
        return None
    mask = df["tested"].astype(str).str.lower() == "true"
    return sorted(df.loc[mask, key].astype(str))


def _seed_from_name(split_name: str | None) -> int | None:
    m = re.search(r"seed(\d+)$", split_name or "")
    return int(m.group(1)) if m else None


def _model_of(config_stem: str) -> str:
    if config_stem == "mean":
        return "mean"
    if config_stem.startswith("sanity"):
        return "sanity"
    if config_stem.startswith("cgr"):
        return "cgr"
    return "other"


# --------------------------------------------------------------------------------------------
# Run discovery
# --------------------------------------------------------------------------------------------
def discover_runs(runs_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """One row per run directory considered; returns (runs, ignored directory names).

    Ignored: files, ``batch_logs``, directories renamed by run_batch.py (``__failed_``) and
    names that do not follow ``<config stem>__<split name>[__seed<k>]``.
    """
    rows, ignored = [], []
    if not runs_dir.is_dir():
        return pd.DataFrame(columns=_RUN_COLUMNS).astype({"seed": "Int64"}), ignored
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if name == "batch_logs" or "__failed_" in name or name.startswith("."):
            ignored.append(name)
            continue
        parts = name.split("__")
        if len(parts) < 2:
            ignored.append(name)
            continue
        stem = parts[0]
        model = _model_of(stem)
        meta: dict[str, Any] = {}
        meta_path = d / "meta.json"
        status = "no meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text())
                status = meta.get("status") or "unknown"
            except (OSError, ValueError):
                status = "unreadable meta.json"
        split_name = meta.get("split_name") or parts[1]
        seed = meta.get("seed")
        if seed is None:
            seed = _seed_from_name(split_name)
        regime = meta.get("split_regime")
        fold = None
        if regime == "lofo":
            fold = meta.get("test_family")
        elif regime == "loto":
            fold = meta.get("test_type")
        rows.append({
            "run": name,
            "path": str(d),
            "config": stem,
            "model": model,
            "regime": regime,
            "fold": fold,
            "fold_key": meta.get("test_type_key"),
            "seed": None if seed is None else int(seed),
            "split_name": split_name,
            "status": status,
            "error": meta.get("error"),
            "git_commit": meta.get("git_commit"),
            "git_dirty": meta.get("git_dirty"),
            "run_time_s": meta.get("run_time_s"),
            "has_predictions": (d / "predictions.csv").is_file(),
            "has_metrics": (d / "metrics.json").is_file(),
            "has_learning_curve": (d / "learning_curve.csv").is_file(),
        })
    runs = pd.DataFrame(rows, columns=_RUN_COLUMNS)
    runs["seed"] = runs["seed"].astype("Int64")
    return runs, ignored


_RUN_COLUMNS = ["run", "path", "config", "model", "regime", "fold", "fold_key", "seed",
                "split_name", "status", "error", "git_commit", "git_dirty", "run_time_s",
                "has_predictions", "has_metrics", "has_learning_curve"]


def classify_runs(runs: pd.DataFrame, messages: list[str]) -> pd.DataFrame:
    """Add a ``use`` flag and a ``problem`` text to every run."""
    runs = runs.copy()
    use, problem = [], []
    seen: dict[tuple, str] = {}
    for r in runs.itertuples():
        p = ""
        if r.status != "completed":
            p = f"status {r.status}"
        elif not r.has_predictions:
            p = "completed but predictions.csv missing"
        elif r.model == "other":
            p = f"unknown model for config '{r.config}'"
        elif r.model in MODELS and r.regime not in REGIME_ORDER:
            p = f"unknown split_regime '{r.regime}'"
        elif r.model in MODELS and r.regime in FOLD_REGIMES and not r.fold:
            p = "fold regime without test_family/test_type in meta.json"
        elif r.model in MODELS and pd.isna(r.seed):
            p = "no seed"
        if not p and r.model in MODELS:
            key = (r.model, r.regime, r.fold, r.seed)
            if key in seen:
                p = f"duplicate of {seen[key]} (same model, regime, fold, seed); not used"
                messages.append(f"run {r.run}: {p}")
            else:
                seen[key] = r.run
        use.append(not p)
        problem.append(p)
    runs["use"] = pd.Series(use, index=runs.index, dtype=bool)
    runs["problem"] = pd.Series(problem, index=runs.index, dtype=object)
    return runs


# --------------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------------
def load_predictions(runs: pd.DataFrame, reactions: pd.DataFrame | None,
                     messages: list[str]) -> pd.DataFrame:
    """All prediction rows of usable runs, with run columns and the absolute error."""
    frames = []
    rxn_type_of = None
    if reactions is not None and "rxn_type" in reactions.columns:
        rxn_type_of = reactions.set_index("row_id")["rxn_type"]
    for r in runs[runs["use"]].itertuples():
        pred = pd.read_csv(Path(r.path) / "predictions.csv", dtype=PREDICTION_DTYPES,
                           keep_default_na=False, na_values=[""])
        missing = [c for c in ("row_id", "reaction_id", "direction", "true", "predicted",
                               "split") if c not in pred.columns]
        if missing:
            messages.append(f"run {r.run}: predictions.csv lacks {missing}; run not used")
            runs.loc[runs["run"] == r.run, ["use", "problem"]] = [False, f"lacks {missing}"]
            continue
        if "family" not in pred.columns:
            pred["family"] = np.nan
        if "rxn_type" not in pred.columns:
            pred["rxn_type"] = pred["row_id"].map(rxn_type_of) if rxn_type_of is not None else np.nan
        pred = pred[["row_id", "reaction_id", "family", "rxn_type", "direction", "true",
                     "predicted", "split"]].copy()
        pred["true"] = pred["true"].astype(float)
        pred["predicted"] = pred["predicted"].astype(float)
        pred["run"] = r.run
        pred["model"] = r.model
        pred["regime"] = r.regime
        pred["fold"] = r.fold
        pred["seed"] = None if pd.isna(r.seed) else int(r.seed)
        frames.append(pred)
    cols = ["row_id", "reaction_id", "family", "rxn_type", "direction", "true", "predicted",
            "split", "run", "model", "regime", "fold", "seed"]
    if not frames:
        out = pd.DataFrame(columns=cols)
    else:
        out = pd.concat(frames, ignore_index=True)
    out["abs_err"] = (out["predicted"].astype(float) - out["true"].astype(float)).abs()
    return out


def check_metrics_json(runs: pd.DataFrame, preds: pd.DataFrame, messages: list[str]) -> None:
    """Compare recomputed test/val MAE and RMSE with each run's metrics.json."""
    for r in runs[runs["use"]].itertuples():
        path = Path(r.path) / "metrics.json"
        if not path.is_file():
            messages.append(f"run {r.run}: no metrics.json (numbers recomputed from predictions)")
            continue
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError):
            messages.append(f"run {r.run}: metrics.json unreadable")
            continue
        p = preds[preds["run"] == r.run]
        for split, block in saved.items():
            if not isinstance(block, dict):
                continue
            for direction, m in block.items():
                if not isinstance(m, dict):
                    continue
                sub = p[p["split"] == split]
                if direction != "all":
                    sub = sub[sub["direction"] == direction]
                new = compute_metrics(sub["true"], sub["predicted"])
                for key in ("n", "mae", "rmse"):
                    a, b = m.get(key), new.get(key)
                    if a is None and b is None:
                        continue
                    if a is None or b is None or abs(float(a) - float(b)) > METRICS_TOL:
                        messages.append(
                            f"run {r.run}: metrics.json {split}/{direction}/{key} = {a} but "
                            f"predictions.csv gives {b}")


# --------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------
def _subset(df: pd.DataFrame, direction: str) -> pd.DataFrame:
    return df if direction == "all" else df[df["direction"] == direction]


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    m = compute_metrics(df["true"].to_numpy(float), df["predicted"].to_numpy(float))
    return {k: (np.nan if v is None else v) for k, v in m.items()}


def run_metrics(test: pd.DataFrame) -> pd.DataFrame:
    """Metrics of each run on its test rows, for all / forward / reverse rows."""
    rows = []
    for (run, model, regime, fold, seed), g in test.groupby(
            ["run", "model", "regime", "fold", "seed"], dropna=False, sort=True):
        for direction in DIRECTIONS:
            sub = _subset(g, direction)
            m = _metrics(sub)
            rows.append({"run": run, "model": model, "regime": regime, "fold": fold,
                         "seed": seed, "direction": direction,
                         "n_reactions": sub["reaction_id"].nunique(), **m})
    cols = ["run", "model", "regime", "fold", "seed", "direction", "n_reactions", "n", "mae",
            "rmse", "within_1", "within_2", "within_5", "rate_factor_300K", "rate_factor_1000K"]
    return pd.DataFrame(rows, columns=cols)


def _mean_std(values) -> tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float)
                                                                 and math.isnan(x))], float)
    if v.size == 0:
        return np.nan, np.nan
    return float(v.mean()), (float(v.std(ddof=1)) if v.size >= 2 else np.nan)


def aggregate(test: pd.DataFrame, rm: pd.DataFrame, regime: str, model: str,
              direction: str) -> list[dict[str, Any]]:
    """Summary rows (one for split regimes, two for fold regimes) for one regime/model/direction."""
    t = _subset(test[(test["regime"] == regime) & (test["model"] == model)], direction)
    r = rm[(rm["regime"] == regime) & (rm["model"] == model) & (rm["direction"] == direction)]
    r = r[r["n"] > 0]
    if r.empty:
        return []
    out = []
    if regime in SPLIT_REGIMES:
        rec = {"pooling": "per split", "std_over": f"{len(r)} splits",
               "n_replicates": len(r), "n_test_rows_per_replicate": float(r["n"].mean())}
        for k in ("mae", "rmse"):
            rec[f"{k}_mean"], rec[f"{k}_std"] = _mean_std(r[k])
        for k in ("within_1", "within_2", "within_5"):
            rec[k] = float(r[k].mean())
        rec["fold_mae_min"] = rec["fold_mae_max"] = np.nan
        out.append(rec)
        return out

    seeds = sorted(r["seed"].unique())
    fold_mae = r.groupby("fold")["mae"].mean()
    fold_min, fold_max = float(fold_mae.min()), float(fold_mae.max())
    # (a) weighted by rows: pool all test rows of a seed
    pooled = [_metrics(t[t["seed"] == s]) for s in seeds]
    rec = {"pooling": "reactions", "std_over": f"{len(seeds)} seeds",
           "n_replicates": len(seeds),
           "n_test_rows_per_replicate": float(np.mean([p["n"] for p in pooled]))}
    for k in ("mae", "rmse"):
        rec[f"{k}_mean"], rec[f"{k}_std"] = _mean_std([p[k] for p in pooled])
    for k in ("within_1", "within_2", "within_5"):
        rec[k] = float(np.mean([p[k] for p in pooled]))
    rec["fold_mae_min"], rec["fold_mae_max"] = fold_min, fold_max
    out.append(rec)
    # (b) each fold weighted equally
    per_seed = r.groupby("seed")
    rec = {"pooling": "folds", "std_over": f"{len(seeds)} seeds", "n_replicates": len(seeds),
           "n_test_rows_per_replicate": float(per_seed["n"].sum().mean())}
    for k in ("mae", "rmse"):
        rec[f"{k}_mean"], rec[f"{k}_std"] = _mean_std(per_seed[k].mean())
    for k in ("within_1", "within_2", "within_5"):
        rec[k] = float(per_seed[k].mean().mean())
    rec["fold_mae_min"], rec["fold_mae_max"] = fold_min, fold_max
    out.append(rec)
    return out


SUMMARY_COLUMNS = ["regime", "model", "pooling", "direction", "status", "n_runs_found",
                   "n_runs_expected", "n_replicates", "std_over", "n_test_rows_per_replicate",
                   "mae_mean", "mae_std", "rmse_mean", "rmse_std", "within_1", "within_2",
                   "within_5", "rate_factor_300K", "rate_factor_1000K", "fold_mae_min",
                   "fold_mae_max"]


def summary_table(test: pd.DataFrame, rm: pd.DataFrame, runs: pd.DataFrame,
                  expected: dict[str, dict[str, set]]) -> pd.DataFrame:
    rows = []
    used = runs[runs["use"] & runs["model"].isin(MODELS)]
    for regime in REGIME_ORDER:
        for model in MODELS:
            n_found = int(((used["regime"] == regime) & (used["model"] == model)).sum())
            exp = expected.get(regime)
            n_exp = len(exp) if exp is not None else np.nan
            status = "ok"
            if n_found == 0:
                status = "not available yet"
            elif exp is not None and n_found < n_exp:
                status = "incomplete"
            base = {"regime": regime, "model": model, "n_runs_found": n_found,
                    "n_runs_expected": n_exp, "status": status}
            any_rows = False
            for direction in DIRECTIONS:
                for rec in aggregate(test, rm, regime, model, direction):
                    rec.update(base, direction=direction)
                    rec["rate_factor_300K"] = (rate_factor(rec["mae_mean"], 300.0)
                                               if np.isfinite(rec["mae_mean"]) else np.nan)
                    rec["rate_factor_1000K"] = (rate_factor(rec["mae_mean"], 1000.0)
                                                if np.isfinite(rec["mae_mean"]) else np.nan)
                    rows.append(rec)
                    any_rows = True
            if not any_rows:
                pooling = "per split" if regime in SPLIT_REGIMES else "reactions"
                rows.append({**base, "pooling": pooling, "direction": "all",
                             "status": "not available yet"})
    df = pd.DataFrame(rows)
    for c in SUMMARY_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in ("n_runs_expected", "n_replicates"):
        df[c] = df[c].astype("Int64")
    return df[SUMMARY_COLUMNS]


def summary_value(summary: pd.DataFrame, regime: str, model: str = "cgr",
                  pooling: str | None = None, direction: str = "all") -> dict[str, Any] | None:
    s = summary[(summary["regime"] == regime) & (summary["model"] == model)
                & (summary["direction"] == direction)]
    if pooling is not None:
        s = s[s["pooling"] == pooling]
    s = s[s["mae_mean"].notna()]
    if s.empty:
        return None
    return s.iloc[0].to_dict()


def per_fold_table(regime: str, test: pd.DataFrame, rm: pd.DataFrame,
                   fold_table: pd.DataFrame | None, summary: pd.DataFrame,
                   seeds: list[int], runs: pd.DataFrame) -> pd.DataFrame:
    """One row per fold: CGR MAE over seeds, mean baseline, ratio to random, directions."""
    key = "family" if regime == "lofo" else "rxn_type"
    folds = set(_tested(fold_table, key) or [])
    r_all = rm[(rm["regime"] == regime)]
    folds |= set(r_all["fold"].dropna().astype(str))
    rand = summary_value(summary, "random", "cgr", "per split")
    rand_mae = rand["mae_mean"] if rand else np.nan
    size_of, type_key_of = {}, {}
    if fold_table is not None:
        size_of = dict(zip(fold_table[key].astype(str), fold_table["n_reactions"]))
        if "rxn_type_key" in fold_table.columns:
            type_key_of = dict(zip(fold_table[key].astype(str), fold_table["rxn_type_key"]))
    used = runs[runs["use"] & (runs["regime"] == regime)]
    for r in used.itertuples():
        if r.fold and r.fold_key and r.fold not in type_key_of:
            type_key_of[r.fold] = r.fold_key
    rows = []
    for fold in sorted(folds):
        c = r_all[(r_all["fold"] == fold) & (r_all["model"] == "cgr")]
        m = r_all[(r_all["fold"] == fold) & (r_all["model"] == "mean")]
        ca, cf, cr = (c[c["direction"] == d] for d in DIRECTIONS)
        ma = m[m["direction"] == "all"]
        rec = {key: fold}
        if regime == "loto":
            rec["rxn_type_key"] = type_key_of.get(fold, np.nan)
        rec["n_reactions"] = size_of.get(fold, np.nan)
        src = ca if not ca.empty else ma
        rec["n_test_reactions"] = int(src["n_reactions"].iloc[0]) if not src.empty else np.nan
        rec["n_test_rows"] = int(src["n"].iloc[0]) if not src.empty else np.nan
        rec["n_seeds"] = len(ca)
        rec["cgr_mae_mean"], rec["cgr_mae_std"] = _mean_std(ca["mae"])
        rec["cgr_rmse_mean"] = _mean_std(ca["rmse"])[0]
        rec["cgr_mae_forward"] = _mean_std(cf["mae"])[0]
        rec["cgr_mae_reverse"] = _mean_std(cr["mae"])[0]
        rec["mean_baseline_mae"] = _mean_std(ma["mae"])[0]
        rec["ratio_to_random"] = (rec["cgr_mae_mean"] / rand_mae
                                  if np.isfinite(rand_mae) and np.isfinite(rec["cgr_mae_mean"])
                                  else np.nan)
        if len(ca) == 0:
            rec["status"] = "not available yet"
        elif len(ca) < len(seeds):
            rec["status"] = f"incomplete ({len(ca)} of {len(seeds)} seeds)"
        else:
            rec["status"] = "ok"
        rows.append(rec)
    cols = [key] + (["rxn_type_key"] if regime == "loto" else []) + [
        "n_reactions", "n_test_reactions", "n_test_rows", "n_seeds", "cgr_mae_mean",
        "cgr_mae_std", "cgr_rmse_mean", "mean_baseline_mae", "ratio_to_random",
        "cgr_mae_forward", "cgr_mae_reverse", "worst_rank", "status"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["_has"] = df["cgr_mae_mean"].notna()
    df = df.sort_values(["_has", "cgr_mae_mean", key], ascending=[False, False, True])
    df = df.drop(columns="_has").reset_index(drop=True)
    rank = pd.Series(np.arange(1, len(df) + 1), index=df.index, dtype="float")
    df["worst_rank"] = rank.where(df["cgr_mae_mean"].notna() & (rank <= N_WORST_FOLDS))
    df["worst_rank"] = df["worst_rank"].astype("Int64")
    return df[cols]


def worst_reactions(test: pd.DataFrame, reactions: pd.DataFrame | None) -> pd.DataFrame:
    """The rows with the largest absolute error (averaged over the runs that test the row)."""
    out = []
    for regime in ("random", "loto"):
        t = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        if t.empty:
            continue
        g = t.groupby("row_id").agg(
            reaction_id=("reaction_id", "first"), family=("family", "first"),
            rxn_type=("rxn_type", "first"), direction=("direction", "first"),
            true=("true", "first"), predicted_mean=("predicted", "mean"),
            abs_error_mean=("abs_err", "mean"), n_runs=("run", "nunique"),
            folds=("fold", lambda s: ";".join(sorted({str(x) for x in s if pd.notna(x)}))))
        g = g.reset_index().sort_values(["abs_error_mean", "row_id"], ascending=[False, True])
        g = g.head(N_WORST_ROWS).copy()
        g.insert(0, "rank", np.arange(1, len(g) + 1))
        g.insert(0, "regime", regime)
        out.append(g)
    cols = ["regime", "rank", "row_id", "reaction_id", "family", "rxn_type", "direction", "true",
            "predicted_mean", "abs_error_mean", "n_runs", "rxn_smiles"]
    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.concat(out, ignore_index=True)
    if reactions is not None and "rxn_smiles" in reactions.columns:
        df["rxn_smiles"] = df["row_id"].map(reactions.set_index("row_id")["rxn_smiles"])
    else:
        df["rxn_smiles"] = np.nan
    return df[cols]


def sanity_table(runs: pd.DataFrame, preds: pd.DataFrame, rm: pd.DataFrame) -> pd.DataFrame:
    cols = ["run", "config", "split_name", "seed", "n_train", "train_mae", "n_val", "val_mae",
            "n_test", "test_mae", "mean_baseline_test_mae"]
    rows = []
    mean_runs = runs[runs["use"] & (runs["model"] == "mean")]
    mean_by_split = dict(zip(mean_runs["split_name"], mean_runs["run"]))
    rm_all = rm[rm["direction"] == "all"].set_index("run")
    for r in runs[runs["use"] & (runs["model"] == "sanity")].itertuples():
        p = preds[preds["run"] == r.run]
        rec = {"run": r.run, "config": r.config, "split_name": r.split_name, "seed": r.seed}
        for part in ("train", "val", "test"):
            m = _metrics(p[p["split"] == part])
            rec[f"n_{part}"], rec[f"{part}_mae"] = m["n"], m["mae"]
        mrun = mean_by_split.get(r.split_name)
        rec["mean_baseline_test_mae"] = (rm_all.loc[mrun, "mae"]
                                         if mrun is not None and mrun in rm_all.index else np.nan)
        rows.append(rec)
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------------------------
# Headline numbers
# --------------------------------------------------------------------------------------------
def _num(x) -> float | None:
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, 6)


def reproduction_verdict(mae: float | None, complete: bool) -> str:
    if mae is None:
        return "not available yet"
    if mae < PAPER["leakage_warning_below_mae"]:
        v = "leakage warning (below 3.6 kcal/mol: check for leakage before calling it a success)"
    elif mae <= PAPER["criterion_max_mae"]:
        v = "reproduced"
    else:
        v = "not reproduced"
    return v if complete else f"{v} (provisional: not all splits finished)"


def headline(summary: pd.DataFrame, runs: pd.DataFrame) -> dict[str, Any]:
    def val(regime, model="cgr", pooling=None, direction="all"):
        return summary_value(summary, regime, model, pooling, direction)

    def ms(rec):
        if rec is None:
            return None
        return {"mae_mean": _num(rec["mae_mean"]), "mae_std": _num(rec["mae_std"]),
                "std_over": rec["std_over"], "n_runs_found": int(rec["n_runs_found"]),
                "n_runs_expected": (None if pd.isna(rec["n_runs_expected"])
                                    else int(rec["n_runs_expected"]))}

    rnd, scf = val("random"), val("scaffold")
    scf_complete = bool(scf is not None and scf["n_runs_found"] == scf["n_runs_expected"])
    out: dict[str, Any] = {}
    out["1_reproduction"] = {
        "random": ms(rnd),
        "random_note": ("The published 2.6 kcal/mol is a scaffold-split result of the full model "
                        "(pretraining, tuned hyperparameters, enthalpy input, 25-model ensemble); "
                        "it is not comparable with this random-split value."),
        "paper_full_model_mae": PAPER["full_model_mae"],
        "scaffold": ms(scf),
        "paper_default_first_fold_mae": PAPER["default_first_fold_mae"],
        "paper_final_no_transfer_mae": PAPER["final_no_transfer_mae"],
        "criterion": ("reproduced if the mean scaffold MAE over 5 splits is at most 5.57 kcal/mol; "
                      "below 3.6 kcal/mol is a leakage warning, not a success"),
        "verdict": reproduction_verdict(_num(scf["mae_mean"]) if scf else None, scf_complete),
    }
    ood = {}
    for regime in FOLD_REGIMES:
        a, b = val(regime, pooling="reactions"), val(regime, pooling="folds")
        ood[regime] = None if a is None else {
            "pooled_by_reactions": ms(a), "averaged_over_folds": ms(b),
            "fold_mae_min": _num(a["fold_mae_min"]), "fold_mae_max": _num(a["fold_mae_max"])}
    out["2_out_of_distribution"] = ood
    ratios = {}
    for regime in FOLD_REGIMES:
        for pooling in ("reactions", "folds"):
            a = val(regime, pooling=pooling)
            ratios[f"{regime}_over_random_{pooling}"] = (
                _num(a["mae_mean"] / rnd["mae_mean"]) if a is not None and rnd is not None
                else None)
    out["3_gap_ratios"] = {
        "definition": "mean CGR MAE of the regime / mean CGR MAE of the random splits",
        **ratios}
    mb = {}
    for regime in REGIME_ORDER:
        pooling = "per split" if regime in SPLIT_REGIMES else "reactions"
        mb[regime] = ms(val(regime, "mean", pooling))
    out["4_mean_baseline"] = mb
    rf = {}
    for regime in REGIME_ORDER:
        pooling = "per split" if regime in SPLIT_REGIMES else "reactions"
        rf[regime] = {}
        for model in MODELS:
            rec = val(regime, model, pooling)
            rf[regime][model] = None if rec is None else {
                "mae_mean": _num(rec["mae_mean"]),
                "rate_factor_300K": _num(rec["rate_factor_300K"]),
                "rate_factor_1000K": _num(rec["rate_factor_1000K"])}
    out["5_rate_factors"] = {
        "assumption": ("exp(MAE/(R T)) of the mean MAE; assumes the pre-exponential factor is "
                       "unaffected by the barrier error"),
        **rf}
    ung = val("random_ungrouped")
    out["duplicate_leakage"] = {
        "random_mae_mean": _num(rnd["mae_mean"]) if rnd else None,
        "random_ungrouped_mae_mean": _num(ung["mae_mean"]) if ung else None,
        "difference_ungrouped_minus_grouped": (_num(ung["mae_mean"] - rnd["mae_mean"])
                                               if rnd and ung else None),
    }
    used = runs[runs["use"]]
    out["runs_used"] = int(len(used))
    out["git_commits"] = sorted({str(c) for c in used["git_commit"].dropna()})
    return out


# --------------------------------------------------------------------------------------------
# Expected runs and the run report
# --------------------------------------------------------------------------------------------
def expected_runs(seeds: dict[str, list[int]], lofo: pd.DataFrame | None,
                  loto: pd.DataFrame | None) -> dict[str, set | None]:
    out: dict[str, set | None] = {}
    for regime in SPLIT_REGIMES:
        out[regime] = {(None, s) for s in seeds[regime]}
    for regime, table, key in (("lofo", lofo, "family"), ("loto", loto, "rxn_type")):
        folds = _tested(table, key)
        out[regime] = None if folds is None else {(f, s) for f in folds for s in seeds[regime]}
    return out


def missing_runs(runs: pd.DataFrame, expected: dict[str, set | None]) -> dict[tuple, Any]:
    """Expected (fold, seed) pairs without a usable run, per (regime, model)."""
    out = {}
    used = runs[runs["use"]]
    for regime in REGIME_ORDER:
        exp = expected.get(regime)
        for model in MODELS:
            u = used[(used["regime"] == regime) & (used["model"] == model)]
            found = {((f if regime in FOLD_REGIMES else None), int(s))
                     for f, s in zip(u["fold"], u["seed"])}
            out[(regime, model)] = None if exp is None else sorted(
                exp - found, key=lambda x: (str(x[0]), x[1]))
    return out


# --------------------------------------------------------------------------------------------
# Everything together
# --------------------------------------------------------------------------------------------
@dataclass
class Analysis:
    runs: pd.DataFrame
    ignored: list[str]
    preds: pd.DataFrame
    test: pd.DataFrame
    rm: pd.DataFrame
    seeds: dict[str, list[int]]
    expected: dict[str, set | None]
    missing: dict[tuple, Any]
    fold_tables: dict[str, pd.DataFrame | None]
    family_counts: pd.DataFrame | None
    type_counts: pd.DataFrame | None
    reactions: pd.DataFrame | None
    summary: pd.DataFrame
    per_fold: dict[str, pd.DataFrame]
    headline: dict[str, Any]
    worst: pd.DataFrame
    sanity: pd.DataFrame
    messages: list[str] = field(default_factory=list)


def load_reactions_optional(path: Path, messages: list[str]) -> pd.DataFrame | None:
    if path is None or not Path(path).is_file():
        messages.append(f"{path} not found: SMILES of the worst reactions are left empty "
                        "(run common/data/prepare.py to create it)")
        return None
    df = pd.read_csv(path, dtype={"row_id": str, "reaction_id": str, "family": str,
                                  "rxn_type": str}, keep_default_na=False, na_values=[""])
    return df


def build(inp: Inputs) -> Analysis:
    messages: list[str] = []
    runs, ignored = discover_runs(inp.runs_dir)
    runs = classify_runs(runs, messages)
    reactions = load_reactions_optional(inp.data_path, messages)
    preds = load_predictions(runs, reactions, messages)
    check_metrics_json(runs, preds, messages)
    test = preds[(preds["split"] == "test") & preds["model"].isin(MODELS)].copy()
    test["fold"] = test["fold"].astype(object)
    rm = run_metrics(test.assign(fold=test["fold"].fillna("")))
    rm["fold"] = rm["fold"].replace("", np.nan)
    seeds = expected_seeds(read_split_config(inp.split_config))
    lofo = _read_csv(inp.results_dir / "lofo_folds.csv")
    loto = _read_csv(inp.results_dir / "loto_folds.csv")
    expected = expected_runs(seeds, lofo, loto)
    summary = summary_table(test, rm, runs, expected)
    per_fold = {
        "lofo": per_fold_table("lofo", test, rm, lofo, summary, seeds["lofo"], runs),
        "loto": per_fold_table("loto", test, rm, loto, summary, seeds["loto"], runs),
    }
    sanity = sanity_table(runs, preds, rm)
    return Analysis(
        runs=runs, ignored=ignored, preds=preds, test=test, rm=rm, seeds=seeds,
        expected=expected, missing=missing_runs(runs, expected),
        fold_tables={"lofo": lofo, "loto": loto},
        family_counts=_read_csv(inp.results_dir / "family_counts.csv"),
        type_counts=_read_csv(inp.results_dir / "reaction_type_counts.csv"),
        reactions=reactions, summary=summary, per_fold=per_fold,
        headline=headline(summary, runs), worst=worst_reactions(test, reactions),
        sanity=sanity, messages=messages)


# --------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------
FLOAT_FORMAT = "%.10g"


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=FLOAT_FORMAT, lineterminator="\n")
    return path


def fmt(x, digits: int = 2) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{float(x):.{digits}f}"


def fmt_pm(mean, std, digits: int = 2) -> str:
    if mean is None or pd.isna(mean):
        return "n/a"
    return f"{fmt(mean, digits)} ± {fmt(std, digits)}"


def fmt_rf(x) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{float(x):.3g}" if x < 1e4 else f"{float(x):.2e}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _runs_cell(rec) -> str:
    exp = rec["n_runs_expected"]
    exp_s = "?" if exp is None or pd.isna(exp) else str(int(exp))
    return f"{int(rec['n_runs_found'])}/{exp_s}"


def summary_markdown(summary: pd.DataFrame) -> str:
    main_rows, dir_rows = [], []
    for rec in summary.to_dict("records"):
        if rec["direction"] != "all":
            continue
        if rec["status"] == "not available yet":
            main_rows.append([rec["regime"], MODEL_LABELS[rec["model"]], rec["pooling"],
                              _runs_cell(rec), "not available yet"] + [""] * 7)
            continue
        rng = ("" if pd.isna(rec["fold_mae_min"])
               else f"{fmt(rec['fold_mae_min'])}–{fmt(rec['fold_mae_max'])}")
        main_rows.append([
            rec["regime"], MODEL_LABELS[rec["model"]], rec["pooling"], _runs_cell(rec),
            f"{rec['n_test_rows_per_replicate']:.0f}", fmt_pm(rec["mae_mean"], rec["mae_std"]),
            fmt_pm(rec["rmse_mean"], rec["rmse_std"]),
            " / ".join(fmt(rec[k], 2) for k in ("within_1", "within_2", "within_5")),
            fmt_rf(rec["rate_factor_300K"]), fmt_rf(rec["rate_factor_1000K"]), rng,
            rec["std_over"]])
    for rec in summary.to_dict("records"):
        if rec["direction"] == "all" or rec["status"] == "not available yet":
            continue
        dir_rows.append([rec["regime"], MODEL_LABELS[rec["model"]], rec["pooling"],
                         rec["direction"], f"{rec['n_test_rows_per_replicate']:.0f}",
                         fmt_pm(rec["mae_mean"], rec["mae_std"]),
                         fmt_pm(rec["rmse_mean"], rec["rmse_std"])])
    out = md_table(["regime", "model", "pooling", "runs", "test rows per replicate",
                    "MAE", "RMSE", "within 1 / 2 / 5", "rate factor 300 K", "rate factor 1000 K",
                    "fold MAE range", "± over"], main_rows)
    out += "\n\nBy direction (forward rows are the barriers as published; reverse rows are " \
           "derived, see the notes):\n\n"
    out += md_table(["regime", "model", "pooling", "direction", "test rows per replicate",
                     "MAE", "RMSE"], dir_rows) if dir_rows else "No results yet."
    return out


def per_fold_markdown(df: pd.DataFrame, regime: str, n_rows: int | None = None) -> str:
    key = "family" if regime == "lofo" else "rxn_type"
    if df.empty:
        return "No folds defined and no runs found: not available yet."
    rows = []
    for rec in (df if n_rows is None else df.head(n_rows)).to_dict("records"):
        label = str(rec[key])
        if regime == "loto" and pd.notna(rec.get("rxn_type_key")):
            label = f"{label} (`{rec['rxn_type_key']}`)"
        worst = "" if pd.isna(rec["worst_rank"]) else str(int(rec["worst_rank"]))
        rows.append([
            label, fmt(rec["n_reactions"], 0), fmt(rec["n_test_rows"], 0), rec["n_seeds"],
            fmt_pm(rec["cgr_mae_mean"], rec["cgr_mae_std"]), fmt(rec["cgr_rmse_mean"]),
            fmt(rec["mean_baseline_mae"]), fmt(rec["ratio_to_random"]),
            f"{fmt(rec['cgr_mae_forward'])} / {fmt(rec['cgr_mae_reverse'])}", worst,
            rec["status"]])
    return md_table([FOLD_NOUN[regime], "reactions", "test rows", "seeds",
                     "CGR MAE (± over seeds)", "CGR RMSE", "mean-baseline MAE",
                     "ratio to random", "MAE forward / reverse", "worst-5 rank", "status"], rows)


def write_tables(a: Analysis, out_dir: Path, only: set[str] | None = None) -> list[Path]:
    """Write summary, per-fold, headline, worst-reaction and sanity tables."""
    def want(name):
        return only is None or name in only

    paths = []
    if want("summary"):
        paths.append(write_csv(a.summary, out_dir / "summary.csv"))
        p = out_dir / "summary.md"
        p.write_text("# Summary of all regimes\n\nGenerated by `baseline/analysis/make_figures.py`; "
                     "do not edit.\n\n" + LEGEND + "\n" + summary_markdown(a.summary) + "\n")
        paths.append(p)
    if want("per_fold"):
        paths.append(write_csv(a.per_fold["lofo"], out_dir / "lofo_per_family.csv"))
        paths.append(write_csv(a.per_fold["loto"], out_dir / "loto_per_type.csv"))
    if want("headline"):
        p = out_dir / "headline.json"
        p.write_text(json.dumps(a.headline, indent=2) + "\n")
        paths.append(p)
    if want("worst_reactions"):
        paths.append(write_csv(a.worst, out_dir / "worst_reactions.csv"))
    if want("sanity"):
        paths.append(write_csv(a.sanity, out_dir / "sanity.csv"))
    return paths


TABLES = ("summary", "per_fold", "headline", "worst_reactions", "sanity")


# --------------------------------------------------------------------------------------------
# RESULTS.md
# --------------------------------------------------------------------------------------------
COVERAGE_NOTE = ("Coverage: each reaction in RDB7 has one reactant and at most three products, "
                 "so bimolecular radical reactions are almost absent; none of the numbers here "
                 "says anything about them.")
REVERSE_NOTE = ("Reverse barriers are the forward barrier minus the 298 K reaction enthalpy, not "
                "separate CCSD(T)-F12 barriers, and are therefore approximate.")

FIGURE_CAPTIONS = [
    ("parity_random", "Predicted against CCSD(T)-F12 barrier, random splits (test rows of all "
                      "random splits pooled, each predicted by the model of its own split)."),
    ("parity_scaffold", "Same for the scaffold splits."),
    ("per_fold_error_loto", "Left-out MAE per reaction type (mean over seeds, error bar = "
                            "standard deviation over seeds); grey marker: mean-barrier baseline "
                            "on the same split; line: random-split CGR MAE. Type IDs: "
                            "[loto_type_legend.md](figures/loto_type_legend.md)."),
    ("per_fold_error_lofo", "Same for leave-one-family-out."),
    ("error_vs_fold_size", "Left-out MAE against number of reactions in the fold."),
    ("error_histogram", "Cumulative distribution of absolute test errors per regime (all test "
                        "rows of all runs pooled)."),
    ("learning_curves", "Training and validation loss per epoch, one run per regime."),
    ("family_sizes", "Reactions per RMG family."),
    ("type_sizes", "Reactions per reaction type."),
]


def _headline_lines(h: dict[str, Any]) -> list[str]:
    def pm(d):
        if d is None:
            return "not available yet"
        return (f"{fmt_pm(d['mae_mean'], d['mae_std'])} kcal/mol (± over {d['std_over']}; "
                f"{d['n_runs_found']} of {fmt(d['n_runs_expected'], 0)} runs)")

    r = h["1_reproduction"]
    lines = [
        f"1. **Reproduction.** Random-split MAE: {pm(r['random'])}. The published 2.6 kcal/mol "
        "is not comparable: it is a scaffold-split result of the full model (pretraining, tuned "
        "hyperparameters, enthalpy input, 25-model ensemble). Scaffold-split MAE: "
        f"{pm(r['scaffold'])}, against 5.07 (default settings, first fold) and 4.07 kcal/mol "
        "(final model without transfer learning). Criterion fixed in advance: reproduced if at "
        f"most 5.57 kcal/mol; below 3.6 is a leakage warning. Verdict: **{r['verdict']}**. "
        "(The criterion refers to our scaffold splits; how the published values are reproduced on "
        "scaffold splits of atom-mapped reactants is described in the update at the start of the "
        "interpretation.)",
    ]
    parts = []
    for regime in FOLD_REGIMES:
        d = h["2_out_of_distribution"].get(regime)
        if d is None:
            parts.append(f"{regime.upper()}: not available yet")
            continue
        parts.append(
            f"{regime.upper()}: {pm(d['pooled_by_reactions'])} pooled over reactions, "
            f"{pm(d['averaged_over_folds'])} averaged over folds; fold MAE range "
            f"{fmt(d['fold_mae_min'])}–{fmt(d['fold_mae_max'])} kcal/mol")
    lines.append("2. **Out of distribution.** " + ". ".join(parts) + ".")
    g = h["3_gap_ratios"]
    lines.append(
        "3. **Gap** (mean CGR MAE of the regime / mean random-split CGR MAE). "
        f"LOTO/random: {fmt(g['loto_over_random_reactions'])} (pooled over reactions), "
        f"{fmt(g['loto_over_random_folds'])} (averaged over folds). LOFO/random: "
        f"{fmt(g['lofo_over_random_reactions'])}, {fmt(g['lofo_over_random_folds'])}.")
    mb = h["4_mean_baseline"]
    lines.append("4. **Mean-barrier baseline** (MAE): " + "; ".join(
        f"{k}: {fmt_pm(v['mae_mean'], v['mae_std']) if v else 'not available yet'}"
        for k, v in mb.items()) + " kcal/mol (fold regimes pooled over reactions).")
    rf = h["5_rate_factors"]
    cells = []
    for regime in REGIME_ORDER:
        v = rf[regime]["cgr"]
        cells.append(f"{regime}: " + ("not available yet" if v is None else
                                      f"{fmt_rf(v['rate_factor_300K'])} (300 K), "
                                      f"{fmt_rf(v['rate_factor_1000K'])} (1000 K)"))
    lines.append("5. **Rate factors** exp(MAE/RT) of the CGR MAE, assuming the pre-exponential "
                 "factor is unaffected: " + "; ".join(cells) + ".")
    d = h["duplicate_leakage"]
    lines.append(
        "\nDuplicate leakage: random (grouped) MAE "
        f"{fmt(d['random_mae_mean'])}, random (ungrouped) MAE "
        f"{fmt(d['random_ungrouped_mae_mean'])}, difference (ungrouped minus grouped) "
        f"{fmt(d['difference_ungrouped_minus_grouped'])} kcal/mol.")
    return lines


def run_report(a: Analysis) -> list[str]:
    lines = []
    for (regime, model), miss in a.missing.items():
        exp = a.expected.get(regime)
        if exp is None:
            lines.append(f"- {regime} / {model}: expected runs unknown "
                         f"(no {regime}_folds.csv in the results directory)")
            continue
        if not miss:
            continue
        if len(miss) == len(exp):
            lines.append(f"- {regime} / {model}: not available yet (0 of {len(exp)} runs)")
            continue
        by_fold: dict[Any, list[int]] = {}
        for f, s in miss:
            by_fold.setdefault(f, []).append(s)
        desc = "; ".join((f"{f}: seeds " if f is not None else "seeds ")
                         + ", ".join(map(str, s)) for f, s in by_fold.items())
        lines.append(f"- {regime} / {model}: {len(miss)} of {len(exp)} runs missing ({desc})")
    bad = a.runs[~a.runs["use"]]
    for r in bad.itertuples():
        err = f"; error: {r.error}" if isinstance(r.error, str) and r.error else ""
        lines.append(f"- run `{r.run}` not used: {r.problem}{err}")
    if a.ignored:
        lines.append(f"- ignored directories (not runs): {', '.join(f'`{n}`' for n in a.ignored)}")
    return lines


def results_markdown(a: Analysis, out_dir: Path, interpretation: Path | None) -> str:
    h = a.headline
    commits = h["git_commits"]
    out = ["# Baseline results", "",
           "Generated by `python baseline/analysis/make_figures.py` from the run folders in "
           "`baseline/runs/`. Do not edit this file; hand-written interpretation goes in "
           "`baseline/results/notes/interpretation.md`, which is included below.", "",
           f"Runs used: {h['runs_used']}. Git commit(s) of these runs: "
           + (", ".join(f"`{c}`" for c in commits) if commits else "none") + ".", "",
           "## Headline numbers", ""]
    out += _headline_lines(h)
    out += ["", "## Interpretation", ""]
    if interpretation is not None and interpretation.is_file():
        out += [interpretation.read_text().rstrip(), ""]
    else:
        out += ["<!-- INTERPRETATION: hand-written interpretation of the headline numbers goes "
                "in baseline/results/notes/interpretation.md -->", ""]
    out += ["## Summary of all regimes", "", LEGEND, summary_markdown(a.summary), "",
            "Full table: [summary.csv](summary.csv).", ""]
    for regime, fname in (("loto", "loto_per_type.csv"), ("lofo", "lofo_per_family.csv")):
        title = ("Leave one reaction type out, per type" if regime == "loto"
                 else "Leave one family out, per family")
        out += [f"## {title}", "",
                "Sorted by CGR MAE, largest first; the five largest are marked. Ratio to random "
                "= fold CGR MAE / mean random-split CGR MAE.", "",
                per_fold_markdown(a.per_fold[regime], regime), "",
                f"Full table: [{fname}]({fname}).", "",
                f"<!-- INTERPRETATION: {regime.upper()} per-fold results -->", ""]
    out += ["## Sanity checks", ""]
    if a.sanity.empty:
        out += ["No sanity runs found: not available yet.", ""]
    else:
        rows = [[r["run"], fmt(r["train_mae"]), fmt(r["val_mae"]), fmt(r["test_mae"]),
                 fmt(r["mean_baseline_test_mae"])] for r in a.sanity.to_dict("records")]
        out += [md_table(["run", "train MAE", "val MAE", "test MAE",
                          "mean-baseline test MAE (same split)"], rows), ""]
    out += ["## Worst reactions", "",
            "The 20 test rows with the largest absolute error in the random and LOTO regimes "
            "(error averaged over the runs that test the row): "
            "[worst_reactions.csv](worst_reactions.csv) (with SMILES when the reactions file is "
            "available). The five largest of "
            "each:", ""]
    if a.worst.empty:
        out += ["Not available yet.", ""]
    else:
        top = a.worst[a.worst["rank"] <= 5]
        rows = [[r["regime"], r["rank"], r["row_id"], r["family"], r["rxn_type"], r["direction"],
                 fmt(r["true"]), fmt(r["predicted_mean"]), fmt(r["abs_error_mean"]), r["n_runs"]]
                for r in top.to_dict("records")]
        out += [md_table(["regime", "rank", "row", "family", "type", "direction",
                          "reference", "predicted (mean)", "abs. error (mean)", "runs"], rows),
                ""]
    if a.reactions is None:
        out += ["SMILES are missing because `common/data/processed/reactions.csv` was not "
                "found.", ""]
    out += ["## Figures", ""]
    fig_dir = out_dir / "figures"
    any_fig = False
    for name, caption in FIGURE_CAPTIONS:
        if (fig_dir / f"{name}.png").is_file():
            out += [f"![{name}](figures/{name}.png)", "", f"*{caption}*", ""]
            any_fig = True
        else:
            out += [f"- `{name}`: not available yet.", ""]
    if not any_fig:
        out += ["No figures yet.", ""]
    out += ["## Notes", "", f"- {COVERAGE_NOTE}", f"- {REVERSE_NOTE}",
            "- All numbers are recomputed from each run's `predictions.csv`.", ""]
    out += ["## Missing, failed or incomplete runs", ""]
    rep = run_report(a)
    out += rep if rep else ["None: every expected run is present and completed."]
    out += [""]
    if a.messages:
        out += ["## Warnings", ""] + [f"- {m}" for m in a.messages] + [""]
    return "\n".join(out)


def write_results_md(a: Analysis, out_dir: Path, interpretation: Path | None) -> Path:
    p = out_dir / "RESULTS.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(results_markdown(a, out_dir, interpretation))
    return p
