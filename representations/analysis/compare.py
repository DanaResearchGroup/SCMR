"""Compare reaction representations on the frozen splits: tables, figures and COMPARISON.md.

    python representations/analysis/compare.py

Reads every completed run in ``baseline/runs`` (models ``cgr`` and ``mean``) and in
``representations/runs`` (models ``two_graph``, ``mapped_difference`` and ``fp``), recomputes every metric from the
``predictions.csv`` files with the functions of ``baseline/analysis/make_tables.py`` (so the
definitions are those of ``baseline/results/RESULTS.md``), and writes to
``representations/results``:

    summary.csv            MAE and RMSE per regime, model, pooling and direction
    loto_per_type.csv      per left-out reaction type, all models, differences to the CGR
    lofo_per_family.csv    same per left-out RMG family
    training.csv           best epoch and end-of-training loss ratios per model and regime
    agreement.csv          do the models fail on the same test rows?
    decision.json          the quantities and verdicts of the decision rule in ../README.md
    figures/               regime_summary and loto_per_type_models (PDF and PNG)
    COMPARISON.md          generated report (do not edit; notes/interpretation.md is included)

The script works on incomplete sets of runs: every table states how many runs it used, and a
verdict of the decision rule is given only when all expected runs of both models exist.
Energies are in kcal/mol.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "baseline" / "src", REPO_ROOT / "baseline" / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import make_tables as mt  # noqa: E402

MODELS = ("cgr", "mapped_difference", "two_graph", "fp", "mean")
NEW_MODELS = ("mapped_difference", "two_graph", "fp")
MODEL_LABELS = {"cgr": "CGR", "mapped_difference": "mapped difference", "two_graph": "two graphs",
                "fp": "fingerprint", "mean": "mean barrier"}
# Pairs (model, reference) for the paired differences and the decision rule; the rule gives a
# verdict for the first three, the fingerprint pair is descriptive.
PAIRS = (("two_graph", "cgr"), ("mapped_difference", "cgr"), ("mapped_difference", "two_graph"),
         ("fp", "cgr"))
VERDICT_PAIRS = PAIRS[:3]
REGIMES = ("random", "scaffold", "lofo", "loto")
EXPECTED_RUNS = {"random": 5, "scaffold": 5, "lofo": 12, "loto": 69}
N_LOTO_TYPES = 23

# Decision rule (representations/README.md).
MIN_ABS_DIFFERENCE = 0.5     # kcal/mol, rule 1
ALPHA = 0.05                 # Wilcoxon signed-rank, rule 1
MIN_GAP_DIFFERENCE = 0.15    # rule 2
MIN_RANDOM_DIFFERENCE = 0.5  # kcal/mol, rule 5

# Figures: one fixed colour and marker per model (never colour alone).
# Blue, orange and aqua are slots 1 to 3 of the categorical palette of baseline/analysis/style.py;
# the plum is its fourth colour (all pairs checked there for colour-vision deficiencies).
MODEL_COLORS = {"cgr": "#257de0", "two_graph": "#f47230", "fp": "#00b894",
                "mapped_difference": "#8a1f6e", "mean": "#8c8c8c"}
MODEL_MARKERS = {"cgr": "o", "two_graph": "s", "fp": "D", "mapped_difference": "^", "mean": "|"}


def model_of(config_stem: str) -> str | None:
    if config_stem == "mean":
        return "mean"
    for model in ("cgr", "two_graph", "mapped_difference", "fp"):
        if config_stem.startswith(model + "_"):
            return model
    return None


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load_runs(run_dirs: list[Path]) -> tuple[pd.DataFrame, list[str]]:
    """Usable runs of the compared models in the given run directories."""
    frames, messages = [], []
    for d in run_dirs:
        runs, _ = mt.discover_runs(d)
        frames.append(runs)
    runs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=mt._RUN_COLUMNS)
    runs["model"] = [model_of(c) for c in runs["config"]]
    runs = runs[runs["model"].notna() & runs["regime"].isin(REGIMES)].copy()
    for r in runs[(runs["status"] != "completed") | ~runs["has_predictions"]].itertuples():
        messages.append(f"run {r.run}: status {r.status}; not used")
    runs = runs[(runs["status"] == "completed") & runs["has_predictions"]].copy()
    dup = runs.duplicated(["model", "regime", "split_name"], keep="first")
    for r in runs[dup].itertuples():
        messages.append(f"run {r.run}: second run of the same model and split; not used")
    runs = runs[~dup].copy()
    runs["use"] = True
    return runs.reset_index(drop=True), messages


def load_test_rows(runs: pd.DataFrame, messages: list[str]) -> pd.DataFrame:
    preds = mt.load_predictions(runs, None, messages)
    test = preds[preds["split"] == "test"].copy()
    test["fold"] = test["fold"].where(test["fold"].notna(), None)
    return test


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------
def summary_table(test: pd.DataFrame, rm: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime in REGIMES:
        for model in MODELS:
            n_found = int(((runs["regime"] == regime) & (runs["model"] == model)).sum())
            for direction in mt.DIRECTIONS:
                for rec in mt.aggregate(test, rm, regime, model, direction):
                    rows.append({"regime": regime, "model": model, "direction": direction,
                                 "n_runs_found": n_found, "n_runs_expected": EXPECTED_RUNS[regime],
                                 **rec})
    cols = ["regime", "model", "pooling", "direction", "n_runs_found", "n_runs_expected",
            "n_replicates", "std_over", "n_test_rows_per_replicate", "mae_mean", "mae_std",
            "rmse_mean", "rmse_std", "within_1", "within_2", "within_5", "fold_mae_min",
            "fold_mae_max"]
    df = pd.DataFrame(rows, columns=cols)
    random = {m: _value(df, "random", m) for m in MODELS}
    df["ratio_to_random"] = [
        r.mae_mean / random[r.model] if random.get(r.model) else np.nan for r in df.itertuples()]
    return df


def _row(summary: pd.DataFrame, regime: str, model: str, pooling: str | None = None,
         direction: str = "all") -> pd.Series | None:
    if pooling is None:
        pooling = "per split" if regime in mt.SPLIT_REGIMES else "reactions"
    s = summary[(summary["regime"] == regime) & (summary["model"] == model)
                & (summary["pooling"] == pooling) & (summary["direction"] == direction)]
    return None if s.empty else s.iloc[0]


def _value(summary, regime, model, pooling=None, direction="all", col="mae_mean") -> float | None:
    r = _row(summary, regime, model, pooling, direction)
    return None if r is None or pd.isna(r[col]) else float(r[col])


def per_fold_table(rm: pd.DataFrame, regime: str, summary: pd.DataFrame,
                   fold_info: pd.DataFrame | None) -> pd.DataFrame:
    """One row per left-out fold: MAE of every model (mean and s.d. over seeds), differences."""
    r = rm[(rm["regime"] == regime) & (rm["direction"] == "all")]
    if r.empty:
        return pd.DataFrame()
    out = None
    for model in MODELS:
        g = r[r["model"] == model].groupby("fold")["mae"]
        part = pd.DataFrame({f"{model}_mae": g.mean(), f"{model}_mae_std": g.std(ddof=1),
                             f"{model}_n_seeds": g.size()})
        out = part if out is None else out.join(part, how="outer")
    out = out.reset_index()
    n_rows = r.groupby("fold")["n"].first().rename("n_test_rows")
    out = out.merge(n_rows, on="fold", how="left")
    for model, ref in PAIRS:
        # Paired difference: only seeds that both models have.
        both = r[r["model"].isin([model, ref])].pivot_table(
            index=["fold", "seed"], columns="model", values="mae")
        if model in both.columns and ref in both.columns:
            diff = (both[model] - both[ref]).dropna().groupby("fold").mean()
            out[f"{model}_minus_{ref}"] = out["fold"].map(diff)
        else:
            out[f"{model}_minus_{ref}"] = np.nan
    for model in ("cgr", *NEW_MODELS):
        own_random = _value(summary, "random", model)
        out[f"{model}_ratio_to_random"] = out[f"{model}_mae"] / own_random if own_random else np.nan
    if fold_info is not None:
        out = out.merge(fold_info, on="fold", how="left")
    return out.sort_values("cgr_mae", ascending=False, na_position="last").reset_index(drop=True)


def read_fold_info(baseline_results: Path, regime: str) -> pd.DataFrame | None:
    path = baseline_results / f"{regime}_folds.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    key = "rxn_type" if regime == "loto" else "family"
    if key not in df.columns:
        return None
    keep = {key: "fold", "rxn_type_key": "type_key", "n_reactions": "n_reactions"}
    keep = {k: v for k, v in keep.items() if k in df.columns}
    return df[list(keep)].rename(columns=keep)


def training_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Best epoch and end-of-training loss ratios from the learning curves."""
    rows = []
    for r in runs[runs["model"].isin(["cgr", *NEW_MODELS])].itertuples():
        path = Path(r.path) / "learning_curve.csv"
        if not path.is_file():
            continue
        lc = pd.read_csv(path).dropna(subset=["val_loss"])
        if len(lc) < 11:
            continue
        best = int(lc.loc[lc["val_loss"].idxmin(), "epoch"])
        last, before = lc.iloc[-1], lc.iloc[-11]
        rows.append({"model": r.model, "regime": r.regime, "run": r.run, "epochs": len(lc),
                     "best_epoch": best,
                     "train_loss_last_over_10_before": last["train_loss"] / before["train_loss"],
                     "best_val_over_val_10_before": lc["val_loss"].min() / before["val_loss"],
                     "last_train_loss": last["train_loss"], "best_val_loss": lc["val_loss"].min()})
    per_run = pd.DataFrame(rows)
    if per_run.empty:
        return per_run
    g = per_run.groupby(["model", "regime"], sort=False)
    out = g.agg(n_runs=("run", "size"), epochs=("epochs", "median"),
                median_best_epoch=("best_epoch", "median"),
                n_best_epoch_40_or_later=("best_epoch", lambda s: int((s >= 40).sum())),
                train_loss_last_over_10_before=("train_loss_last_over_10_before", "median"),
                best_val_over_val_10_before=("best_val_over_val_10_before", "median"),
                median_last_train_loss=("last_train_loss", "median"),
                median_best_val_loss=("best_val_loss", "median")).reset_index()
    order = {m: i for i, m in enumerate(MODELS)}
    rorder = {r: i for i, r in enumerate(REGIMES)}
    return out.sort_values(["model", "regime"], key=lambda s: s.map({**order, **rorder})).reset_index(drop=True)


def agreement_table(test: pd.DataFrame) -> pd.DataFrame:
    """Row-level comparison of each pair of models on the rows both predicted.

    For every regime and seed the test rows of the two models are joined on (split, row);
    the numbers are means over seeds (or splits). ``corr_signed_error`` is the Pearson
    correlation of the signed errors; ``mae_average_of_both`` is the MAE of the mean of the
    two predictions (lower than both MAEs only if the errors are partly independent).
    """
    rows = []
    cols = ["regime", "fold", "seed", "row_id", "true", "predicted"]
    for model, ref in PAIRS:
        cgr = test.loc[test["model"] == ref, cols]
        other = test.loc[test["model"] == model, cols]
        for regime in REGIMES:
            a = cgr[cgr["regime"] == regime]
            b = other[other["regime"] == regime]
            if a.empty or b.empty:
                continue
            keys = ["seed", "row_id"] + (["fold"] if regime in mt.FOLD_REGIMES else [])
            j = a.merge(b, on=keys, suffixes=("_cgr", "_new"))
            if j.empty:
                continue
            per_seed = []
            for _, g in j.groupby("seed"):
                e_c = g["predicted_cgr"] - g["true_cgr"]
                e_n = g["predicted_new"] - g["true_cgr"]
                avg = (g["predicted_cgr"] + g["predicted_new"]) / 2 - g["true_cgr"]
                per_seed.append({
                    "n_rows": len(g), "mae_reference": e_c.abs().mean(), "mae_model": e_n.abs().mean(),
                    "mae_average_of_both": avg.abs().mean(),
                    "share_rows_model_better": float((e_n.abs() < e_c.abs()).mean()),
                    "corr_signed_error": float(np.corrcoef(e_c, e_n)[0, 1]),
                })
            m = pd.DataFrame(per_seed).mean()
            rows.append({"model": model, "reference": ref, "regime": regime,
                         "n_replicates": len(per_seed), **m.to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Decision rule
# --------------------------------------------------------------------------------------------
def _se(std: float, n: int) -> float:
    return std / math.sqrt(n) if n and n > 1 and np.isfinite(std) else float("nan")


def gap(summary: pd.DataFrame, model: str) -> dict | None:
    """G = pooled LOTO MAE / mean random-split MAE with its propagated standard error."""
    loto, rnd = _row(summary, "loto", model), _row(summary, "random", model)
    if loto is None or rnd is None:
        return None
    g = float(loto["mae_mean"] / rnd["mae_mean"])
    rel = math.sqrt((_se(loto["mae_std"], int(loto["n_replicates"])) / loto["mae_mean"]) ** 2
                    + (_se(rnd["mae_std"], int(rnd["n_replicates"])) / rnd["mae_mean"]) ** 2)
    return {"gap": g, "se": g * rel, "loto_mae": float(loto["mae_mean"]),
            "loto_mae_std": float(loto["mae_std"]), "random_mae": float(rnd["mae_mean"]),
            "random_mae_std": float(rnd["mae_std"])}


def decision(summary: pd.DataFrame, per_type: pd.DataFrame, runs: pd.DataFrame,
             model: str = "two_graph", reference: str = "cgr") -> dict:
    """Quantities and verdicts of the decision rule for ``model`` against ``reference``."""
    from scipy.stats import wilcoxon

    n_runs = {m: {r: int(((runs["model"] == m) & (runs["regime"] == r)).sum())
                  for r in ("random", "loto")} for m in (reference, model)}
    complete = all(n_runs[m][r] == EXPECTED_RUNS[r] for m in n_runs for r in n_runs[m])
    out: dict = {"model": model, "reference": reference, "runs_found": n_runs,
                 "runs_expected": {r: EXPECTED_RUNS[r] for r in ("random", "loto")},
                 "complete": complete,
                 "thresholds": {"min_abs_difference": MIN_ABS_DIFFERENCE, "alpha": ALPHA,
                                "min_gap_difference": MIN_GAP_DIFFERENCE,
                                "min_random_difference": MIN_RANDOM_DIFFERENCE}}
    g_new, g_ref = gap(summary, model), gap(summary, reference)
    diff_col = f"{model}_minus_{reference}"
    if g_new is None or g_ref is None or per_type.empty or diff_col not in per_type:
        out["verdicts"] = None
        return out

    # Rule 1
    d = g_new["loto_mae"] - g_ref["loto_mae"]
    diffs = per_type[diff_col].dropna().to_numpy(float)
    if len(diffs) >= 6 and np.any(diffs != 0):
        stat, p = wilcoxon(diffs, alternative="two-sided")
        stat, p = float(stat), float(p)
    else:
        stat, p = float("nan"), float("nan")
    differ = bool(abs(d) >= MIN_ABS_DIFFERENCE and np.isfinite(p) and p < ALPHA)
    out["rule1"] = {
        "pooled_loto_mae": {model: g_new["loto_mae"], reference: g_ref["loto_mae"]},
        "difference": d, "n_types": int(len(diffs)),
        "n_types_model_lower": int((diffs < 0).sum()), "n_types_model_higher": int((diffs > 0).sum()),
        "median_per_type_difference": float(np.median(diffs)) if len(diffs) else float("nan"),
        "wilcoxon_statistic": stat, "wilcoxon_p": p, "differ": differ,
    }
    # Rule 2
    dg = g_new["gap"] - g_ref["gap"]
    se = math.sqrt(g_new["se"] ** 2 + g_ref["se"] ** 2)
    gaps_differ = bool(abs(dg) >= MIN_GAP_DIFFERENCE and abs(dg) > 2 * se)
    out["rule2"] = {"gap": {model: g_new["gap"], reference: g_ref["gap"]},
                    "gap_se": {model: g_new["se"], reference: g_ref["se"]},
                    "random_mae": {model: g_new["random_mae"], reference: g_ref["random_mae"]},
                    "difference": dg, "difference_se": se, "differ": gaps_differ}
    # Rule 5 (in distribution)
    dr = g_new["random_mae"] - g_ref["random_mae"]
    se_r = math.sqrt(_se(g_new["random_mae_std"], 5) ** 2 + _se(g_ref["random_mae_std"], 5) ** 2)
    random_differ = bool(abs(dr) >= MIN_RANDOM_DIFFERENCE and abs(dr) > 2 * se_r)
    out["rule5"] = {"random_mae": {model: g_new["random_mae"], reference: g_ref["random_mae"]},
                    "difference": dr, "difference_se": se_r, "differ": random_differ}
    if not complete:
        out["verdicts"] = None
        return out

    name, ref_name = MODEL_LABELS[model], MODEL_LABELS[reference]
    if not differ:
        v1 = (f"No detectable difference on unseen reaction types: {name} {g_new['loto_mae']:.2f} "
              f"against {ref_name} {g_ref['loto_mae']:.2f} (difference {d:+.2f}, Wilcoxon p = {p:.3g}).")
    else:
        v1 = (f"{name} is {'worse' if d > 0 else 'better'} than {ref_name} on unseen reaction types: "
              f"{g_new['loto_mae']:.2f} against {g_ref['loto_mae']:.2f} (difference {d:+.2f}, "
              f"Wilcoxon p = {p:.3g}).")
    if not gaps_differ:
        v2 = (f"The generalisation gaps do not differ: {g_new['gap']:.2f} against "
              f"{g_ref['gap']:.2f} (difference {dg:+.2f}, standard error {se:.2f}).")
    else:
        v2 = (f"The generalisation gap of {name} is {'larger' if dg > 0 else 'smaller'}: "
              f"{g_new['gap']:.2f} against {g_ref['gap']:.2f} (difference {dg:+.2f}, standard "
              f"error {se:.2f}).")
    if gaps_differ and dg < 0 and not (differ and d < 0):
        v3 = (f"The smaller gap of {name} is the consequence of its larger in-distribution error "
              f"({g_new['random_mae']:.2f} against {g_ref['random_mae']:.2f} on random splits), "
              "not of better predictions for unseen reaction types.")
    elif gaps_differ and dg < 0:
        v3 = f"The smaller gap of {name} comes with a lower error on unseen reaction types."
    else:
        v3 = "Rule 3 does not apply (the gap of the new model is not smaller)."
    if not random_differ:
        v5 = (f"No detectable difference in distribution: {name} {g_new['random_mae']:.2f} against "
              f"{ref_name} {g_ref['random_mae']:.2f} on random splits (difference {dr:+.2f}, "
              f"standard error {se_r:.2f}).")
    else:
        v5 = (f"{name} is {'worse' if dr > 0 else 'better'} than {ref_name} in distribution: "
              f"{g_new['random_mae']:.2f} against {g_ref['random_mae']:.2f} on random splits "
              f"(difference {dr:+.2f}, standard error {se_r:.2f}).")
    out["verdicts"] = {"rule1": v1, "rule2": v2, "rule3": v3, "rule5": v5}
    return out


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def fig_regime_summary(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Test MAE of every model in every regime (mean, s.d. as error bar)."""
    import style
    from matplotlib.lines import Line2D

    fig, ax = style.figure(style.FULL_WIDTH_CM, 6.5)
    labels = {"random": "Random", "scaffold": "Scaffold", "lofo": "Left-out family",
              "loto": "Left-out reaction type"}
    offsets = {"cgr": -0.3, "mapped_difference": -0.15, "two_graph": 0.0, "fp": 0.15, "mean": 0.3}
    handles = []
    for model in MODELS:
        xs, ys, es = [], [], []
        for i, regime in enumerate(REGIMES):
            r = _row(summary, regime, model)
            if r is None:
                continue
            xs.append(i + offsets[model])
            ys.append(r["mae_mean"])
            es.append(0.0 if pd.isna(r["mae_std"]) else r["mae_std"])
        if not xs:
            continue
        c = MODEL_COLORS[model]
        if model == "mean":
            ax.scatter(xs, ys, marker="_", s=60, color=c, linewidths=1.4, zorder=3)
            handles.append(Line2D([], [], marker="_", linestyle="none", markersize=7, color=c,
                                  markeredgewidth=1.4, label=MODEL_LABELS[model]))
        else:
            ax.errorbar(xs, ys, yerr=es, fmt=MODEL_MARKERS[model], markersize=4.5, color=c,
                        ecolor=style.TEXT_SECONDARY, elinewidth=0.6, capsize=1.5,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            handles.append(Line2D([], [], marker=MODEL_MARKERS[model], linestyle="none",
                                  markersize=4.5, color=c, label=MODEL_LABELS[model]))
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=style.MIN_FONT_PT,
                            color=style.TEXT_PRIMARY)
    ax.set_xticks(range(len(REGIMES)), [labels[r] for r in REGIMES])
    ax.set_xlim(-0.5, len(REGIMES) - 0.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("Test MAE (kcal/mol)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=len(handles),
              handletextpad=0.3, columnspacing=1.4)
    return style.save(fig, out_dir, "regime_summary")


def fig_loto_per_type(per_type: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Left-out MAE per reaction type for every model, types sorted by the CGR MAE."""
    import style
    from matplotlib.lines import Line2D

    df = per_type[per_type["cgr_mae"].notna()].iloc[::-1].reset_index(drop=True)
    fig, ax = style.figure(style.FULL_WIDTH_CM, 0.42 * len(df) + 2.2)
    y = np.arange(len(df))
    handles = []
    for model in MODELS:
        col = f"{model}_mae"
        if col not in df or df[col].notna().sum() == 0:
            continue
        c = MODEL_COLORS[model]
        if model == "mean":
            ax.scatter(df[col], y, marker="|", s=40, color=c, linewidths=1.2, zorder=2)
            handles.append(Line2D([], [], marker="|", linestyle="none", markersize=6, color=c,
                                  markeredgewidth=1.2, label=MODEL_LABELS[model]))
            continue
        err = df[f"{model}_mae_std"].fillna(0)
        ax.errorbar(df[col], y, xerr=err, fmt=MODEL_MARKERS[model], markersize=4, color=c,
                    ecolor=c, elinewidth=0.6, capsize=0, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=3 if model == "cgr" else 4)
        handles.append(Line2D([], [], marker=MODEL_MARKERS[model], linestyle="none",
                              markersize=4, color=c, label=MODEL_LABELS[model]))
    labels = [f"{r.fold}  ({int(r.n_reactions)})" if "n_reactions" in df and pd.notna(r.n_reactions)
              else str(r.fold) for r in df.itertuples()]
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.set_xlim(0, None)
    ax.set_xlabel("Test MAE on the left-out reaction type (kcal/mol)")
    ax.set_ylabel("Reaction type (number of reactions)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
              handletextpad=0.3, columnspacing=1.4)
    return style.save(fig, out_dir, "loto_per_type_models")


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def _pm(mean, std, nd=2) -> str:
    if mean is None or pd.isna(mean):
        return ""
    return f"{mean:.{nd}f}" if std is None or pd.isna(std) else f"{mean:.{nd}f} ± {std:.{nd}f}"


def _f(v, nd=2, sign=False) -> str:
    if v is None or pd.isna(v):
        return ""
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def write_report(out_dir: Path, summary, per_type, per_family, training, agreement, dec_all,
                 runs, messages, figures) -> Path:
    md = mt.md_table
    lines = ["# Reaction representations: results", "",
             "Generated by `python representations/analysis/compare.py` from the run folders in "
             "`baseline/runs` (CGR, mean barrier) and `representations/runs` (mapped "
             "difference, two graphs, fingerprint). Do not edit this file; hand-written interpretation goes in "
             "`representations/results/notes/interpretation.md`, which is included below. "
             "Design and decision rule: [../README.md](../README.md).", ""]
    counts = runs.groupby(["model", "regime"]).size()
    rows = [[MODEL_LABELS[m]] + [f"{int(counts.get((m, r), 0))}/{EXPECTED_RUNS[r]}" for r in REGIMES]
            for m in MODELS]
    lines += ["Completed runs used (found / expected):", "", md(["model", *REGIMES], rows), ""]

    lines += ["## Decision rule", ""]
    for dec in dec_all:
        m, ref = dec["model"], dec["reference"]
        name, ref_name = MODEL_LABELS[m], MODEL_LABELS[ref]
        descriptive = (m, ref) not in VERDICT_PAIRS
        lines += [f"### {name} against {ref_name}"
                  + (" (descriptive; the rule gives no verdict for this model)" if descriptive else ""), ""]
        if "rule1" not in dec:
            lines += ["Not available yet (runs missing).", ""]
            continue
        r1, r2, r5 = dec["rule1"], dec["rule2"], dec["rule5"]
        if not dec["complete"]:
            found = ", ".join(f"{MODEL_LABELS[k]} {v['random']} random and {v['loto']} LOTO"
                              for k, v in dec["runs_found"].items())
            lines += [f"**Runs incomplete ({found}; expected {EXPECTED_RUNS['random']} and "
                      f"{EXPECTED_RUNS['loto']}): the numbers below use the runs found so far and "
                      "are not comparable yet.**", ""]
        lines += [
            f"- Pooled LOTO MAE: {name} {r1['pooled_loto_mae'][m]:.2f}, {ref_name} "
            f"{r1['pooled_loto_mae'][ref]:.2f}; difference D = {r1['difference']:+.2f} "
            f"(threshold {MIN_ABS_DIFFERENCE}).",
            f"- Per type ({r1['n_types']} types): {name} lower on {r1['n_types_model_lower']}, "
            f"higher on {r1['n_types_model_higher']}; median difference "
            f"{r1['median_per_type_difference']:+.2f}; Wilcoxon signed-rank p = "
            f"{r1['wilcoxon_p']:.3g}.",
            f"- Random-split MAE: {name} {r5['random_mae'][m]:.2f}, {ref_name} "
            f"{r5['random_mae'][ref]:.2f}; difference {r5['difference']:+.2f} (s.e. "
            f"{r5['difference_se']:.2f}, threshold {MIN_RANDOM_DIFFERENCE}).",
            f"- Gap G (LOTO / random): {name} {r2['gap'][m]:.2f} (s.e. {r2['gap_se'][m]:.2f}), "
            f"{ref_name} {r2['gap'][ref]:.2f} (s.e. {r2['gap_se'][ref]:.2f}); difference "
            f"{r2['difference']:+.2f} (s.e. {r2['difference_se']:.2f}, threshold "
            f"{MIN_GAP_DIFFERENCE}).",
        ]
        if descriptive or dec["verdicts"] is None:
            lines += [""]
        else:
            v = dec["verdicts"]
            lines += ["", f"- Rule 1: **{v['rule1']}**", f"- Rule 2: **{v['rule2']}**",
                      f"- Rule 3: {v['rule3']}", f"- Rule 5: **{v['rule5']}**", ""]

    notes = out_dir / "notes" / "interpretation.md"
    if notes.is_file():
        lines += ["## Interpretation", "", notes.read_text().strip(), ""]

    lines += ["## All regimes", "",
              "Test MAE and RMSE in kcal/mol. random, scaffold: mean ± s.d. over 5 splits. lofo, "
              "loto: test rows of all folds of a seed pooled (\"reactions\") or per-fold values "
              "averaged (\"folds\"), mean ± s.d. over 3 seeds. Ratio = MAE / random-split MAE of "
              "the same model.", ""]
    rows = []
    for regime in REGIMES:
        for pooling in (("per split",) if regime in mt.SPLIT_REGIMES else ("reactions", "folds")):
            for model in MODELS:
                r = _row(summary, regime, model, pooling)
                if r is None:
                    continue
                fwd = _value(summary, regime, model, pooling, "forward")
                rev = _value(summary, regime, model, pooling, "reverse")
                rows.append([regime, pooling, MODEL_LABELS[model],
                             f"{int(r['n_runs_found'])}/{int(r['n_runs_expected'])}",
                             _pm(r["mae_mean"], r["mae_std"]), _pm(r["rmse_mean"], r["rmse_std"]),
                             _f(r["ratio_to_random"]), f"{_f(fwd)} / {_f(rev)}",
                             (f"{_f(r['fold_mae_min'])}–{_f(r['fold_mae_max'])}"
                              if pd.notna(r["fold_mae_min"]) else "")])
    lines += [md(["regime", "pooling", "model", "runs", "MAE", "RMSE", "ratio to random",
                  "MAE forward / reverse", "fold MAE range"], rows), ""]

    shown = [m for m in MODELS if (runs["model"] == m).any()]
    pairs = [(m, ref) for m, ref in PAIRS if m in shown and ref in shown]
    for regime, table, noun in (("loto", per_type, "reaction type"), ("lofo", per_family, "family")):
        if table.empty:
            continue
        lines += [f"## Left-out {noun}: per fold", "",
                  "MAE in kcal/mol, mean ± s.d. over seeds; sorted by the CGR MAE. Differences "
                  "are paired over seeds (first model minus second; negative = first model "
                  "better).", ""]
        rows = []
        for _, r in table.iterrows():
            name = r["fold"]
            if regime == "loto" and pd.notna(r.get("type_key")):
                name = f"{r['fold']} (`{r['type_key']}`)"
            n = r.get("n_reactions")
            row = [name, "" if n is None or pd.isna(n) else int(n)]
            for m in shown:
                row.append(_f(r[f"{m}_mae"]) if m == "mean" else _pm(r[f"{m}_mae"], r[f"{m}_mae_std"]))
            row += [_f(r[f"{m}_minus_{ref}"], sign=True) for m, ref in pairs]
            rows.append(row)
        header = ([noun, "reactions"] + [MODEL_LABELS[m] for m in shown]
                  + [f"{MODEL_LABELS[m]} − {MODEL_LABELS[ref]}" for m, ref in pairs])
        lines += [md(header, rows), ""]

    if not agreement.empty:
        lines += ["## Do the models fail on the same reactions?", "",
                  "Pairs of models on the same test rows (mean over seeds or splits). \"Average "
                  "of both\" is the MAE of the mean of the two predictions; it is below both "
                  "MAEs only if the errors are partly independent.", ""]
        rows = [[MODEL_LABELS[r.model], MODEL_LABELS[r.reference], r.regime, f"{r.n_rows:.0f}",
                 _f(r.mae_model), _f(r.mae_reference), _f(r.mae_average_of_both),
                 f"{100 * r.share_rows_model_better:.0f} %", _f(r.corr_signed_error)]
                for r in agreement.itertuples()]
        lines += [md(["model", "reference", "regime", "test rows", "model MAE", "reference MAE",
                      "average of both", "rows where the model is closer",
                      "correlation of signed errors"], rows), ""]

    if not training.empty:
        lines += ["## Training budget", "",
                  "From the learning curves (50 epochs, epochs numbered from 0). The loss is the "
                  "MSE on standard-scaled barriers.", ""]
        rows = [[MODEL_LABELS[r.model], r.regime, r.n_runs, f"{r.median_best_epoch:.0f}",
                 f"{r.n_best_epoch_40_or_later}/{r.n_runs}",
                 _f(r.train_loss_last_over_10_before), _f(r.best_val_over_val_10_before),
                 f"{r.median_last_train_loss:.3g}", f"{r.median_best_val_loss:.3g}"]
                for r in training.itertuples()]
        lines += [md(["model", "regime", "runs", "median best epoch", "best epoch ≥ 40",
                      "train loss, last / 10 epochs before", "best val loss / val loss 10 epochs before the end",
                      "median final train loss", "median best val loss"], rows), ""]

    if figures:
        lines += ["## Figures", ""]
        captions = {
            "regime_summary": "Test MAE per split regime and model (error bars: s.d. over splits "
                              "or seeds; left-out regimes pooled over reactions).",
            "loto_per_type_models": "Test MAE on each left-out reaction type (mean over seeds, "
                                    "bar = s.d. over seeds), sorted by the CGR MAE.",
        }
        for name in figures:
            lines += [f"![{name}](figures/{name}.png)", "", f"*{captions[name]}*", ""]

    lines += ["## Runs not used", ""]
    lines += [f"- {m}" for m in messages] or ["None."]
    lines.append("")
    path = out_dir / "COMPARISON.md"
    path.write_text("\n".join(lines))
    return path


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------
def analyse(run_dirs: list[Path], baseline_results: Path):
    runs, messages = load_runs(run_dirs)
    test = load_test_rows(runs, messages)
    rm = mt.run_metrics(test)
    summary = summary_table(test, rm, runs)
    per_type = per_fold_table(rm, "loto", summary, read_fold_info(baseline_results, "loto"))
    per_family = per_fold_table(rm, "lofo", summary, read_fold_info(baseline_results, "lofo"))
    training = training_table(runs)
    agreement = agreement_table(test)
    dec_all = [decision(summary, per_type, runs, model, ref) for model, ref in PAIRS]
    return runs, messages, summary, per_type, per_family, training, agreement, dec_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dirs", nargs="+", type=Path,
                    default=[REPO_ROOT / "baseline" / "runs", REPO_ROOT / "representations" / "runs"])
    ap.add_argument("--baseline-results", type=Path, default=REPO_ROOT / "baseline" / "results")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "representations" / "results")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    runs, messages, summary, per_type, per_family, training, agreement, dec_all = analyse(
        args.run_dirs, args.baseline_results)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    per_type.to_csv(out / "loto_per_type.csv", index=False, float_format="%.6g")
    per_family.to_csv(out / "lofo_per_family.csv", index=False, float_format="%.6g")
    training.to_csv(out / "training.csv", index=False, float_format="%.6g")
    agreement.to_csv(out / "agreement.csv", index=False, float_format="%.6g")
    (out / "decision.json").write_text(json.dumps(dec_all, indent=2, allow_nan=True) + "\n")
    figures = []
    if not args.no_figures:
        if not summary.empty:
            fig_regime_summary(summary, out / "figures")
            figures.append("regime_summary")
        if not per_type.empty and per_type["cgr_mae"].notna().any():
            fig_loto_per_type(per_type, summary, out / "figures")
            figures.append("loto_per_type_models")
    path = write_report(out, summary, per_type, per_family, training, agreement, dec_all, runs,
                        messages, figures)
    print(f"wrote {path}")
    for dec in dec_all:
        if dec.get("verdicts") and (dec["model"], dec["reference"]) in VERDICT_PAIRS:
            for v in dec["verdicts"].values():
                print(f"  {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
