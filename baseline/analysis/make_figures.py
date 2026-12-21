"""Make every table and figure of the baseline report from the saved runs.

Run from the repository root:

    python baseline/analysis/make_figures.py                     # everything
    python baseline/analysis/make_figures.py --only summary parity_random

One command regenerates, in this order:

1. tables (make_tables.py): summary.csv/.md, lofo_per_family.csv, loto_per_type.csv,
   headline.json, worst_reactions.csv, sanity.csv;
2. figures: <out-dir>/figures/<name>.pdf and <name>.png (300 dpi), one function per figure
   registered in FIGURES;
3. RESULTS.md, which embeds the tables, the figures and the list of missing or failed runs, and
   includes the hand-written file notes/interpretation.md if it exists.

Inputs: run folders in --runs-dir (default baseline/runs), fold and count tables in
--results-dir (default baseline/results), the processed reactions (--data, optional, for
SMILES) and the split config (--split-config, for the expected seeds). Outputs go to --out-dir
(default: the results directory). Every number is recomputed from predictions.csv. A regime
without runs gives "not available yet" in the tables and its figures are skipped with a
message. Colours and sizes come from style.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402
import style  # noqa: E402

DEFAULT_RESULTS_DIR = Path("baseline/results")
DEFAULT_RUNS_DIR = Path("baseline/runs")
DEFAULT_DATA = Path("baseline/data/processed/reactions.csv")
DEFAULT_SPLIT_CONFIG = Path("baseline/splits/split_config.yaml")
NO_FAMILY_LABEL = "unlabelled"  # set by baseline/data/prepare.py; not a family
KCAL = "kcal/mol"


class Skip(Exception):
    """A figure cannot be made from the runs that exist yet."""


def get_analysis(args) -> mt.Analysis:
    if getattr(args, "_analysis", None) is None:
        args._analysis = mt.build(mt.Inputs(runs_dir=args.runs_dir, results_dir=args.results_dir,
                                            data_path=args.data, split_config=args.split_config))
    return args._analysis


# --------------------------------------------------------------------------------------------
# Figure: reactions per RMG family
# --------------------------------------------------------------------------------------------
def family_table(results_dir: Path, split_config: Path) -> tuple[pd.DataFrame, int, int]:
    """Family counts with a 'tested' flag; returns (labelled families, n unlabelled, min size)."""
    fc = pd.read_csv(results_dir / "family_counts.csv", keep_default_na=False)
    cfg = yaml.safe_load(split_config.read_text()) or {}
    min_size = int(cfg.get("lofo_min_family_size", 100))
    folds_path = results_dir / "lofo_folds.csv"
    if folds_path.exists():
        folds = pd.read_csv(folds_path, keep_default_na=False)
        tested = dict(zip(folds["family"], folds["tested"].astype(str) == "True"))
        fc["tested"] = fc["family"].map(tested).fillna(False).astype(bool)
    else:
        fc["tested"] = fc["n_reactions"] >= min_size
    n_unlabelled = int(fc.loc[fc["family"] == NO_FAMILY_LABEL, "n_reactions"].sum())
    fam = fc[fc["family"] != NO_FAMILY_LABEL].copy()
    fam = fam.sort_values(["n_reactions", "family"], ascending=[True, False]).reset_index(drop=True)
    return fam, n_unlabelled, min_size


def _wrap_family(name: str, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(name.replace("_", " "), width)) or name


LABEL_LINE_GAP_PT = 2.0


def _clear_count_labels_from_line(fig, ax, labels, x_line: float) -> list:
    """Move count labels that would touch the vertical line at x_line inside their bar.

    A label right of its bar end is kept there unless its box comes within LABEL_LINE_GAP_PT
    of the line; such a label is drawn right-aligned just inside the bar end instead. Returns
    the labels that were moved."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x_px = ax.transData.transform((x_line, 0))[0]
    gap_px = LABEL_LINE_GAP_PT * fig.dpi / 72
    moved = []
    for v, txt in labels:
        bb = txt.get_window_extent(renderer)
        if bb.x0 - gap_px <= x_px <= bb.x1 + gap_px:
            txt.set_x(v / 1.1)
            txt.set_horizontalalignment("right")
            txt.set_bbox(None)
            moved.append(txt)
    return moved


def fig_family_sizes(args) -> list[Path]:
    """Horizontal bars of reactions per family (log scale) with the minimum fold size."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    fam, n_unlabelled, min_size = family_table(args.results_dir, args.split_config)
    n = len(fam)
    n_lines = sum(_wrap_family(f).count("\n") + 1 for f in fam["family"])
    height_cm = 1.6 + 0.30 * n_lines + 0.12 * n
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, height_cm)
    colors = [style.REGIME_COLORS["lofo"] if t else style.NOT_TESTED_COLOR for t in fam["tested"]]
    y = range(n)
    ax.barh(y, fam["n_reactions"], color=colors, height=0.72, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, fam["n_reactions"].max() * 2.6)
    ax.set_ylim(-0.6, n + 0.5)  # one free row on top for the reference-line label
    ax.set_yticks(list(y), [_wrap_family(f) for f in fam["family"]], linespacing=0.95)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    labels = []
    for yi, v in zip(y, fam["n_reactions"]):
        labels.append((v, ax.text(v * 1.1, yi, f"{v}", va="center", ha="left",
                                  color=style.TEXT_PRIMARY, fontsize=style.MIN_FONT_PT,
                                  zorder=4, bbox={"facecolor": "white", "edgecolor": "none",
                                                  "pad": 1.0})))
    ax.axvline(min_size, ymax=(n - 0.4 + 0.6) / (n + 1.1), color=style.REFERENCE_LINE_COLOR,
               linestyle=(0, (3, 2)), linewidth=0.8, zorder=3)
    _clear_count_labels_from_line(fig, ax, labels, min_size)
    ax.text(min_size, n - 0.1, f"minimum fold size ({min_size})", va="center", ha="center",
            color=style.TEXT_PRIMARY, fontsize=style.MIN_FONT_PT)
    ax.grid(axis="x", which="major")
    ax.set_axisbelow(True)
    ax.set_xlabel("Reactions per family (count, log scale)")
    handles = [Patch(color=style.REGIME_COLORS["lofo"], label="tested (LOFO fold)"),
               Patch(color=style.NOT_TESTED_COLOR, label="not tested")]
    leg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.11),
                    handlelength=1.2, borderaxespad=0.2, framealpha=1.0, frameon=True,
                    edgecolor="none")
    leg.set_zorder(5)
    ax.text(0.99, 0.015, f"Not shown: {n_unlabelled:,} reactions\nwithout an RMG family label",
            transform=ax.transAxes, ha="right", va="bottom", color=style.TEXT_SECONDARY,
            fontsize=style.MIN_FONT_PT, linespacing=1.0, zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    return style.save(fig, args.fig_dir, "family_sizes")


# --------------------------------------------------------------------------------------------
# Figure: reactions per reaction type
# --------------------------------------------------------------------------------------------
MAX_TYPE_BARS = 30


def type_table(results_dir: Path) -> tuple[pd.DataFrame, int, int]:
    """Type counts with a 'tested' flag, cut to MAX_TYPE_BARS bars.

    Returns (shown types, number of types not shown, reactions in types not shown)."""
    path = results_dir / "reaction_type_counts.csv"
    if not path.is_file():
        raise Skip(f"{path} not found")
    tc = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"rxn_type": str})
    folds_path = results_dir / "loto_folds.csv"
    if folds_path.exists():
        folds = pd.read_csv(folds_path, keep_default_na=False, dtype={"rxn_type": str})
        tested = set(folds.loc[folds["tested"].astype(str) == "True", "rxn_type"])
    else:
        tested = set()
    tc["tested"] = tc["rxn_type"].isin(tested)
    tc["label"] = [t if isinstance(t, str) and t else k
                   for t, k in zip(tc["rxn_type"], tc.get("rxn_type_key", tc["rxn_type"]))]
    tc = tc.sort_values(["tested", "n_reactions", "label"], ascending=[False, False, True])
    shown = tc.head(max(MAX_TYPE_BARS, int(tc["tested"].sum())))
    rest = tc.iloc[len(shown):]
    shown = shown.sort_values(["n_reactions", "label"], ascending=[True, False])
    return shown.reset_index(drop=True), len(rest), int(rest["n_reactions"].sum())


def fig_type_sizes(args) -> list[Path]:
    """Horizontal bars of reactions per reaction type, tested (LOTO fold) or not."""
    from matplotlib.patches import Patch

    tt, n_rest, n_rest_rxn = type_table(args.results_dir)
    n = len(tt)
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, 2.2 + 0.34 * n)
    colors = [style.REGIME_COLORS["loto"] if t else style.NOT_TESTED_COLOR for t in tt["tested"]]
    y = np.arange(n)
    ax.barh(y, tt["n_reactions"], color=colors, height=0.72, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y, tt["label"])
    ax.set_ylim(-0.6, n - 0.4)
    vmax = tt["n_reactions"].max()
    ax.set_xlim(0, vmax * 1.18)
    for yi, v in zip(y, tt["n_reactions"]):
        ax.text(v + vmax * 0.015, yi, f"{v:,}", va="center", ha="left",
                color=style.TEXT_PRIMARY, fontsize=style.MIN_FONT_PT)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Reactions per type (count)")
    handles = [Patch(color=style.REGIME_COLORS["loto"], label="tested (LOTO fold)"),
               Patch(color=style.NOT_TESTED_COLOR, label="not tested")]
    leg = ax.legend(handles=handles, loc="lower right",
                    bbox_to_anchor=(1.0, 0.07 if n_rest else 0.0), handlelength=1.2,
                    frameon=True, framealpha=1.0, edgecolor="none", borderaxespad=0.2)
    leg.set_zorder(5)
    if n_rest:
        ax.text(0.99, 0.015, f"Not shown: {n_rest} smaller types\n({n_rest_rxn:,} reactions)",
                transform=ax.transAxes, ha="right", va="bottom", color=style.TEXT_SECONDARY,
                fontsize=style.MIN_FONT_PT, linespacing=1.0, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    return style.save(fig, args.fig_dir, "type_sizes")


# --------------------------------------------------------------------------------------------
# Figures: parity plots
# --------------------------------------------------------------------------------------------
def _parity(args, regime: str) -> list[Path]:
    a = get_analysis(args)
    t = a.test[(a.test["regime"] == regime) & (a.test["model"] == "cgr")]
    if t.empty:
        raise Skip(f"no completed CGR {regime} runs")
    rec = mt.summary_value(a.summary, regime, "cgr", "per split")
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, style.SINGLE_COLUMN_CM)
    x, y = t["true"].to_numpy(float), t["predicted"].to_numpy(float)
    lo = math.floor(min(x.min(), y.min()) / 10) * 10
    hi = math.ceil(max(x.max(), y.max()) / 10) * 10
    ax.plot([lo, hi], [lo, hi], color=style.REFERENCE_LINE_COLOR, linewidth=0.6, zorder=1)
    ax.scatter(x, y, s=2.0, color=style.REGIME_COLORS[regime], alpha=0.35, linewidths=0,
               rasterized=True, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2.5)
    ax.set_xlabel(f"CCSD(T)-F12 barrier ({KCAL})")
    ax.set_ylabel(f"Predicted barrier ({KCAL})")
    n_runs = t["run"].nunique()
    txt = (f"{style.REGIME_SHORT[regime]} splits, test rows\n"
           f"MAE {mt.fmt_pm(rec['mae_mean'], rec['mae_std'])} {KCAL}\n"
           f"(mean ± s.d. over {n_runs} split{'s' if n_runs != 1 else ''}; "
           f"{len(t):,} rows)")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top",
            color=style.TEXT_PRIMARY, fontsize=style.MIN_FONT_PT, linespacing=1.15,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9})
    return style.save(fig, args.fig_dir, f"parity_{regime}")


def fig_parity_random(args) -> list[Path]:
    """Predicted vs reference barrier, all random-split test rows (each split's own model)."""
    return _parity(args, "random")


def fig_parity_scaffold(args) -> list[Path]:
    """Predicted vs reference barrier, all scaffold-split test rows."""
    return _parity(args, "scaffold")


# --------------------------------------------------------------------------------------------
# Figures: error per left-out fold
# --------------------------------------------------------------------------------------------
def _random_mae(a: mt.Analysis) -> float | None:
    rec = mt.summary_value(a.summary, "random", "cgr", "per split")
    return None if rec is None else float(rec["mae_mean"])


def _fold_labels(df: pd.DataFrame, regime: str) -> list[str]:
    if regime == "loto":
        return [str(t) for t in df["rxn_type"]]
    return [_wrap_family(str(f), 24) for f in df["family"]]


def write_type_legend(a: mt.Analysis, fig_dir: Path) -> Path | None:
    """figures/loto_type_legend.md: type ID -> bond-change key, size, tested."""
    folds = a.fold_tables.get("loto")
    pf = a.per_fold["loto"]
    if folds is None and pf.empty:
        return None
    if folds is not None:
        df = folds[folds["tested"].astype(str) == "True"]
        rows = [[r["rxn_type"], f"`{r['rxn_type_key']}`", f"{int(r['n_reactions']):,}"]
                for r in df.to_dict("records")]
    else:
        rows = [[r["rxn_type"], f"`{r['rxn_type_key']}`", mt.fmt(r["n_reactions"], 0)]
                for r in pf.sort_values("rxn_type").to_dict("records")]
    text = ("# Reaction types used as LOTO folds\n\nGenerated by "
            "`baseline/analysis/make_figures.py`. The key is the bond-change key of the type "
            "(see `baseline/results/bond_change/SUMMARY.md`).\n\n"
            + mt.md_table(["ID", "key", "reactions"], rows) + "\n")
    fig_dir.mkdir(parents=True, exist_ok=True)
    p = fig_dir / "loto_type_legend.md"
    p.write_text(text)
    return p


def _per_fold_error(args, regime: str) -> list[Path]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    a = get_analysis(args)
    df = a.per_fold[regime]
    df = df[df["cgr_mae_mean"].notna()]
    if df.empty:
        raise Skip(f"no completed CGR {regime} runs")
    df = df.sort_values(["cgr_mae_mean"], ascending=True).reset_index(drop=True)
    labels = _fold_labels(df, regime)
    n_lines = sum(lbl.count("\n") + 1 for lbl in labels)
    height = 2.6 + 0.30 * n_lines + 0.08 * len(df)
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, height)
    y = np.arange(len(df))
    color = style.REGIME_COLORS[regime]
    ax.barh(y, df["cgr_mae_mean"], color=color, height=0.7, edgecolor="white", linewidth=0.6,
            zorder=2)
    ax.errorbar(df["cgr_mae_mean"], y, xerr=df["cgr_mae_std"].fillna(0), fmt="none",
                ecolor=style.TEXT_PRIMARY, elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
    ax.scatter(df["mean_baseline_mae"], y, marker="D", s=9, color=style.REGIME_COLORS[
        "mean_baseline"], edgecolors="white", linewidths=0.5, zorder=4)
    handles = [Patch(color=color, label=f"CGR, left-out {mt.FOLD_NOUN[regime]} "
                                        "(mean ± s.d. over seeds)"),
               Line2D([], [], marker="D", linestyle="none", markersize=3.5,
                      color=style.REGIME_COLORS["mean_baseline"], label="mean-barrier baseline")]
    rnd = _random_mae(a)
    if rnd is not None:
        ax.axvline(rnd, color=style.REGIME_COLORS["random"], linewidth=1.0,
                   linestyle=(0, (3, 2)), zorder=5)
        handles.append(Line2D([], [], color=style.REGIME_COLORS["random"], linewidth=1.0,
                              linestyle=(0, (3, 2)), label="CGR, random split"))
    ax.set_yticks(y, labels, linespacing=0.95)
    ax.set_ylim(-0.6, len(df) - 0.4)
    xmax = np.nanmax(np.concatenate([
        (df["cgr_mae_mean"] + df["cgr_mae_std"].fillna(0)).to_numpy(float),
        df["mean_baseline_mae"].to_numpy(float), [rnd or 0]]))
    ax.set_xlim(0, xmax * 1.05)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Test MAE ({KCAL})")
    fig.legend(handles=handles, loc="outside lower center", ncols=1, handlelength=1.6,
               frameon=False)
    out = style.save(fig, args.fig_dir, f"per_fold_error_{regime}")
    if regime == "loto":
        p = write_type_legend(a, args.fig_dir)
        if p is not None:
            out.append(p)
    return out


def fig_per_fold_error_loto(args) -> list[Path]:
    """Left-out MAE per reaction type, sorted, with the mean baseline and the random-split MAE."""
    return _per_fold_error(args, "loto")


def fig_per_fold_error_lofo(args) -> list[Path]:
    """Left-out MAE per RMG family, sorted, with the mean baseline and the random-split MAE."""
    return _per_fold_error(args, "lofo")


# --------------------------------------------------------------------------------------------
# Figure: error against fold size
# --------------------------------------------------------------------------------------------
def fig_error_vs_fold_size(args) -> list[Path]:
    """Left-out MAE against the number of reactions in the fold (LOTO and LOFO, log x)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    a = get_analysis(args)
    data = {}
    for regime in ("loto", "lofo"):
        df = a.per_fold[regime]
        df = df[df["cgr_mae_mean"].notna()].copy()
        if df.empty:
            continue
        df["size"] = df["n_reactions"].fillna(df["n_test_reactions"]).astype(float)
        data[regime] = df
    if not data:
        raise Skip("no completed CGR lofo or loto runs")
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, 6.5)
    handles = []
    for regime, df in data.items():
        c = style.REGIME_COLORS[regime]
        ax.errorbar(df["size"], df["cgr_mae_mean"], yerr=df["cgr_mae_std"].fillna(0),
                    fmt=style.REGIME_MARKERS[regime], markersize=3.5, color=c, ecolor=c,
                    elinewidth=0.6, capsize=1.2, markeredgecolor="white", markeredgewidth=0.4,
                    zorder=3)
        handles.append(Line2D([], [], marker=style.REGIME_MARKERS[regime], linestyle="none",
                              markersize=3.5, color=c,
                              label=f"{style.REGIME_LABELS[regime]} ({len(df)} folds)"))
    rnd = _random_mae(a)
    if rnd is not None:
        ax.axhline(rnd, color=style.REGIME_COLORS["random"], linewidth=1.0,
                   linestyle=(0, (3, 2)), zorder=2)
        handles.append(Line2D([], [], color=style.REGIME_COLORS["random"], linewidth=1.0,
                              linestyle=(0, (3, 2)), label="CGR, random split"))
    ax.set_xscale("log")
    sizes = pd.concat([d["size"] for d in data.values()])
    ax.set_xlim(sizes.min() / 1.5, sizes.max() * 1.5)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2.5)
    ax.set_xlabel("Reactions in the left-out fold (count, log scale)")
    ax.set_ylabel(f"Test MAE ({KCAL})")
    fig.legend(handles=handles, loc="outside lower center", ncols=1, frameon=False,
               handlelength=1.6)
    return style.save(fig, args.fig_dir, "error_vs_fold_size")


# --------------------------------------------------------------------------------------------
# Figure: distribution of absolute errors
# --------------------------------------------------------------------------------------------
HIST_REGIMES = ("random", "scaffold", "lofo", "loto")


def fig_error_histogram(args) -> list[Path]:
    """Empirical cumulative distribution of absolute test errors per regime (CGR).

    An ECDF rather than overlaid histograms: four distributions of very different sizes
    overlap without hiding each other, there is no bin width to choose, and the share of rows
    within 1, 2 or 5 kcal/mol (a column of the summary) can be read off directly."""
    from matplotlib.lines import Line2D

    a = get_analysis(args)
    t = a.test[a.test["model"] == "cgr"]
    present = [r for r in HIST_REGIMES if (t["regime"] == r).any()]
    if not present:
        raise Skip("no completed CGR runs")
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, 6.5)
    xmax = max(float(np.quantile(t.loc[t["regime"] == r, "abs_err"], 0.99)) for r in present)
    xmax = max(5.5, math.ceil(xmax))
    handles = []
    for regime in present:
        e = np.sort(t.loc[t["regime"] == regime, "abs_err"].to_numpy(float))
        frac = np.arange(1, e.size + 1) / e.size
        style_kw = {"color": style.REGIME_COLORS[regime], "linewidth": 1.2,
                    "linestyle": style.REGIME_LINESTYLES[regime]}
        ax.step(np.concatenate([[0], e]), np.concatenate([[0], frac]), where="post", **style_kw)
        handles.append(Line2D([], [], label=f"{style.REGIME_SHORT[regime]} "
                                            f"({e.size:,} rows)", **style_kw))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.0)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2.5)
    ax.set_xlabel(f"Absolute error ({KCAL})")
    ax.set_ylabel("Share of test rows with\nabsolute error ≤ x")
    ax.legend(handles=handles, loc="lower right", handlelength=2.2, frameon=True,
              framealpha=1.0, edgecolor="none")
    if xmax < t["abs_err"].max():
        ax.text(0.99, 1.01, "x axis cut at the largest 99th percentile", transform=ax.transAxes,
                ha="right", va="bottom", color=style.TEXT_SECONDARY, fontsize=style.MIN_FONT_PT)
    return style.save(fig, args.fig_dir, "error_histogram")


# --------------------------------------------------------------------------------------------
# Figure: learning curves
# --------------------------------------------------------------------------------------------
def learning_curve_runs(a: mt.Analysis) -> list[tuple[str, str, pd.DataFrame]]:
    """One completed CGR run per regime (smallest fold, then smallest seed) with its curve.

    Returns (regime, short description of the run, learning curve)."""
    out = []
    r = a.runs[a.runs["use"] & (a.runs["model"] == "cgr") & a.runs["has_learning_curve"]]
    for regime in mt.REGIME_ORDER:
        rr = r[r["regime"] == regime].copy()
        if rr.empty:
            continue
        rr["_fold"] = rr["fold"].fillna("").astype(str)
        first = rr.sort_values(["_fold", "seed", "run"]).iloc[0]
        lc = pd.read_csv(Path(first["path"]) / "learning_curve.csv")
        what = f"seed {first['seed']}"
        if first["_fold"]:
            what = f"{first['_fold'].replace('_', ' ')}, {what}"
        out.append((regime, what, lc))
    return out


def fig_learning_curves(args) -> list[Path]:
    """Training and validation loss per epoch, one run per regime (small multiples)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    a = get_analysis(args)
    curves = learning_curve_runs(a)
    if not curves:
        raise Skip("no completed CGR run with learning_curve.csv")
    ncols = 1 if len(curves) == 1 else 2
    nrows = math.ceil(len(curves) / ncols)
    style.apply()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(nrows, ncols, figsize=(style.SINGLE_COLUMN_CM * style.CM,
                                                    (1.4 + 3.9 * nrows) * style.CM),
                             layout="constrained", squeeze=False)
    for ax, (regime, what, lc) in zip(axes.flat, curves):
        c = style.REGIME_COLORS[regime]
        ax.plot(lc["epoch"], lc["train_loss"], color=c, linewidth=1.2)
        ax.plot(lc["epoch"], lc["val_loss"], color=c, linewidth=1.2, linestyle=(0, (3, 1.5)))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        title = "\n".join(textwrap.wrap(f"{style.REGIME_SHORT[regime]}: {what}", 21)[:2])
        ax.set_title(title, fontsize=style.MIN_FONT_PT, color=style.TEXT_PRIMARY, loc="left",
                     linespacing=1.0)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2.5, which="major")
        ax.tick_params(axis="y", length=0, which="minor")
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=style.TEXT_PRIMARY, linewidth=1.2, label="training"),
               Line2D([], [], color=style.TEXT_PRIMARY, linewidth=1.2, linestyle=(0, (3, 1.5)),
                      label="validation")]
    spare = list(axes.flat)[len(curves):]
    for ax in spare:
        ax.set_axis_off()
    if spare:
        spare[0].legend(handles=handles, loc="center", frameon=False, handlelength=2.2,
                        title="Loss", title_fontsize=style.MIN_FONT_PT)
    else:
        fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False,
                   handlelength=2.2)
    fig.supylabel("Loss (MSE on standardised targets, log scale)", fontsize=style.MIN_FONT_PT)
    return style.save(fig, args.fig_dir, "learning_curves")


# --------------------------------------------------------------------------------------------
FIGURES: dict[str, Callable] = {
    "family_sizes": fig_family_sizes,
    "type_sizes": fig_type_sizes,
    "parity_random": fig_parity_random,
    "parity_scaffold": fig_parity_scaffold,
    "per_fold_error_loto": fig_per_fold_error_loto,
    "per_fold_error_lofo": fig_per_fold_error_lofo,
    "error_vs_fold_size": fig_error_vs_fold_size,
    "error_histogram": fig_error_histogram,
    "learning_curves": fig_learning_curves,
}
RESULTS_MD = "results_md"
ITEMS = list(mt.TABLES) + list(FIGURES) + [RESULTS_MD]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make every table and figure of the baseline report")
    ap.add_argument("--only", nargs="+", choices=ITEMS,
                    help="make only these items (tables, figures or results_md)")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="where the fold and count tables are read from")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where tables, RESULTS.md and figures/ are written (default: "
                         "--results-dir)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="processed reactions (optional; used for the SMILES of worst rows)")
    ap.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    ap.add_argument("--interpretation", type=Path, default=None,
                    help="hand-written text included in RESULTS.md (default: "
                         "<out-dir>/notes/interpretation.md)")
    args = ap.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = args.results_dir
    args.fig_dir = args.out_dir / "figures"
    if args.interpretation is None:
        args.interpretation = args.out_dir / "notes" / "interpretation.md"
    only = set(args.only) if args.only else None

    tables = [t for t in mt.TABLES if only is None or t in only]
    if tables:
        for p in mt.write_tables(get_analysis(args), args.out_dir, set(tables)):
            print(f"wrote {p}")
    for name, func in FIGURES.items():
        if only is not None and name not in only:
            continue
        try:
            paths = func(args)
        except Skip as exc:
            print(f"skipped figure {name}: {exc}")
            continue
        for p in paths:
            print(f"wrote {p}")
    if only is None or RESULTS_MD in only:
        a = get_analysis(args)
        print(f"wrote {mt.write_results_md(a, args.out_dir, args.interpretation)}")
        for m in a.messages:
            print(f"warning: {m}")
        for line in mt.run_report(a):
            print(f"note: {line[2:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
