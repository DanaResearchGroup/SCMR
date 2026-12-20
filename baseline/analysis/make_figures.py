"""Make the baseline figures.

Run from the repository root:

    python baseline/analysis/make_figures.py                  # all figures
    python baseline/analysis/make_figures.py --only family_sizes

Each figure is one function registered in FIGURES; it reads its inputs from
baseline/results (or other committed files) and writes
baseline/results/figures/<name>.pdf and <name>.png (300 dpi). Colours and sizes come
from style.py. To add a figure, write a function ``fig_<name>(args) -> list[Path]`` and add
it to FIGURES.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

DEFAULT_RESULTS_DIR = Path("baseline/results")
DEFAULT_SPLIT_CONFIG = Path("baseline/splits/split_config.yaml")
NO_FAMILY_LABEL = "unlabelled"  # set by baseline/data/prepare.py; not a family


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
    for yi, v in zip(y, fam["n_reactions"]):
        ax.text(v * 1.1, yi, f"{v}", va="center", ha="left", color=style.TEXT_PRIMARY,
                fontsize=style.MIN_FONT_PT, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    ax.axvline(min_size, ymax=(n - 0.4 + 0.6) / (n + 1.1), color=style.REFERENCE_LINE_COLOR,
               linestyle=(0, (3, 2)), linewidth=0.8, zorder=3)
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
    return style.save(fig, args.out_dir, "family_sizes")


# --------------------------------------------------------------------------------------------
FIGURES: dict[str, Callable] = {
    "family_sizes": fig_family_sizes,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make the baseline figures")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="make only these figures")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <results-dir>/figures")
    args = ap.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = args.results_dir / "figures"
    for name in args.only or list(FIGURES):
        for p in FIGURES[name](args):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
