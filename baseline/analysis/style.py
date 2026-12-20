"""Shared figure style for the baseline analysis.

Every figure uses these colours, sizes and helpers, so that a regime has the same colour in
every figure. Colours for the first three split regimes are slots 1 to 3 of a categorical
palette that was checked for colour-vision-deficiency separation; the fourth regime (LOTO) is a
dark plum chosen so that all four colours still pass the same checks on every pair (all pairs:
worst CVD Delta E 12.6, normal-vision Delta E 23.0, OKLab x 100; the plum is not part of the
worst pair). Orange and aqua have less than 3:1 contrast on white, so figures always name the
regimes in a legend or with direct labels (never by colour alone). The mean baseline is a
reference, not a regime, and is drawn in neutral grey.

Figures are designed at their printed size: SINGLE_COLUMN_CM wide (one journal column) or
FULL_WIDTH_CM (two columns), with fonts of at least MIN_FONT_PT.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CM = 1 / 2.54  # inches per cm
SINGLE_COLUMN_CM = 8.0
FULL_WIDTH_CM = 17.0
MIN_FONT_PT = 7.0
DPI = 300

# Fixed colours per regime (used by every figure).
REGIME_COLORS = {
    "random": "#257de0",          # blue
    "random_ungrouped": "#257de0",  # same regime family as random; distinguish by line style
    "scaffold": "#f47230",        # orange
    "lofo": "#00b894",            # aqua
    "loto": "#8a1f6e",            # plum
    "mean_baseline": "#8c8c8c",   # neutral grey (reference model)
}
REGIME_LABELS = {
    "random": "Random",
    "random_ungrouped": "Random (ungrouped)",
    "scaffold": "Scaffold",
    "lofo": "Leave one family out",
    "loto": "Leave one reaction type out",
    "mean_baseline": "Mean baseline",
}
REGIME_SHORT = {
    "random": "Random",
    "random_ungrouped": "Random (ungrouped)",
    "scaffold": "Scaffold",
    "lofo": "LOFO",
    "loto": "LOTO",
    "mean_baseline": "Mean baseline",
}
# Secondary encoding so that regimes never differ by colour alone.
REGIME_LINESTYLES = {
    "random": "-",
    "random_ungrouped": (0, (4, 1.5)),
    "scaffold": (0, (1, 1)),
    "lofo": (0, (5, 1.5, 1, 1.5)),
    "loto": (0, (3, 1.2)),
}
REGIME_MARKERS = {"random": "o", "random_ungrouped": "o", "scaffold": "s", "lofo": "D",
                  "loto": "o"}
NOT_TESTED_COLOR = "#c8c8c8"  # light grey: data not used as a test fold
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
REFERENCE_LINE_COLOR = "#191919"

RC = {
    "font.family": "DejaVu Sans",
    "font.size": MIN_FONT_PT,
    "axes.titlesize": MIN_FONT_PT + 1,
    "axes.labelsize": MIN_FONT_PT,
    "xtick.labelsize": MIN_FONT_PT,
    "ytick.labelsize": MIN_FONT_PT,
    "legend.fontsize": MIN_FONT_PT,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.5,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelcolor": TEXT_PRIMARY,
    "ytick.labelcolor": TEXT_PRIMARY,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,  # embed TrueType so text stays text in the PDF
    "ps.fonttype": 42,
}


def apply() -> None:
    """Set the shared matplotlib style."""
    plt.rcParams.update(RC)


def figure(width_cm: float, height_cm: float):
    apply()
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), layout="constrained")


def save(fig, out_dir: Path, name: str) -> list[Path]:
    """Save as PDF and as PNG at DPI; return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None})
    fig.savefig(paths[1], dpi=DPI)
    plt.close(fig)
    return paths
