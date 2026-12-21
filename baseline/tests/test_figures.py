"""Tests for baseline/analysis/make_figures.py and style.py."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/analysis"))
spec = importlib.util.spec_from_file_location("scmr_make_figures", ROOT / "baseline/analysis/make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
import style  # noqa: E402


def _results(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "family_counts.csv").write_text(
        "family,n_reactions,share\nunlabelled,500,0.5\nbig_family,300,0.3\nmid_family,150,0.15\n"
        "small_family,50,0.05\n")
    cfg = tmp_path / "split_config.yaml"
    cfg.write_text("lofo_min_family_size: 100\n")
    return res, cfg


def test_family_table(tmp_path):
    res, cfg = _results(tmp_path)
    fam, n_unl, min_size = mf.family_table(res, cfg)
    assert n_unl == 500 and min_size == 100
    assert fam["family"].tolist() == ["small_family", "mid_family", "big_family"]
    assert fam["tested"].tolist() == [False, True, True]


def test_family_sizes_figure_written(tmp_path):
    res, cfg = _results(tmp_path)
    assert mf.main(["--results-dir", str(res), "--split-config", str(cfg), "--only", "family_sizes"]) == 0
    for ext in ("pdf", "png"):
        assert (res / "figures" / f"family_sizes.{ext}").stat().st_size > 1000
    from PIL import Image

    width_px = Image.open(res / "figures" / "family_sizes.png").size[0]
    assert abs(width_px / style.DPI * 2.54 - style.SINGLE_COLUMN_CM) < 0.1


def test_regime_colours_fixed_and_distinct():
    keys = {"random", "scaffold", "lofo", "loto", "mean_baseline"}
    assert keys <= set(style.REGIME_COLORS)
    assert len({style.REGIME_COLORS[k] for k in keys}) == 5
    assert set(style.REGIME_LABELS) >= keys


def test_count_label_moved_off_reference_line():
    """A count label that would touch the minimum-size line is moved inside its bar."""
    fig, ax = style.figure(style.SINGLE_COLUMN_CM, 4)
    ax.set_xscale("log")
    ax.set_xlim(1, 2000)
    ax.set_ylim(-0.6, 2.5)
    labels = [(v, ax.text(v * 1.1, i, f"{v}", va="center", ha="left"))
              for i, v in enumerate([80, 687, 8])]
    moved = mf._clear_count_labels_from_line(fig, ax, labels, 100)
    assert moved == [labels[0][1]]
    assert labels[0][1].get_horizontalalignment() == "right"
    assert labels[1][1].get_horizontalalignment() == "left"
