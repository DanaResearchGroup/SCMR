import json

import pandas as pd
import pytest

import baseline_mean
from common import PREDICTION_COLUMNS, load_reactions_with_split


def test_mean_baseline(tmp_path, tiny_data, tiny_split):
    run_dir = baseline_mean.run(tiny_split, tiny_data, tmp_path)
    assert run_dir.name == "mean__tiny_random_seed0"
    for f in ("predictions.csv", "metrics.json", "config.yaml", "meta.json"):
        assert (run_dir / f).is_file(), f
    pred = pd.read_csv(run_dir / "predictions.csv")
    assert list(pred.columns) == PREDICTION_COLUMNS
    assert set(pred["split"]) == {"val", "test"}

    df, _, _ = load_reactions_with_split(tiny_data, tiny_split)
    train_mean = df.loc[df["split"] == "train", "barrier"].mean()
    assert pred["predicted"].unique() == pytest.approx([train_mean])
    # Both directions of every val/test reaction are predicted.
    assert len(pred) == int((df["split"] != "train").sum())
    assert set(pred["direction"]) == {"forward", "reverse"}

    m = json.loads((run_dir / "metrics.json").read_text())
    expected = (pred.loc[pred.split == "test", "true"] - train_mean).abs().mean()
    assert m["test"]["all"]["mae"] == pytest.approx(expected)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["split_name"] == "tiny_random_seed0" and len(meta["split_sha256"]) == 64
    assert meta["test_family"] is None and meta["test_type"] is None and "pid" in meta
    assert "rxn_type" in pred.columns and pred["rxn_type"].str.fullmatch(r"T\d+").all()


def test_refuses_existing_run_dir(tmp_path, tiny_data, tiny_split):
    baseline_mean.run(tiny_split, tiny_data, tmp_path)
    with pytest.raises(SystemExit) as exc:
        baseline_mean.run(tiny_split, tiny_data, tmp_path)
    assert exc.value.code == 2
