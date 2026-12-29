import json

import pandas as pd
import pytest

from common import METRIC_KEYS
from evaluate import evaluate_file, evaluate_predictions, main


def _pred():
    rows = []
    for split, err in (("val", 1.0), ("test", 2.0)):
        for i in range(3):
            for direction, sign in (("forward", 1), ("reverse", -1)):
                rows.append(
                    dict(
                        row_id=f"rxn{i}_{direction[0]}",
                        reaction_id=f"rxn{i}",
                        family="F",
                        rxn_type="T01",
                        direction=direction,
                        true=10.0,
                        predicted=10.0 + sign * err * (2 if direction == "reverse" else 1),
                        split=split,
                        seed=0,
                    )
                )
    return pd.DataFrame(rows)


def test_structure_and_values():
    m = evaluate_predictions(_pred())
    assert list(m) == ["test", "val"]
    for split in m:
        assert set(m[split]) == {"all", "forward", "reverse"}
        for block in m[split].values():
            assert set(block) == set(METRIC_KEYS)
    assert m["test"]["forward"]["mae"] == pytest.approx(2.0)
    assert m["test"]["reverse"]["mae"] == pytest.approx(4.0)
    assert m["test"]["all"]["mae"] == pytest.approx(3.0)
    assert m["test"]["all"]["n"] == 6
    assert m["val"]["forward"]["n"] == 3


def test_writes_metrics_next_to_predictions(tmp_path):
    _pred().to_csv(tmp_path / "predictions.csv", index=False)
    assert main([str(tmp_path)]) == 0
    on_disk = json.loads((tmp_path / "metrics.json").read_text())
    assert on_disk["val"]["all"]["mae"] == pytest.approx(1.5)
    (tmp_path / "metrics.json").unlink()
    evaluate_file(tmp_path / "predictions.csv")
    assert (tmp_path / "metrics.json").exists()


def test_missing_columns():
    with pytest.raises(ValueError):
        evaluate_predictions(_pred().drop(columns=["direction"]))
