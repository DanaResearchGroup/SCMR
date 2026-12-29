import math

import numpy as np
import pytest

from common import R_KCAL, compute_metrics, rate_factor


def test_basic_values():
    y = [0.0, 0.0, 0.0, 0.0]
    p = [0.5, -1.5, 3.0, -6.0]  # |err| = 0.5, 1.5, 3, 6
    m = compute_metrics(y, p)
    assert m["n"] == 4
    assert m["mae"] == pytest.approx((0.5 + 1.5 + 3 + 6) / 4)
    assert m["rmse"] == pytest.approx(math.sqrt((0.25 + 2.25 + 9 + 36) / 4))
    assert m["within_1"] == pytest.approx(0.25)
    assert m["within_2"] == pytest.approx(0.5)
    assert m["within_5"] == pytest.approx(0.75)


def test_thresholds_inclusive():
    m = compute_metrics([0.0, 0.0, 0.0], [1.0, 2.0, 5.0])
    assert (m["within_1"], m["within_2"], m["within_5"]) == (pytest.approx(1 / 3), pytest.approx(2 / 3), 1.0)


def test_rate_factor():
    assert R_KCAL == 1.987204e-3
    m = compute_metrics([1.0, 3.0], [2.0, 2.0])  # MAE = 1 kcal/mol
    assert m["rate_factor_300K"] == pytest.approx(math.exp(1.0 / (1.987204e-3 * 300)))
    assert m["rate_factor_1000K"] == pytest.approx(math.exp(1.0 / (1.987204e-3 * 1000)))
    # 1 kcal/mol at 300 K is about a factor of 5.35
    assert rate_factor(1.0, 300) == pytest.approx(5.35, abs=0.01)


def test_perfect_and_empty():
    m = compute_metrics(np.arange(5.0), np.arange(5.0))
    assert m["mae"] == 0 and m["rmse"] == 0 and m["within_1"] == 1.0 and m["rate_factor_300K"] == 1.0
    e = compute_metrics([], [])
    assert e["n"] == 0 and e["mae"] is None


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        compute_metrics([1.0, float("nan")], [1.0, 2.0])
