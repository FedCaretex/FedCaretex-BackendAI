"""Agregasi robust dan kalibrasi ambang risiko (unit)."""

import numpy as np
import pytest

from flsys.aggregation import aggregate_deltas, cap_examples
from flsys.thresholds import calibrate, category


def test_fedavg_matches_manual_weighted_mean():
    d = [np.full(3, 1.0), np.full(3, 4.0)]
    out = aggregate_deltas(d, [1, 3], "fedavg")
    assert np.allclose(out, 3.25) and out.dtype == np.float32


def test_median_and_trimmed_mean_resist_one_outlier():
    d = [np.full(4, v) for v in (1.0, 2.0, 3.0, 1000.0)]
    assert np.allclose(aggregate_deltas(d, [1] * 4, "median"), 2.5)
    assert np.allclose(aggregate_deltas(d, [1] * 4, "trimmed_mean", 0.25), 2.5)
    assert aggregate_deltas(d, [1] * 4, "fedavg")[0] > 200  # FedAvg ikut terseret outlier


def test_trimmed_mean_falls_back_to_mean_with_too_few_clients():
    d = [np.full(2, 1.0), np.full(2, 3.0)]
    assert np.allclose(aggregate_deltas(d, [1, 1], "trimmed_mean", 0.4), 2.0)


def test_cap_examples():
    assert cap_examples([10, 10**9], 100) == [10.0, 100.0]
    assert cap_examples([10, 10**9], 0) == [10.0, 1e9]


@pytest.mark.parametrize(
    "args",
    [([], [], "fedavg"), ([np.ones(2)], [1, 2], "fedavg"), ([np.ones(2)], [1], "mean"),
     ([np.ones(2)], [0], "fedavg")],
)
def test_aggregate_rejects_bad_input(args):
    with pytest.raises(ValueError):
        aggregate_deltas(*args)


def _scores(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    return np.clip(0.1 + 0.5 * y + rng.normal(0, 0.15, n), 0, 1), y


def test_calibrate_meets_target_recall_and_orders_bands():
    p, y = _scores()
    c = calibrate(p, y, 0.90)
    assert c["source"] == "validation" and c["low"] <= c["high"]
    assert c["at_recall"]["recall"] >= 0.90
    # paling banyak 10% kasus positif jatuh ke kategori Rendah
    low_pos = ((p < c["low"]) & (y == 1)).sum() / y.sum()
    assert low_pos <= 0.10 + 1e-9


def test_calibrate_flags_degenerate_bands_for_uninformative_scores():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    c = calibrate(np.full(2000, 0.3), y, 0.90)  # skor konstan: model tidak memisahkan kelas
    assert c["degenerate"] is True and c["low"] == c["high"]
    p, y2 = _scores()
    assert calibrate(p, y2, 0.90)["degenerate"] is False


def test_calibrate_rejects_invalid_validation_data():
    with pytest.raises(ValueError):
        calibrate(np.array([0.1, 0.2]), np.array([0, 0]))
    with pytest.raises(ValueError):
        calibrate(np.array([0.1]), np.array([1, 0]))
    with pytest.raises(ValueError):
        calibrate(np.array([0.1, 0.9]), np.array([0, 1]), 0.0)


def test_category_bands():
    assert [category(p, 0.3, 0.6) for p in (0.1, 0.3, 0.59, 0.6, 0.9)] == [
        "Rendah", "Sedang", "Sedang", "Tinggi", "Tinggi"
    ]
