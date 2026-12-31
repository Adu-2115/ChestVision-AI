"""
Tests for choosing the ensemble weight on validation (src/evaluate_ensemble.py).

Pure numpy; no models, no dataset.
"""
import numpy as np
import pytest

from src import evaluate_ensemble as ee


def _data(seed=0, n=4000):
    """Two noisy views of the same signal; model A is clearly better than B."""
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 2)) < 0.3).astype(np.float32)
    good = np.clip(0.3 + 0.35 * (y - 0.3) + rng.normal(0, 0.12, y.shape), 0.01, 0.99)
    bad = np.clip(0.3 + 0.05 * (y - 0.3) + rng.normal(0, 0.25, y.shape), 0.01, 0.99)
    return y, good, bad


def test_weighted_average_of_two_models():
    a, b = np.array([[0.2, 0.8]]), np.array([[0.6, 0.4]])
    assert ee.blend(a, b, 0.75) == pytest.approx(np.array([[0.3, 0.7]]))
    assert ee.blend(a, b, 0.5) == pytest.approx(np.array([[0.4, 0.6]]))


def test_fit_prefers_the_better_model_when_the_gain_is_large():
    y, good, bad = _data()
    out = ee.fit_weight(good, bad, y, min_gain=0.005)
    assert out['best_weight'] > 0.7
    assert out['adopted_weight'] == out['best_weight']
    assert out['gain_over_equal'] > 0.005
    assert out['adopted'] is True


def test_fit_keeps_equal_weights_when_the_gain_is_below_the_rule():
    y, good, _ = _data()
    rng = np.random.default_rng(1)
    twin = np.clip(good + rng.normal(0, 0.01, good.shape), 0.01, 0.99)   # practically the same model
    out = ee.fit_weight(good, twin, y, min_gain=0.005)
    assert out['gain_over_equal'] < 0.005
    assert out['adopted'] is False
    assert out['adopted_weight'] == 0.5


def test_fit_reports_the_whole_grid_including_single_models():
    y, good, bad = _data()
    out = ee.fit_weight(good, bad, y, min_gain=0.005)
    grid = {round(r['weight'], 2): r['mean_auc'] for r in out['grid']}
    assert set(grid) >= {0.0, 0.5, 1.0}
    assert grid[1.0] == pytest.approx(ee.mean_auc(y, good))
    assert grid[0.0] == pytest.approx(ee.mean_auc(y, bad))
    assert out['equal_mean_auc'] == pytest.approx(grid[0.5])


def test_operating_point_metrics_at_given_thresholds():
    y = np.array([[1], [1], [0], [0], [0]], dtype=np.float32)
    p = np.array([[0.9], [0.2], [0.6], [0.1], [0.3]])
    out = ee.operating_points(y, p, ['X'], {'X': 0.5})
    assert out['X']['sensitivity'] == pytest.approx(0.5)     # one of two positives flagged
    assert out['X']['specificity'] == pytest.approx(2 / 3)   # one of three negatives flagged
    assert out['X']['flag_rate'] == pytest.approx(0.4)
    assert out['X']['ppv'] == pytest.approx(0.5)


def test_rows_must_line_up_between_the_two_models():
    ids = np.array(['p1', 'p2'])
    y = np.zeros((2, 1))
    ee.check_aligned(ids, y, ids.copy(), y.copy())
    with pytest.raises(ValueError):
        ee.check_aligned(ids, y, np.array(['p2', 'p1']), y)
