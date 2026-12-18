import numpy as np

from src.eval.tune_and_calibrate import apply_platt, best_threshold, fit_platt


def test_best_threshold_separates_clean_scores():
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert 0.3 < best_threshold(p, y) <= 0.7


def test_platt_is_monotonic_and_in_range():
    p = np.linspace(0.05, 0.95, 50)
    y = (p + np.random.default_rng(0).normal(0, 0.2, 50) > 0.5).astype(int)
    out = apply_platt([fit_platt(p, y)], p.reshape(-1, 1)).ravel()
    assert (np.diff(out) >= -1e-9).all() and out.min() >= 0 and out.max() <= 1