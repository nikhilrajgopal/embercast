import numpy as np
import pytest
from scipy.special import expit, logit

from exercises.stage3.calibration import calibrate, fit_platt


def world(a_true, b_true, n=200_000, seed=0):
    """Forecasts p, and outcomes drawn from the truth sigmoid(a + b * logit(p))."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.5, 20, n)  # rare events, like fires
    y = (rng.random(n) < expit(a_true + b_true * logit(p))).astype(float)
    return p, y


def test_a_calibrated_model_is_left_alone():
    a, b = fit_platt(*world(0.0, 1.0))
    assert abs(a) < 0.1 and abs(b - 1) < 0.05


def test_finds_a_base_rate_shift():
    # The truth is about 2.3 times the forecast, like 10+ acre fires in 2024.
    a, b = fit_platt(*world(np.log(2.3), 1.0))
    assert abs(a - np.log(2.3)) < 0.1 and abs(b - 1) < 0.05


def test_finds_overconfidence():
    a, b = fit_platt(*world(-1.0, 0.6))
    assert abs(b - 0.6) < 0.05


def test_accepts_any_shape():
    p, y = world(0.5, 1.0)
    assert np.allclose(fit_platt(p.reshape(-1, 100), y.reshape(-1, 100)), fit_platt(p, y))


def test_calibrate_keeps_shape_and_order():
    p = np.array([[0.0, 0.001, 0.01], [0.1, 0.5, 1.0]])
    q = calibrate(p, 0.8, 1.1)
    assert q.shape == p.shape
    assert np.all(np.diff(q.ravel()) > 0)  # ranking is unchanged
    assert np.all((q > 0) & (q < 1))


def test_calibrate_undoes_a_known_shift():
    p = np.array([0.001, 0.01, 0.1])
    assert np.allclose(calibrate(p, 0.0, 1.0), p)
    assert calibrate(p, np.log(2), 1.0) == pytest.approx(expit(logit(p) + np.log(2)))
