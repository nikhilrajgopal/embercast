"""Make the probabilities mean what they say."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    model = LogisticRegression(C=np.inf, max_iter=1000)  # no penalty
    model.fit(_logit(p).reshape(-1, 1), np.asarray(y).ravel())
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def calibrate(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(expit(a + b * _logit(p)), EPS, 1 - EPS)
