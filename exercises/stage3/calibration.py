"""Make the probabilities mean what they say. You write these two."""

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit P(fire) = sigmoid(a + b * logit(p)) and return (a, b).

    `p` holds a model's predictions on a year it was NOT trained on, and `y`
    holds what happened (0 or 1). Both can have any shape; treat every entry as
    one row.

    This is logistic regression with a single input, logit(p). With no
    penalty, the fit is the maximum-likelihood (a, b).

    - A model that is already calibrated should get a = 0 and b = 1.
    - Clip p to [EPS, 1 - EPS] before taking the logit. Some predictions are
      exactly 0.
    """
    p = p.reshape(-1)
    y = y.reshape(-1)

    # Keep p away from exactly 0 and 1, where the logit is infinite.
    p = np.clip(p, EPS, 1 - EPS)

    # Log-odds: stretches (0, 1) onto the whole real line.
    x = np.log(p / (1 - p))

    # Logistic regression of y on x. C=np.inf means no penalty.
    model = LogisticRegression(C=np.inf, max_iter=1000)
    model.fit(x.reshape(-1, 1), y)  # one row per forecast, one column

    a = float(model.intercept_[0])
    b = float(model.coef_[0, 0])
    return a, b


def calibrate(p: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply a fitted (a, b) to new predictions. Keep the shape of `p`.

    The result must be strictly between 0 and 1, even where p is 0 or 1.
    """
    # Same first two steps as fit_platt: clip, then log-odds.
    p = np.clip(p, EPS, 1 - EPS)
    x = np.log(p / (1 - p))

    # Apply the fitted line on the log-odds scale.
    z = a + b * x

    # Sigmoid: turn log-odds back into a probability.
    q = 1 / (1 + np.exp(-z))

    # Rounding can push extreme values to exactly 0 or 1, so clip again.
    return np.clip(q, EPS, 1 - EPS)
