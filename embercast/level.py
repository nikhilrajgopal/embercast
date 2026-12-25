"""Let each cell's forecast follow how many fires have been reported there lately."""

import numpy as np

EPS = 1e-6


def follow_level(p: np.ndarray, y: np.ndarray, lag: int, window: int, k: float) -> np.ndarray:
    """Scale the odds in each (day, cell) by recent reported / expected fires.

    Day d uses days d - lag - window + 1 to d - lag. `k` acts like k extra fires
    that were both expected and reported, so quiet cells barely move.
    """
    total = lambda a: np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype="float64")])
    end = np.clip(np.arange(len(p)) - lag + 1, 0, None)
    start = np.clip(end - window, 0, None)
    recent = lambda a: total(a)[end] - total(a)[start]
    ratio = (recent(y) + k) / (recent(p) + k)
    p = np.clip(p, EPS, 1 - EPS)
    odds = p / (1 - p) * ratio
    return np.clip(odds / (1 + odds), EPS, 1 - EPS)
