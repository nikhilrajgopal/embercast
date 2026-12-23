"""The baseline every later model has to beat. You write these two."""

import numpy as np
import pandas as pd


def fit_climatology(labels: pd.DataFrame, strength: float = 30.0) -> pd.Series:
    """Estimate P(fire | cell, month), indexed by (cell, month 1-12).

    A cell with no fires in three Januaries doesn't have zero risk, so shrink
    each estimate toward that month's statewide rate:

        (fires in cell-month + strength * rate) / (days in cell-month + strength)

    where rate = P(fire | month) over all cells. This is the posterior mean
    under a Beta(strength * rate, strength * (1 - rate)) prior.
    """
    raise NotImplementedError("TODO 3: fit_climatology")


def brier_skill(y: np.ndarray, p: np.ndarray, reference: np.ndarray) -> float:
    """Return 1 - Brier(p) / Brier(reference), where Brier = mean((p - y)^2).

    1 is perfect, 0 is no better than the reference, below 0 is worse.
    """
    raise NotImplementedError("TODO 4: brier_skill")
