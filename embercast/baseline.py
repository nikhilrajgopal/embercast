"""The baseline every later model has to beat. Your version is in exercises/stage1."""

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
    month = labels["day"].dt.month.rename("month")
    counts = labels.groupby(["cell", month])["fire"].agg(["sum", "count"])
    rate = labels.groupby(month)["fire"].mean()
    prior = rate.reindex(counts.index.get_level_values("month")).to_numpy()
    return (counts["sum"] + strength * prior) / (counts["count"] + strength)


def brier_skill(y: np.ndarray, p: np.ndarray, reference: np.ndarray) -> float:
    """Return 1 - Brier(p) / Brier(reference), where Brier = mean((p - y)^2).

    1 is perfect, 0 is no better than the reference, below 0 is worse.
    """
    return 1 - np.mean((p - y) ** 2) / np.mean((reference - y) ** 2)
