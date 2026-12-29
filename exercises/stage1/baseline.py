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
    # 1. Label each row with its month
    labels = labels.assign(month=labels["day"].dt.month)

    # 2. The statewide fire rate for each month
    month_rate = labels.groupby("month")["fire"].mean()

    # 3. Fires and days for each cell in each month
    counts = labels.groupby(["cell", "month"])["fire"].agg(["sum", "count"])

    # 4. Pull each cell toward its month's rate
    prior = counts.index.get_level_values("month").map(month_rate).to_numpy()
    return (counts["sum"] + strength * prior) / (counts["count"] + strength)

def brier_skill(y: np.ndarray, p: np.ndarray, reference: np.ndarray) -> float:
    """Return 1 - Brier(p) / Brier(reference), where Brier = mean((p - y)^2).

    1 is perfect, 0 is no better than the reference, below 0 is worse.
    """
    model_brier = np.mean((p - y) ** 2)
    reference_brier = np.mean((reference - y) ** 2)
    return 1 - model_brier / reference_brier