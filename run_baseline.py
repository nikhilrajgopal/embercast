"""Stage 1 result: how good is knowing only the place and the month?"""

import numpy as np
import pandas as pd

from embercast.baseline import brier_skill, fit_climatology
from embercast.config import DATA, TRAIN_YEARS, VALIDATION_YEARS
from embercast.labels import build_labels


def load(years) -> pd.DataFrame:
    # The next year's file holds fires found late on Dec 31, Pacific time.
    needed = sorted(set(years) | {year + 1 for year in years})
    fires = pd.concat(
        [pd.read_parquet(DATA / f"fires_{year}.parquet") for year in needed],
        ignore_index=True,
    )
    cells = pd.read_parquet(DATA / "cells.parquet")
    days = pd.date_range(f"{min(years)}-01-01", f"{max(years)}-12-31")
    return build_labels(fires, cells, days)


if __name__ == "__main__":
    train, validation = load(TRAIN_YEARS), load(VALIDATION_YEARS)
    model = fit_climatology(train)
    keys = pd.MultiIndex.from_arrays([validation["cell"], validation["day"].dt.month])
    p = model.reindex(keys).to_numpy()
    y = validation["fire"].to_numpy()
    constant = np.full(len(y), train["fire"].mean())

    print(f"Cell-days with a fire: {y.mean():.2%}")
    print(f"Average prediction:    {p.mean():.2%}")
    print(f"Skill over a constant: {brier_skill(y, p, constant):.3f}")
    top = np.argsort(-p, kind="stable")[: len(p) // 10]
    print(f"Fire cell-days in the riskiest 10%: {y[top].sum() / y.sum():.1%}")
