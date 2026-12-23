"""Turn a list of fires into the thing we predict. You write these two."""

import numpy as np
import pandas as pd


def assign_cells(fires: pd.DataFrame, cells: pd.DataFrame) -> pd.Series:
    """Return the id of the nearest cell for each fire, indexed like `fires`.

    `cells` is indexed by cell id and has row, col, lat and lon. Latitudes and
    longitudes are evenly spaced, so you can compare each one separately
    instead of measuring the distance to every cell.

    Return <NA> (dtype "Int64") when a coordinate is missing, or when the fire
    is more than half a cell outside the grid. Bad coordinates are common.
    """
    raise NotImplementedError("TODO 1: assign_cells")


def build_labels(
    fires: pd.DataFrame, cells: pd.DataFrame, days: pd.DatetimeIndex
) -> pd.DataFrame:
    """Return one row per California cell per day: cell, day, fire (0 or 1).

    - Keep only cells where in_california is True, and only the given days.
    - Include the days with NO fire. They are most of the data.
    - `discovered` is in UTC. Use the date in America/Los_Angeles, or evening
      fires will land on the wrong day.
    - Several fires in one cell on one day still count as 1.
    - Sort by cell, then day, with a fresh 0..n-1 index.
    """
    raise NotImplementedError("TODO 2: build_labels")
