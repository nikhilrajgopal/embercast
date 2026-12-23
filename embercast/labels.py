"""Turn a list of fires into the thing we predict. Your version is in exercises/stage1."""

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
    lats = cells.groupby("row")["lat"].first().to_numpy()
    lons = cells.groupby("col")["lon"].first().to_numpy()

    def nearest(values, centres):
        values = values.to_numpy(dtype=float)
        distance = np.abs(values[:, None] - centres[None, :])
        index = np.where(np.isnan(distance), np.inf, distance).argmin(axis=1)
        half_cell = abs(centres[1] - centres[0]) / 2
        # A missing coordinate gives NaN here, and NaN <= x is False.
        inside = distance[np.arange(len(values)), index] <= half_cell + 1e-9
        return index, inside

    row, row_ok = nearest(fires["lat"], lats)
    col, col_ok = nearest(fires["lon"], lons)
    ids = pd.Series(row * len(lons) + col, index=fires.index, dtype="Int64")
    return ids.mask(~(row_ok & col_ok))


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
    ids = cells.index[cells["in_california"]].sort_values()
    grid = pd.MultiIndex.from_product([ids, days.sort_values()], names=["cell", "day"])
    local = fires["discovered"].dt.tz_convert("America/Los_Angeles")
    burned = pd.DataFrame(
        {"cell": assign_cells(fires, cells), "day": local.dt.tz_localize(None).dt.normalize()}
    ).dropna()
    hits = pd.MultiIndex.from_arrays([burned["cell"].astype("int64"), burned["day"]])
    return pd.DataFrame({"fire": grid.isin(hits).astype(int)}, index=grid).reset_index()
