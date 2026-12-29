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
    lats = cells.groupby("row")["lat"].first().to_numpy()
    lons = cells.groupby("col")["lon"].first().to_numpy()

    fire_lat = fires["lat"].to_numpy(dtype=float)
    fire_lon = fires["lon"].to_numpy(dtype=float)
    lat_dist = np.abs(fire_lat[:, None] - lats)
    lon_dist = np.abs(fire_lon[:, None] - lons)

    row = lat_dist.argmin(axis=1)
    col = lon_dist.argmin(axis=1)

    cell = pd.Series(row * len(lons) + col, index=fires.index, dtype="Int64")

    half = abs(lats[1] - lats[0]) / 2 + 1e-9
    inside = (lat_dist.min(axis=1) <= half) & (lon_dist.min(axis=1) <= half)
    return cell.where(inside)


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
    # 1. Every California cell paired with every day
    ca_cells = cells.index[cells["in_california"]]
    grid = pd.MultiIndex.from_product([ca_cells, days], names=["cell", "day"])
    labels = grid.to_frame(index=False)

    # 2. The cell and the Pacific date of each fire
    local = fires["discovered"].dt.tz_convert("America/Los_Angeles")
    burned = pd.DataFrame({
        "cell": assign_cells(fires, cells),
        "day": local.dt.tz_localize(None).dt.normalize(),
    })

    # 3. Drop fires with no cell, and count each cell-day once
    burned = burned.dropna().drop_duplicates()
    burned["cell"] = burned["cell"].astype("int64")
    burned["fire"] = 1

    # 4. Attach the fires to the full grid; no match means no fire
    labels = labels.merge(burned, on=["cell", "day"], how="left")
    labels["fire"] = labels["fire"].fillna(0).astype(int)

    # 5. Sort, with a fresh index
    return labels.sort_values(["cell", "day"], ignore_index=True)
