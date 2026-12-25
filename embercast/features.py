"""Turn weather and past fires into model inputs, one map per day.

Everything is a (day, row, col) array. Every input for forecast day d is built
from arrays shifted by `lag` days, so nothing newer than d - lag can get in.
tests/test_no_leaks.py checks that by corrupting the future.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from embercast.config import DATA, FIRST_YEAR, WEATHER
from embercast.labels import assign_cells

LIVE_LAG = 2  # gridMET usually arrives two days late

PLACE_TIME = ["cell_rate", "lat", "lon", "season_sin", "season_cos", "weekday", "holiday"]
WEATHER_INPUTS = [
    *WEATHER,
    "vapor_deficit_7d",
    "energy_release_7d",
    "energy_release_30d",
    "wind_max_3d",
    "rain_7d",
    "rain_30d",
    "rain_90d",
    "days_since_rain",
    "vapor_deficit_unusual",
    "energy_release_unusual",
    "wind_unusual",
]
ACTIVITY = ["fires_here_30d", "fires_nearby_7d", "fires_state_7d"]


@dataclass
class World:
    """All the raw data on one grid."""

    days: pd.DatetimeIndex
    weather: dict[str, np.ndarray]
    count: np.ndarray  # reported fires
    large: np.ndarray  # reported fires of 10+ acres
    cells: pd.DataFrame
    usable: np.ndarray  # (row, col): in California, with weather


def load_world(last_year: int = 2026, newer=None) -> World:
    """`newer` is a folder whose weather files replace the ones in data/."""
    cells = pd.read_parquet(DATA / "cells.parquet")
    years = range(FIRST_YEAR, last_year + 1)

    def weather_path(year):
        name = f"weather_{year}.nc"
        return newer / name if newer and (newer / name).exists() else DATA / name

    weather = xr.concat([xr.load_dataset(weather_path(y)) for y in years], "day")
    # Files are split by UTC year, so late December 31 fires sit in the next file.
    paths = [DATA / f"fires_{y}.parquet" for y in [*years, last_year + 1]]
    fires = pd.concat([pd.read_parquet(p) for p in paths if p.exists()], ignore_index=True)
    days = pd.DatetimeIndex(weather.day.values)
    arrays = {name: weather[name].values for name in WEATHER}
    shape = arrays["rain"].shape
    has_weather = ~np.any([np.isnan(a).any(axis=0) for a in arrays.values()], axis=0)
    usable = cells["in_california"].to_numpy().reshape(shape[1:]) & has_weather
    return World(
        days, arrays,
        count=count_fires(fires, cells, days, shape),
        large=count_fires(fires[fires["acres"] >= 10], cells, days, shape),
        cells=cells, usable=usable,
    )


def count_fires(fires, cells, days, shape) -> np.ndarray:
    local = fires["discovered"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    day = days.get_indexer(local.dt.normalize())
    cell = assign_cells(fires, cells).fillna(-1).to_numpy(dtype=int)
    ok = (day >= 0) & (cell >= 0)
    out = np.zeros(shape, dtype=np.float32)
    np.add.at(out.reshape(shape[0], -1), (day[ok], cell[ok]), 1)
    return out


def shift(a: np.ndarray, lag: int) -> np.ndarray:
    """Value from `lag` days earlier; NaN where there is no such day."""
    if lag == 0:
        return a
    out = np.full_like(a, np.nan)
    out[lag:] = a[:-lag]
    return out


def rolling(a: np.ndarray, days: int, how: str) -> np.ndarray:
    """Over the `days` days ending today, today included."""
    flat = pd.DataFrame(a.reshape(len(a), -1).astype("float64"))
    result = getattr(flat.rolling(days, min_periods=days), how)()
    return result.to_numpy(dtype="float32").reshape(a.shape)


def days_since(rainy: np.ndarray, cap: int = 120) -> np.ndarray:
    out = np.zeros(rainy.shape, dtype="float32")
    dry = np.full(rainy.shape[1:], cap, dtype="float32")
    for i, today in enumerate(rainy):
        dry = np.where(today, 0, np.minimum(dry + 1, cap))
        out[i] = dry
    return out


def unusual(a: np.ndarray, days: pd.DatetimeIndex, reference_years) -> np.ndarray:
    """Standard deviations from normal for this cell and month.

    "Normal" comes from the reference (training) years only.
    """
    out = np.empty_like(a)
    reference = np.isin(days.year, reference_years)
    for month in range(1, 13):
        here = days.month == month
        sample = a[here & reference]
        out[here] = (a[here] - sample.mean(axis=0)) / (sample.std(axis=0) + 1e-3)
    return out


def neighbours(a: np.ndarray) -> np.ndarray:
    """Sum over the 3 x 3 block around each cell."""
    padded = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    rows, cols = a.shape[1:]
    return sum(padded[:, r : r + rows, c : c + cols] for r in range(3) for c in range(3))


def cell_rate(y: np.ndarray, days, usable, train_years, strength=60.0) -> np.ndarray:
    """Each cell's past fire rate.

    For a day in a training year, that year is left out. Otherwise the input
    would contain the answer, and the model would trust it far too much.
    """
    out = np.empty(y.shape, dtype="float32")

    def rate(years):
        mask = np.isin(days.year, years)
        overall = y[mask][:, usable].mean()
        return (y[mask].sum(axis=0) + strength * overall) / (mask.sum() + strength)

    for year in np.unique(days.year):
        others = [t for t in train_years if t != year]
        out[days.year == year] = rate(others)
    return out


def is_holiday(days: pd.DatetimeIndex) -> np.ndarray:
    """July 3-5, plus Memorial Day and Labor Day weekends."""
    july = (days.month == 7) & np.isin(days.day, [3, 4, 5])
    memorial = pd.DatetimeIndex([pd.Timestamp(y, 5, 31) - pd.Timedelta(days=pd.Timestamp(y, 5, 31).weekday()) for y in days.year])
    labor = pd.DatetimeIndex([pd.Timestamp(y, 9, 1) + pd.Timedelta(days=(-pd.Timestamp(y, 9, 1).weekday()) % 7) for y in days.year])
    near = lambda monday: ((monday - days).days >= 0) & ((monday - days).days <= 2)
    return july | near(memorial) | near(labor)


def build_inputs(world: World, y: np.ndarray, lag: int, train_years, weather=None) -> dict[str, np.ndarray]:
    """Return {name: (day, row, col) array}. `weather` can replace the real one."""
    days, w = world.days, weather or world.weather
    shape = y.shape
    by_day = lambda v: np.broadcast_to(np.asarray(v, dtype="float32")[:, None, None], shape)
    angle = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    lat = world.cells["lat"].to_numpy(dtype="float32").reshape(shape[1:])
    lon = world.cells["lon"].to_numpy(dtype="float32").reshape(shape[1:])

    known_early = {
        "cell_rate": cell_rate(y, days, world.usable, train_years),
        "lat": np.broadcast_to(lat, shape),
        "lon": np.broadcast_to(lon, shape),
        "season_sin": by_day(np.sin(angle)),
        "season_cos": by_day(np.cos(angle)),
        "weekday": by_day(days.day_of_week),
        "holiday": by_day(is_holiday(days)),
    }
    observed = {
        **w,
        "vapor_deficit_7d": rolling(w["vapor_deficit"], 7, "mean"),
        "energy_release_7d": rolling(w["energy_release"], 7, "mean"),
        "energy_release_30d": rolling(w["energy_release"], 30, "mean"),
        "wind_max_3d": rolling(w["wind_speed"], 3, "max"),
        "rain_7d": rolling(w["rain"], 7, "sum"),
        "rain_30d": rolling(w["rain"], 30, "sum"),
        "rain_90d": rolling(w["rain"], 90, "sum"),
        "days_since_rain": days_since(w["rain"] >= 2.5),
        "vapor_deficit_unusual": unusual(w["vapor_deficit"], days, train_years),
        "energy_release_unusual": unusual(w["energy_release"], days, train_years),
        "wind_unusual": unusual(w["wind_speed"], days, train_years),
    }
    count = np.where(world.usable, world.count, 0).astype("float32")
    activity = {
        "fires_here_30d": rolling(count, 30, "sum"),
        "fires_nearby_7d": rolling(neighbours(count), 7, "sum"),
        "fires_state_7d": by_day(rolling(count.sum(axis=(1, 2), keepdims=True), 7, "sum").ravel()),
    }
    inputs = {name: shift(a, lag) for name, a in observed.items()}
    # Past fires are never "same day": that would be the answer itself.
    inputs |= {name: shift(np.asarray(a), max(lag, 1)) for name, a in activity.items()}
    return known_early | inputs


def table(world: World, inputs: dict, names: list[str], years) -> np.ndarray:
    """Rows ordered by day, then cell."""
    mask = np.isin(world.days.year, years)
    return np.column_stack([inputs[n][mask][:, world.usable].ravel() for n in names])


def target(world: World, y: np.ndarray, years) -> np.ndarray:
    """(day, cell) array of 0 and 1."""
    return y[np.isin(world.days.year, years)][:, world.usable]
