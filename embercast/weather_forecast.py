"""Save each day's weather forecast, so it can be tested later.

    uv run python -m embercast.weather_forecast

The map does not use these yet. Old forecasts are not kept by the source, so we
have to build our own archive before we can compare them with observed weather.
The source is CFSv2, adjusted to match gridMET: 48 members, 28 days ahead.
It has no minimum humidity, so specific humidity is saved instead.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import xarray as xr

from embercast.config import DATA, FIRST_YEAR

URL = (
    "https://thredds.northwestknowledge.net/thredds/dodsC/NWCSC_INTEGRATED_SCENARIOS_ALL_CLIMATE/"
    "cfsv2_metdata_90day/cfsv2_metdata_forecast_48ENS_{}_daily_4d.nc"
)
VARIABLES = {
    "energy_release": "erc", "vapor_deficit": "vpd", "wind_speed": "vs", "fuel_moisture": "fm100",
    "max_temp": "tmmx", "rain": "pr", "specific_humidity": "sph",
}
DAYS = 5
TRIES = 3
FOLDER = DATA / "live" / "weather_forecasts"


def on_our_grid(source: xr.Dataset, variable: str, lats, lons) -> xr.DataArray:
    """The first DAYS days at our grid points, as (day, member, lat, lon)."""

    def steps(theirs, ours):
        i = np.array([np.abs(theirs - v).argmin() for v in ours])
        step = np.unique(np.diff(i))
        if len(step) != 1 or np.abs(theirs[i] - ours).max() > 1e-3:
            raise ValueError("the forecast grid does not line up with ours")
        return slice(int(i[0]), int(i[-1]) + 1, int(step[0]))

    part = source[variable].isel(
        time=slice(0, DAYS), lat=steps(source.lat.values, lats), lon=steps(source.lon.values, lons)
    ).load()
    # The file calls its calendar Julian, but the day numbers are ordinary dates.
    # Decoding them as Julian would be 13 days off.
    days = pd.Timestamp("1900-01-01") + pd.to_timedelta(part.time.values, unit="D")
    part = part.assign_coords(time=days, lat=lats, lon=lons).rename(time="day", ens="member")
    part.attrs, part.encoding = {"units": part.attrs.get("units", "")}, {}
    return part.transpose("day", "member", "lat", "lon").astype("float32")


def check(part: xr.DataArray, land: np.ndarray) -> None:
    """Refuse a broken download. When one is cut off, the reader can fill it with zeros and say nothing."""
    values = part.values
    if not (np.isfinite(values) == land).all():
        raise ValueError(f"{part.name}: values are missing on land or present at sea")
    # Rain, fuel dryness and vapor deficit can really be zero. The others never are.
    if part.name not in ("rain", "energy_release", "vapor_deficit") and (values == 0).any():
        raise ValueError(f"{part.name}: zeros where there should be none")


def fetch(name: str, lats, lons, land) -> xr.DataArray:
    for attempt in range(TRIES):
        try:
            with xr.open_dataset(URL.format(VARIABLES[name]), decode_times=False, cache=False) as source:
                part = on_our_grid(source, VARIABLES[name], lats, lons).rename(name)
            check(part, land)
            return part
        except Exception:
            if attempt == TRIES - 1:
                raise
            time.sleep(20)


def main() -> None:
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    path = FOLDER / f"made_{now:%Y%m%dT%H%M%S}.nc"
    if any(FOLDER.glob(f"made_{now:%Y%m%d}T*.nc")):
        print("Today's weather forecast is already saved")
        return
    cells = pd.read_parquet(DATA / "cells.parquet")
    lats, lons = cells.lat.unique(), cells.lon.unique()
    with xr.open_dataset(DATA / f"weather_{FIRST_YEAR}.nc") as observed:
        land = np.isfinite(observed["max_temp"].isel(day=0).values)
    # Separate processes because netCDF4 isn't thread-safe; three, to go easy on a free server.
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(fetch, VARIABLES, [lats] * len(VARIABLES), [lons] * len(VARIABLES), [land] * len(VARIABLES)))
    # Variables can start on different days, so keep every day and leave gaps empty.
    saved = xr.merge(parts, join="outer", compat="no_conflicts")
    saved.attrs["made_at"] = now.isoformat(timespec="minutes")
    FOLDER.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    saved.to_netcdf(unfinished, engine="netcdf4", encoding={n: {"zlib": True, "complevel": 4} for n in saved.data_vars})
    unfinished.rename(path)
    print(f"{path.name}: " + ", ".join(f"{p.name} from {pd.Timestamp(p.day.values[0]):%b %d}" for p in parts))


if __name__ == "__main__":
    main()
