"""Fetch the raw data into data/. Finished past years are not fetched again.

    uv run python -m embercast.download
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import netCDF4
import numpy as np
import pandas as pd
import requests
import shapely
import xarray as xr
from shapely.geometry import shape

from embercast.config import BOUNDS, DATA, FIRST_YEAR, STRIDE, WEATHER

FIRES_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "WFIGS_Incident_Locations/FeatureServer/0/query"
)
WEATHER_URL = (
    "https://thredds.northwestknowledge.net/thredds/ncss/"
    "agg_met_{}_1979_CurrentYear_CONUS.nc"
)
BORDER_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
    "State_County/MapServer/0/query"
)
FIRE_FIELDS = {
    "IrwinID": "fire_id",
    "IncidentName": "name",
    "FireDiscoveryDateTime": "discovered",
    "InitialLatitude": "lat",
    "InitialLongitude": "lon",
    "IncidentSize": "acres",
    "FireCause": "cause",
}


def get_json(url: str, params: dict) -> dict:
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    body = response.json()
    # ArcGIS reports failures inside a 200 response.
    if "error" in body:
        raise RuntimeError(f"{url}: {body['error']}")
    return body


def fetch_fires(start: date, end: date) -> pd.DataFrame:
    """California wildfires discovered from start up to, not including, end."""
    where = (
        "POOState='US-CA' AND IncidentTypeCategory='WF' "
        f"AND FireDiscoveryDateTime >= DATE '{start}' "
        f"AND FireDiscoveryDateTime < DATE '{end}'"
    )
    rows, more = [], True
    while more:
        page = get_json(
            FIRES_URL,
            {
                "where": where,
                "outFields": ",".join(FIRE_FIELDS),
                "orderByFields": "OBJECTID",
                "resultOffset": len(rows),
                "returnGeometry": "false",
                "f": "json",
            },
        )
        found = [feature["attributes"] for feature in page["features"]]
        rows += found
        more = bool(found) and page.get("exceededTransferLimit", False)
    fires = pd.DataFrame(rows, columns=list(FIRE_FIELDS)).rename(columns=FIRE_FIELDS)
    fires["discovered"] = pd.to_datetime(fires["discovered"], unit="ms", utc=True)
    return fires


def fetch_weather_file(name: str, start: date, end: date) -> bytes:
    """One weather variable from start to end, both included, as NetCDF."""
    dataset, variable = WEATHER[name]
    response = requests.get(
        WEATHER_URL.format(dataset),
        params={
            "var": variable,
            **BOUNDS,
            "horizStride": STRIDE,
            "time_start": f"{start}T00:00:00Z",
            "time_end": f"{end}T00:00:00Z",
            "accept": "netcdf",
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.content


def read_weather_file(name: str, content: bytes) -> xr.DataArray:
    # gridMET has an attribute called "dimensions" that breaks xarray's scipy
    # reader, so open the bytes with netCDF4. Closing the dataset closes both.
    raw = netCDF4.Dataset("memory", memory=content)
    with xr.open_dataset(xr.backends.NetCDF4DataStore(raw)) as ds:
        data = ds[WEATHER[name][1]].load().astype("float32").rename(name)
    data.encoding = {}
    data.attrs = {"units": data.attrs.get("units", "")}
    return data


def fetch_all_weather(start: date, end: date) -> xr.Dataset:
    # Download four at a time: faster, without leaning on a free public server.
    # Reading stays in this thread because netCDF4 isn't thread-safe.
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = pool.map(lambda name: fetch_weather_file(name, start, end), WEATHER)
        arrays = [read_weather_file(name, f) for name, f in zip(WEATHER, files)]
    return xr.merge(arrays, join="exact")


def fetch_border():
    body = get_json(
        BORDER_URL,
        {
            "where": "STATE='06'",
            "returnGeometry": "true",
            "outSR": 4326,
            "maxAllowableOffset": 0.01,
            "f": "geojson",
        },
    )
    return shape(body["features"][0]["geometry"])


def make_cells(lats: np.ndarray, lons: np.ndarray, border) -> pd.DataFrame:
    """One row per grid cell, numbered left to right, then top to bottom."""
    row, col = np.meshgrid(range(len(lats)), range(len(lons)), indexing="ij")
    cells = pd.DataFrame({"row": row.ravel(), "col": col.ravel()})
    cells["lat"] = lats[cells["row"]]
    cells["lon"] = lons[cells["col"]]
    cells["in_california"] = shapely.contains_xy(border, cells["lon"], cells["lat"])
    cells.index.name = "cell"
    return cells


def main() -> None:
    DATA.mkdir(exist_ok=True)
    today = date.today()
    sample = None
    for year in range(FIRST_YEAR, today.year + 1):
        # Records keep changing for a while, so refresh this year and last year.
        fires_path = DATA / f"fires_{year}.parquet"
        if year >= today.year - 1 or not fires_path.exists():
            fires = fetch_fires(date(year, 1, 1), date(year + 1, 1, 1))
            fires.to_parquet(fires_path)
            print(f"{fires_path.name}: {len(fires):,} fires")

        weather_path = DATA / f"weather_{year}.nc"
        if year >= today.year - 1 or not weather_path.exists():
            last = min(date(year, 12, 31), today)
            weather = fetch_all_weather(date(year, 1, 1), last)
            weather.to_netcdf(weather_path, engine="netcdf4")
            print(f"{weather_path.name}: through {str(weather.day.values[-1])[:10]}")
            sample = weather

    cells = make_cells(sample.lat.values, sample.lon.values, fetch_border())
    cells.to_parquet(DATA / "cells.parquet")
    print(f"cells.parquet: {cells.in_california.sum()} cells centred in California")


if __name__ == "__main__":
    main()
