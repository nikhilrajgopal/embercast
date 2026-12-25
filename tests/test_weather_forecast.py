"""Saved forecasts must land on the right day and the right square."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from embercast.weather_forecast import on_our_grid


def source(first_day="2026-12-25", offset=0.0):
    lats, lons = np.arange(42, 40, -0.25) + offset, np.arange(-120, -118, 0.25)
    start = (pd.Timestamp(first_day) - pd.Timestamp("1900-01-01")).days
    value = lats[:, None, None, None] * 100 + lons[None, :, None, None] + np.arange(8)[None, None, None, :] * 1e-2
    return xr.Dataset(
        {"erc": (("lat", "lon", "ens", "time"), np.broadcast_to(value, (8, 8, 3, 8)).copy())},
        coords={"lat": lats, "lon": lons, "time": start + np.arange(8.0)},
    )


OUR_LATS, OUR_LONS = np.array([41.75, 41.25, 40.75]), np.array([-119.75, -119.25])


def test_days_and_squares():
    got = on_our_grid(source(), "erc", OUR_LATS, OUR_LONS)
    assert str(got.day.values[0])[:10] == "2026-12-25"
    assert got.shape == (5, 3, 3, 2)
    assert np.allclose(got[1, 0], OUR_LATS[:, None] * 100 + OUR_LONS + 0.01, atol=1e-2)


def test_a_shifted_grid_is_refused():
    with pytest.raises(ValueError):
        on_our_grid(source(offset=0.04), "erc", OUR_LATS, OUR_LONS)
