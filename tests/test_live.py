"""The live forecast must give the model exactly what the tested pipeline gave it."""

from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from embercast import live
from embercast.features import LIVE_LAG, build_inputs
from tests.test_no_leaks import TRAIN, make_world


def largest_gap(day=900):
    """Compare a live forecast made at the time with the full pipeline run later."""
    world = make_world()
    full = build_inputs(world, (world.count > 0).astype("float32"), LIVE_LAG, TRAIN)
    end = day - LIVE_LAG + 1  # the last weather that had arrived
    then = replace(
        world, days=world.days[:end], weather={n: a[:end] for n, a in world.weather.items()},
        count=world.count[:end], large=world.large[:end],
    )
    now = live.forecast_inputs(then, TRAIN)
    return max(np.abs(np.nan_to_num(now[n], nan=1e9) - np.nan_to_num(full[n][day - len(now[n]) + 1 : day + 1], nan=1e9)).max() for n in live.NAMES)


def test_live_inputs_match_the_tested_pipeline():
    assert largest_gap() < 1e-3


def test_the_check_catches_a_planted_bug(monkeypatch):
    original = live.extend
    monkeypatch.setattr(live, "extend", lambda world, extra: original(world, extra + 1))  # off by a day
    assert largest_gap() > 0.1


def new_year(monkeypatch, tmp_path, message):
    """January 1, 2027, when the server's last day is December 30."""

    def weather(start, end):
        if start.year == 2027:
            raise requests.HTTPError(response=SimpleNamespace(text=message))
        return xr.Dataset({"rain": ("day", [0.0])}, coords={"day": [pd.Timestamp("2026-12-30")]})

    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "fetch_fires", lambda start, end: pd.DataFrame({"acres": [1.0]}))
    monkeypatch.setattr(live, "fetch_all_weather", weather)
    return live.refresh(date(2027, 1, 1))


def test_january_first_uses_last_years_weather(monkeypatch, tmp_path):
    assert new_year(monkeypatch, tmp_path, "Requested time range does not intersect actual time range") == 2026
    assert (tmp_path / "fires_2027.parquet").exists()


def test_other_weather_errors_are_not_hidden(monkeypatch, tmp_path):
    with pytest.raises(requests.HTTPError):
        new_year(monkeypatch, tmp_path, "Server error")
