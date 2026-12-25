"""Make the forecast that the map shows.

    uv run python -m embercast.live
    uv run python -m http.server 8000 --bind 127.0.0.1 --directory web

Same setup as the 2026 test in docs/STAGE3_TEST_2026.md: boosting on place +
weather, fitted on 2021-2024, calibrated on 2025, weather two days old.
"""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import xarray as xr

from embercast import models
from embercast.calibration import calibrate, fit_platt
from embercast.config import DATA
from embercast.download import fetch_all_weather
from embercast.features import LIVE_LAG, PLACE_TIME, WEATHER_INPUTS, build_inputs, load_world, table, target

NAMES = PLACE_TIME + WEATHER_INPUTS
FIT_YEARS, CALIBRATION_YEAR = (2021, 2022, 2023, 2024), 2025
LIVE = DATA / "live"  # apart from data/, so the files behind the frozen test never change
MODEL = LIVE / "model.joblib"
ROOT = DATA.parent


def fit_model() -> dict:
    """The frozen Stage 3 model. Fitted once, then kept."""
    if MODEL.exists():
        return joblib.load(MODEL)
    world = load_world(CALIBRATION_YEAR)
    cube = (world.count > 0).astype("float32")
    x = build_inputs(world, cube, LIVE_LAG, FIT_YEARS)
    model = models.boosting().fit(table(world, x, NAMES, FIT_YEARS), target(world, cube, FIT_YEARS).ravel())
    p = model.predict_proba(table(world, x, NAMES, (CALIBRATION_YEAR,)))[:, 1]
    a, b = fit_platt(p, target(world, cube, (CALIBRATION_YEAR,)))
    monthly = models.climatology(world, cube, FIT_YEARS, (CALIBRATION_YEAR,))
    months = world.days[world.days.year == CALIBRATION_YEAR].month
    usual = {m: monthly[np.flatnonzero(months == m)[0]] for m in range(1, 13)}
    fitted = {"model": model, "a": a, "b": b, "usual": usual}
    joblib.dump(fitted, MODEL)
    return fitted


def refresh_weather(today: date) -> None:
    """Fetch every year since the calibration year, unless its live file is already complete."""
    for year in range(CALIBRATION_YEAR + 1, today.year + 1):
        path = LIVE / f"weather_{year}.nc"
        if path.exists():
            with xr.open_dataset(path) as saved:
                if pd.Timestamp(saved.day.values[-1]).date() >= min(date(year, 12, 31), today - timedelta(days=1)):
                    continue
        fetch_all_weather(date(year, 1, 1), min(date(year, 12, 31), today)).to_netcdf(path, engine="netcdf4")


def extend(world, extra: int):
    """Add `extra` days with unknown weather, so there is a row for the forecast day."""
    blank = lambda a: np.concatenate([a, np.full((extra, *a.shape[1:]), np.nan, dtype=a.dtype)])
    days = world.days.append(pd.date_range(world.days[-1] + pd.Timedelta(days=1), periods=extra))
    return replace(
        world, days=days, weather={n: blank(a) for n, a in world.weather.items()},
        count=np.nan_to_num(blank(world.count)), large=np.nan_to_num(blank(world.large)),
    )


def forecast_inputs(world, fit_years=FIT_YEARS) -> dict[str, np.ndarray]:
    """Inputs for the day LIVE_LAG days after the last observed weather: {name: (row, col)}."""
    longer = extend(world, LIVE_LAG)
    x = build_inputs(longer, (longer.count > 0).astype("float32"), LIVE_LAG, fit_years)
    return {name: np.asarray(a[-1]) for name, a in x.items()}


def reports_dropped(world) -> np.ndarray:
    """Busy squares whose January-November 2026 fire days were under half their 2021-2024 average.

    The model still expects the old level there, so its number is probably too high.
    """
    fire = (world.count > 0) & np.asarray(world.days.month <= 11)[:, None, None]
    before = fire[np.isin(world.days.year, FIT_YEARS)].sum(axis=0) / len(FIT_YEARS)
    recent = fire[world.days.year == 2026].sum(axis=0)
    return ((before >= 20) & (recent < before / 2))[world.usable]


def main() -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    refresh_weather(now.date())
    world = load_world(now.year, newer=LIVE)
    fitted = fit_model()
    x = forecast_inputs(world)
    here = world.usable
    raw = fitted["model"].predict_proba(np.column_stack([x[n][here] for n in NAMES]))[:, 1]
    p = calibrate(raw, fitted["a"], fitted["b"])
    observed = world.days[-1]
    day = observed + pd.Timedelta(days=LIVE_LAG)
    cells = world.cells[here.ravel()]
    column = lambda name: x[name][here]
    rows = zip(
        cells.lat, cells.lon, p, fitted["usual"][day.month], (column("max_temp") - 273.15) * 9 / 5 + 32,
        column("min_humidity"), column("days_since_rain"), column("energy_release_unusual"),
    )
    keys = ("lat", "lon", "p", "usual", "max_temp_f", "min_humidity", "days_since_rain", "dryness_vs_normal")
    past = json.loads((ROOT / "results" / "calibration_test_2026.json").read_text())["all_fires"]["boosting"]["year"]
    out = {
        "forecast_day": str(day.date()), "weather_day": str(observed.date()), "made_at": now.isoformat(timespec="minutes"),
        "cell_size": 0.25,
        "track_record": {"actual_over_forecast": past["actual_over_forecast_calibrated"], "bins": past["reliability_calibrated"]},
        "cells": [{k: round(float(v), 5) for k, v in zip(keys, row)} | {"reports_dropped": bool(low)} for row, low in zip(rows, reports_dropped(world))],
    }
    (ROOT / "web" / "forecast.json").write_text(json.dumps(out, allow_nan=False))
    print(f"Forecast for {day.date()} from weather through {observed.date()}: {len(p)} squares, a={fitted['a']:.3f} b={fitted['b']:.3f}")
    print(f"chance of a reported fire: median {np.median(p):.2%}, highest {p.max():.2%}; expected squares with a fire {p.sum():.1f} (usual for the month {fitted['usual'][day.month].sum():.1f})")


if __name__ == "__main__":
    main()
