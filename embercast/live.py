"""Make the forecast that the map shows.

    uv run python -m embercast.live
    uv run python -m http.server 8000 --bind 127.0.0.1 --directory web

Boosting on place, two-day-old weather and recent fires, fitted on 2021-2024 and
calibrated on 2025. Each square then follows its last 60 days of reports. Chosen in
docs/STAGE4_REPORTING.md. Every forecast is kept in data/live/forecasts, to be
scored later against what happened.
"""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
import xarray as xr
from scipy.special import expit, logit

from embercast import models
from embercast.calibration import calibrate, fit_platt
from embercast.config import DATA
from embercast.download import fetch_all_weather, fetch_fires
from embercast.explain import shares
from embercast.features import ACTIVITY, LIVE_LAG, PLACE_TIME, WEATHER_INPUTS, build_inputs, load_world, table, target
from embercast.level import follow_level

NAMES = PLACE_TIME + WEATHER_INPUTS + ACTIVITY
WINDOW, K = 60, 3  # chosen on 2024
FIT_YEARS, CALIBRATION_YEAR = (2021, 2022, 2023, 2024), 2025
LIVE = DATA / "live"  # apart from data/, so the files behind the frozen test never change
MODEL = LIVE / "model_recent_fires.joblib"
ROOT = DATA.parent


def fit_model() -> dict:
    """Fitted once, then kept."""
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


def refresh(today: date) -> int:
    """Return the last year that has weather.

    Fetch this year's fires, and weather for every year since the calibration year, unless its live file is already complete."""
    for year in {today.year, (today - timedelta(days=90)).year}:  # recent records still change
        fetch_fires(date(year, 1, 1), date(year + 1, 1, 1)).to_parquet(LIVE / f"fires_{year}.parquet")
    for year in range(CALIBRATION_YEAR + 1, today.year + 1):
        path = LIVE / f"weather_{year}.nc"
        if path.exists():
            with xr.open_dataset(path) as saved:
                if pd.Timestamp(saved.day.values[-1]).date() >= min(date(year, 12, 31), today - timedelta(days=1)):
                    continue
        try:
            weather = fetch_all_weather(date(year, 1, 1), min(date(year, 12, 31), today))
        except requests.HTTPError as error:
            # Weather is two days late, so a new year has none on January 1.
            if year == today.year and "does not intersect actual time range" in error.response.text:
                return year - 1
            raise
        weather.to_netcdf(path, engine="netcdf4")
    return today.year


def extend(world, extra: int):
    """Add `extra` days with unknown weather, so there is a row for the forecast day."""
    blank = lambda a: np.concatenate([a, np.full((extra, *a.shape[1:]), np.nan, dtype=a.dtype)])
    days = world.days.append(pd.date_range(world.days[-1] + pd.Timedelta(days=1), periods=extra))
    return replace(
        world, days=days, weather={n: blank(a) for n, a in world.weather.items()},
        count=np.nan_to_num(blank(world.count)), large=np.nan_to_num(blank(world.large)),
    )


def all_inputs(world, fit_years=FIT_YEARS) -> dict[str, np.ndarray]:
    """Inputs for every day up to LIVE_LAG after the last observed weather: {name: (day, row, col)}."""
    longer = extend(world, LIVE_LAG)
    return build_inputs(longer, (longer.count > 0).astype("float32"), LIVE_LAG, fit_years)


def latest(x: dict) -> dict[str, np.ndarray]:
    """The last day is the forecast. The ones before it show what was expected lately."""
    return {name: np.asarray(a[-(WINDOW + LIVE_LAG):]) for name, a in x.items()}


def forecast_inputs(world, fit_years=FIT_YEARS) -> dict[str, np.ndarray]:
    return latest(all_inputs(world, fit_years))


def reasons(fitted, world, everything: dict, day: pd.Timestamp, before_level: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, dict]:
    """The model's chance on a usual day in 2021-2024 in the same month, and {group: what it multiplies those odds by}."""
    here = world.usable
    days = np.flatnonzero((world.days.month == day.month) & np.isin(world.days.year, FIT_YEARS))[::4]
    today = np.column_stack([everything[n][-1][here] for n in NAMES])
    usual = np.stack([np.asarray(everything[n])[days][:, here] for n in NAMES], axis=-1)
    base, share = shares(lambda x: fitted["model"].predict_proba(x)[:, 1], today, usual, NAMES)
    share = {g: fitted["b"] * s for g, s in share.items()}  # calibration stretches the log odds by b
    share["recent_fires"] = share["recent_fires"] + logit(p) - logit(before_level)  # follow_level uses recent reports too
    base = fitted["a"] + fitted["b"] * base
    if not np.allclose(base + sum(share.values()), logit(p), atol=1e-3):
        raise ValueError("the reasons do not add up to the forecast")
    return expit(base), {g: np.exp(s) for g, s in share.items()}


def reports_dropped(world) -> np.ndarray:
    """Busy squares whose January-November 2026 fire days were under half their 2021-2024 average.

    The forecast follows recent reports, but may still be too high there.
    """
    fire = (world.count > 0) & np.asarray(world.days.month <= 11)[:, None, None]
    before = fire[np.isin(world.days.year, FIT_YEARS)].sum(axis=0) / len(FIT_YEARS)
    recent = fire[world.days.year == 2026].sum(axis=0)
    return ((before >= 20) & (recent < before / 2))[world.usable]


def main() -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    world = load_world(refresh(now.date()), newer=LIVE)
    fitted = fit_model()
    everything = all_inputs(world)
    x = latest(everything)
    here = world.usable
    raw = fitted["model"].predict_proba(np.column_stack([x[n][:, here].ravel() for n in NAMES]))[:, 1]
    expected = calibrate(raw, fitted["a"], fitted["b"]).reshape(-1, here.sum())
    reported = (extend(world, LIVE_LAG).count[-len(expected):, here] > 0).astype("float32")
    p = follow_level(expected, reported, LIVE_LAG, WINDOW, K)[-1]
    observed = world.days[-1]
    day = observed + pd.Timedelta(days=LIVE_LAG)
    typical, why = reasons(fitted, world, everything, day, expected[-1], p)
    cells = world.cells[here.ravel()]
    column = lambda name: x[name][-1][here]
    rows = zip(
        cells.lat, cells.lon, p, fitted["usual"][day.month], (column("max_temp") - 273.15) * 9 / 5 + 32,
        column("min_humidity"), column("days_since_rain"), column("energy_release_unusual"),
    )
    keys = ("lat", "lon", "p", "usual", "max_temp_f", "min_humidity", "days_since_rain", "dryness_vs_normal")
    past = json.loads((ROOT / "results" / "reporting.json").read_text())["2026"]["recent_fires+level"]
    squares = [
        {k: round(float(v), 5) for k, v in zip(keys, row)}
        | {"reports_dropped": bool(low), "typical": round(float(typical[i]), 5), "why": {g: round(float(m[i]), 3) for g, m in why.items()}}
        for i, (row, low) in enumerate(zip(rows, reports_dropped(world)))
    ]
    seasons = json.loads((ROOT / "results" / "seasons.json").read_text())["2026"]
    out = {
        "forecast_day": str(day.date()), "weather_day": str(observed.date()), "made_at": now.isoformat(timespec="minutes"),
        "cell_size": 0.25,
        "track_record": {
            "actual_over_forecast": past["actual_over_forecast"], "bins": past["reliability"],
            "by_season": {s: seasons[s]["actual_over_forecast"] for s in ("fire_season", "rest_of_year")}},
        "cells": squares,
    }
    text = json.dumps(out, allow_nan=False)
    (ROOT / "web" / "forecast.json").write_text(text)
    (LIVE / "forecasts").mkdir(exist_ok=True)
    (LIVE / "forecasts" / f"{day.date()}_made_{now:%Y%m%dT%H%M%S}.json").write_text(text)
    print(f"Forecast for {day.date()} from weather through {observed.date()}: {len(p)} squares, a={fitted['a']:.3f} b={fitted['b']:.3f}")
    print(f"chance of a reported fire: median {np.median(p):.2%}, highest {p.max():.2%}; expected squares with a fire {p.sum():.1f} (usual for the month {fitted['usual'][day.month].sum():.1f})")


if __name__ == "__main__":
    main()
