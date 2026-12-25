"""Live scores must use the right day, square and forecast."""

import numpy as np
import pandas as pd

from embercast import score_live

CELLS = pd.DataFrame({
    "row": [0, 0, 1, 1], "col": [0, 1, 0, 1], "lat": [36.0, 36.0, 35.75, 35.75], "lon": [-120.0, -119.75, -120.0, -119.75],
})


def forecast(day, made, p):
    return {"forecast_day": day, "made_at": made, "cells": [
        {"lat": 36.0, "lon": -120.0, "p": p, "usual": 0.5}, {"lat": 36.0, "lon": -119.75, "p": 0.1, "usual": 0.5}]}


def test_late_and_recent_forecasts_are_left_out():
    all_of_them = [
        forecast("2027-01-10", "2027-01-09T08:00-08:00", 0.2),
        forecast("2027-01-10", "2027-01-10T08:00-08:00", 0.3),
        forecast("2027-01-10", "2027-01-11T08:00-08:00", 0.9),  # made after the day
        forecast("2027-01-30", "2027-01-30T08:00-08:00", 0.4),  # reports still arriving
    ]
    chosen = score_live.choose(all_of_them, pd.Timestamp("2027-02-01"))
    assert [f["cells"][0]["p"] for f in chosen] == [0.3]


def test_score_uses_the_pacific_day_and_the_right_square():
    fires = pd.DataFrame({
        # 11 pm on January 10 in California, then 1 am on January 11.
        "discovered": pd.to_datetime(["2027-01-11T07:00Z", "2027-01-11T09:00Z"]),
        "lat": [36.01, 36.01], "lon": [-120.01, -119.76],
    })
    row = score_live.score([forecast("2027-01-10", "2027-01-10T08:00-08:00", 0.8)], fires, CELLS).iloc[0]
    assert row.reported == 1
    assert np.isclose(row.brier, (0.2**2 + 0.1**2) / 2)
