"""Stage 3: do calibrated probabilities beat raw ones on a new year?

    uv run python run_calibration.py            # development: fit 2021-2023, calibrate 2024, score 2025
    uv run python run_calibration.py --final    # fit 2021-2024, calibrate 2025, score 2026. Once.

Claims are in docs/PROTOCOL.md.
"""

import json
import sys

import numpy as np

from embercast import models
from embercast.calibration import calibrate, fit_platt
from embercast.evaluate import gain_interval, logloss, reliability
from embercast.features import PLACE_TIME, WEATHER_INPUTS
from experiments.explore import RESULTS, Bench

MODELS = {"boosting": models.boosting, "logistic": models.logistic}  # first is primary
FIRE_SEASON = (6, 7, 8, 9, 10)


def compare(y, raw, fixed, reference):
    return {
        "brier_gain": gain_interval(y, fixed, raw, reference),
        "log_gain": gain_interval(y, fixed, raw, reference, logloss),
        "actual_over_forecast_raw": float(y.sum() / raw.sum()),
        "actual_over_forecast_calibrated": float(y.sum() / fixed.sum()),
        "reliability_raw": reliability(y, raw),
        "reliability_calibrated": reliability(y, fixed),
    }


def assess(b, p, learn_year, score_year):
    """Learn (a, b) on one year of predictions and score them on the next."""
    days = b.world.days[np.isin(b.world.days.year, b.check_years)]
    learn, score = days.year == learn_year, days.year == score_year
    if score_year == 2026:
        score &= days.month <= 11  # late reports need time to arrive
    intercept, slope = fit_platt(p[learn], b.y[learn])
    fixed = calibrate(p, intercept, slope)
    season = np.isin(days.month, FIRE_SEASON)
    parts = {"year": score, "fire_season": score & season, "rest_of_year": score & ~season}
    return {"a": intercept, "b": slope} | {
        name: compare(b.y[m], p[m], fixed[m], b.reference[m]) for name, m in parts.items()
    }


def run(large, final):
    fit, learn, score = ((2021, 2022, 2023, 2024), 2025, 2026) if final else ((2021, 2022, 2023), 2024, 2025)
    b = Bench(large, last_year=score, fit=fit, check=(learn, score))
    x = b.inputs()
    return {name: assess(b, b.predict(make(), x, PLACE_TIME + WEATHER_INPUTS), learn, score) for name, make in MODELS.items()}


if __name__ == "__main__":
    final = "--final" in sys.argv
    path = RESULTS / ("calibration_test_2026.json" if final else "calibration_dev_2025.json")
    if final and path.exists():
        sys.exit(f"{path} exists: 2026 has been scored. A second look must be justified in the write-up.")
    result = {"all_fires": run(False, final), "large_fires": run(True, final)}
    path.write_text(json.dumps(result, indent=1))
    for target, rows in result.items():
        for name, r in rows.items():
            print(f"\n== {target} / {name}: a={r['a']:+.3f} b={r['b']:.3f}")
            for part in ("year", "fire_season", "rest_of_year"):
                s = r[part]
                show = lambda g: f"{g[0]:+.5f} [{g[1][0]:+.5f}, {g[1][1]:+.5f}]"
                print(f"{part:13s} Brier {show(s['brier_gain'])}  log {show(s['log_gain'])}  actual/forecast {s['actual_over_forecast_raw']:.2f} -> {s['actual_over_forecast_calibrated']:.2f}")
