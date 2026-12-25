"""Exploratory: fixes for changes in reporting. Plan in docs/PROTOCOL.md, Stage 4.

    uv run python -m experiments.reporting
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from embercast import models
from embercast.calibration import calibrate, fit_platt
from embercast.evaluate import logloss, reliability, skill
from embercast.features import ACTIVITY, LIVE_LAG, PLACE_TIME, WEATHER_INPUTS
from embercast.level import follow_level
from experiments.explore import RESULTS, Bench

BASE = PLACE_TIME + WEATHER_INPUTS
GRID = [(n, k) for n in (60, 120, 365) for k in (1, 3, 10)]


def forecasts(fit, learn, score):
    """Predictions for the learning and scoring years, calibrated on the learning year."""
    b = Bench(last_year=score, fit=fit, check=(learn, score))
    x = b.inputs()
    raw = {"base": b.predict(models.boosting(), x, BASE), "recent_fires": b.predict(models.boosting(), x, BASE + ACTIVITY)}
    days = b.world.days[np.isin(b.world.days.year, b.check_years)]
    first = np.asarray(days.year == learn)
    return b, days, first, raw, {k: calibrate(p, *fit_platt(p[first], b.y[first])) for k, p in raw.items()}


def compare(run, score, window, k):
    b, days, _, _, p = run
    q = {"shipped": p["base"], "level": follow_level(p["base"], b.y, LIVE_LAG, window, k), "recent_fires": p["recent_fires"],
         "recent_fires+level": follow_level(p["recent_fires"], b.y, LIVE_LAG, window, k)}
    keep = np.asarray((days.year == score) & (days.month <= (11 if score == 2026 else 12)))
    cells = b.world.cells[b.world.usable.ravel()]
    riverside = (cells.lat.between(33.5, 34) & cells.lon.between(-117.6, -115.9)).to_numpy()
    b.y, b.reference = b.y[keep], b.reference[keep]
    out = {}
    for name, v in q.items():
        v = v[keep]
        out[name] = b.score(v) | {"actual_over_forecast": float(b.y.sum() / v.sum()),
                                  "riverside_actual_over_forecast": float(b.y[:, riverside].sum() / v[:, riverside].sum())}
        out[name]["reliability"] = reliability(b.y, v)
        if name != "shipped":
            out[name]["gain"] = b.gain(v, q["shipped"][keep])
    out["recent_fires+level"]["gain_over_level"] = b.gain(q["recent_fires+level"][keep], q["level"][keep])
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        old, new = pool.map(lambda a: forecasts(*a), [((2021, 2022, 2023), 2024, 2025), ((2021, 2022, 2023, 2024), 2025, 2026)])
    b, _, first, raw, _ = old
    y, reference = b.y[first], b.reference[first]
    grid = {f"{n},{k}": skill(y, follow_level(raw["base"][first], y, LIVE_LAG, n, k), reference, logloss) for n, k in GRID}
    window, k = GRID[int(np.argmax(list(grid.values())))]
    result = {"chosen_on_2024": {"window": window, "k": k}, "log_skill_2024": grid,
              "2025": compare(old, 2025, window, k), "2026": compare(new, 2026, window, k)}
    (RESULTS / "reporting.json").write_text(json.dumps(result, indent=1))
    print(result["chosen_on_2024"], {a: round(v, 4) for a, v in grid.items()})
    show = lambda g: f"{g[0]:+.4f} [{g[1][0]:+.4f}, {g[1][1]:+.4f}]"
    for year in ("2025", "2026"):
        for name, r in result[year].items():
            print(year, f"{name:19s} Brier {r['brier_skill']:+.4f} log {r['log_skill']:+.4f} capture {r['capture']:.3f} act/fcst {r['actual_over_forecast']:.2f} riverside {r['riverside_actual_over_forecast']:.2f}",
                  "" if name == "shipped" else f"gain Brier {show(r['gain']['brier'])} log {show(r['gain']['log'])}")
        print(year, "both over level alone: log", show(result[year]["recent_fires+level"]["gain_over_level"]["log"]))
