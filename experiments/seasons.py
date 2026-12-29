"""Exploratory: is the live forecast reliable in and out of fire season?

    uv run python -m experiments.seasons

Plan in docs/PROTOCOL.md, "Reliability by season for the live method".
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from embercast.evaluate import block_weights, interval, reliability, skill, skill_interval
from embercast.features import LIVE_LAG
from embercast.level import follow_level
from embercast.live import K, WINDOW
from experiments.explore import RESULTS
from experiments.reporting import forecasts

FIRE_SEASON = (6, 7, 8, 9, 10)


def ratio(y, p, days, reps=4000, block=7, seed=0):
    """Reported / expected fires in the chosen days, resampling whole blocks of the year."""
    w = block_weights(len(y), reps, block, seed)
    a, b = np.where(days, y.sum(axis=1), 0), np.where(days, p.sum(axis=1), 0)
    return float(a.sum() / b.sum()), interval((w @ a) / (w @ b))


def summarize(y, p, reference, months) -> dict:
    season = np.isin(months, FIRE_SEASON)
    out = {}
    for name, days in {"fire_season": season, "rest_of_year": ~season}.items():
        value, limits = ratio(y, p, days)
        out[name] = {
            "days": int(days.sum()), "reported": float(y[days].sum()), "expected": float(p[days].sum()),
            "actual_over_forecast": value, "interval": limits,
            "brier_skill": skill(y[days], p[days], reference[days]),
            "brier_skill_interval": skill_interval(y[days], p[days], reference[days]),
            "reliability": reliability(y[days], p[days]),
        }
    out["months"] = {int(m): float(y[months == m].sum() / p[months == m].sum()) for m in np.unique(months)}
    return out


def live_method(fit, learn, score) -> dict:
    b, days, _, _, p = forecasts(fit, learn, score)
    q = follow_level(p["recent_fires"], b.y, LIVE_LAG, WINDOW, K)
    keep = np.asarray((days.year == score) & (days.month <= (11 if score == 2026 else 12)))
    return summarize(b.y[keep], q[keep], b.reference[keep], np.asarray(days.month[keep]))


if __name__ == "__main__":
    setups = [((2021, 2022, 2023), 2024, 2025), ((2021, 2022, 2023, 2024), 2025, 2026)]
    with ThreadPoolExecutor(2) as pool:
        result = dict(zip(("2025", "2026"), pool.map(lambda a: live_method(*a), setups)))
    (RESULTS / "seasons.json").write_text(json.dumps(result, indent=1))
    for year, r in result.items():
        for s in ("fire_season", "rest_of_year"):
            v = r[s]
            print(year, f"{s:13s} actual/forecast {v['actual_over_forecast']:.2f} [{v['interval'][0]:.2f}, {v['interval'][1]:.2f}]  Brier skill {v['brier_skill']:+.3f} [{v['brier_skill_interval'][0]:+.3f}, {v['brier_skill_interval'][1]:+.3f}]")
            print("   bins", " ".join(f"{a:.3f}/{o:.3f}" for a, o, _ in v["reliability"][5:]))
        print("   months", {m: round(x, 2) for m, x in r["months"].items()})
