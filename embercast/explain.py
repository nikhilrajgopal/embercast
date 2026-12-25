"""Why is this forecast higher or lower than usual for the place and month?

Each group of inputs gets a share of the change in log odds between a usual day
and today. Inputs work together, so a group's share depends on which ones are
switched to today's values first. Shapley values average over every order.
"""

from itertools import combinations
from math import factorial

import numpy as np
from scipy.special import logit

from embercast.features import ACTIVITY

GROUPS = {
    "heat_humidity": ["max_temp", "min_humidity", "vapor_deficit", "vapor_deficit_7d", "vapor_deficit_unusual"],
    "rain_dryness": [
        "energy_release", "energy_release_7d", "energy_release_30d", "energy_release_unusual",
        "fuel_moisture", "rain", "rain_7d", "rain_30d", "rain_90d", "days_since_rain",
    ],
    "wind": ["wind_speed", "wind_max_3d", "wind_unusual"],
    "recent_fires": ACTIVITY,
}


def shares(predict, today: np.ndarray, usual: np.ndarray, names: list[str], groups=GROUPS) -> tuple[np.ndarray, dict]:
    """Split each cell's log odds into a usual-day value plus one share per group.

    `today` is (cell, input). `usual` is (day, cell, input): past days in the same
    month. Inputs in no group (place and date) keep today's values throughout.
    """
    columns = {g: [names.index(n) for n in members] for g, members in groups.items()}

    def average(switched) -> np.ndarray:
        x = np.broadcast_to(today, usual.shape).copy()
        for g in groups:
            if g not in switched:
                x[..., columns[g]] = usual[..., columns[g]]
        p = predict(x.reshape(-1, len(names)))
        return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(usual.shape[:2]).mean(axis=0)

    value = {frozenset(s): average(s) for size in range(len(groups) + 1) for s in combinations(groups, size)}
    n, out = len(groups), {}
    for g in groups:
        out[g] = sum(
            factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n) * (value[s | {g}] - value[s])
            for s in value if g not in s
        )
    return value[frozenset()], out
