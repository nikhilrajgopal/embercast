"""Experiments on the 2024 validation year.

    uv run python -m experiments.explore placebo
"""

import json
import sys
from pathlib import Path

import numpy as np

from embercast import models
from embercast.evaluate import capture, gain_interval, logloss, precision_recall_at, ranking, skill, skill_interval
from embercast.features import (
    ACTIVITY, LIVE_LAG, PLACE_TIME, WEATHER_INPUTS, build_inputs, load_world, rolling, shift, table, target,
)

FIT, CHECK = (2021, 2022, 2023), (2024,)
RESULTS = Path(__file__).resolve().parent.parent / "results"


class Bench:
    def __init__(self, large=False, last_year=2024, fit=FIT, check=CHECK):
        self.world = load_world(last_year)
        self.fit_years, self.check_years = fit, check
        source = self.world.large if large else self.world.count
        self.cube = (source > 0).astype("float32")
        self.y = target(self.world, self.cube, check)
        self.reference = models.climatology(self.world, self.cube, fit, check)

    def inputs(self, lag=LIVE_LAG, weather=None):
        return build_inputs(self.world, self.cube, lag, self.fit_years, weather)

    def predict(self, model, inputs, names):
        model.fit(table(self.world, inputs, names, self.fit_years), target(self.world, self.cube, self.fit_years).ravel())
        p = model.predict_proba(table(self.world, inputs, names, self.check_years))[:, 1]
        return p.reshape(self.y.shape)

    def score(self, p):
        return {
            "brier_skill": skill(self.y, p, self.reference),
            "brier_interval": skill_interval(self.y, p, self.reference),
            "log_skill": skill(self.y, p, self.reference, logloss),
            "log_interval": skill_interval(self.y, p, self.reference, logloss),
            "capture": capture(self.y, p),
        }

    def gain(self, new, old):
        return {
            "brier": gain_interval(self.y, new, old, self.reference),
            "log": gain_interval(self.y, new, old, self.reference, logloss),
        }


def wrong_year(world):
    """Weather from the same place and calendar day, but a different year."""
    days, years = world.days, np.unique(world.days.year)
    donor = {y: years[i - 1] for i, y in enumerate(years)}
    start = {y: np.flatnonzero(days.year == y)[0] for y in years}
    index = [start[donor[d.year]] + min(d.day_of_year, 365) - 1 for d in days]
    return {name: a[index] for name, a in world.weather.items()}


def linear(large):
    b = Bench(large)
    x = b.inputs()
    sets = {"place": PLACE_TIME, "weather": PLACE_TIME + WEATHER_INPUTS, "everything": PLACE_TIME + WEATHER_INPUTS + ACTIVITY}
    p = {k: b.predict(models.logistic(), x, names) for k, names in sets.items()}
    return {k: b.score(v) for k, v in p.items()} | {"weather_gain": b.gain(p["weather"], p["place"])}


def placebo(large):
    """Claim 4: the weather gain must vanish with the wrong year's weather."""
    b = Bench(large)
    place = b.predict(models.boosting(), b.inputs(), PLACE_TIME)
    names = PLACE_TIME + WEATHER_INPUTS
    real = b.predict(models.boosting(), b.inputs(), names)
    fake = b.predict(models.boosting(), b.inputs(weather=wrong_year(b.world)), names)
    return {"real": b.gain(real, place), "wrong_year": b.gain(fake, place)}


def data_age(large):
    b = Bench(large)
    place = b.predict(models.boosting(), b.inputs(), PLACE_TIME)
    return {lag: b.gain(b.predict(models.boosting(), b.inputs(lag), PLACE_TIME + WEATHER_INPUTS), place) for lag in (0, 1, 2, 3, 5, 7, 14)}


def activity(large):
    """Do recent fires predict new ones, or only reveal a changed base rate?

    If a cell's reporting changed for good, last year's count should help as much
    as last month's.
    """
    b = Bench(large)
    x = b.inputs()
    count = np.where(b.world.usable, b.world.count, 0).astype("float32")
    for d in (90, 365):
        x[f"here_{d}d"] = shift(rolling(count, d, "sum"), LIVE_LAG)
    # Only news older than a month: no short-lived clustering can get through.
    x["here_365d_old"] = shift(rolling(count, 335, "sum"), 30)
    sets = {
        "place": [], "state_7d": ["fires_state_7d"], "nearby_7d": ["fires_nearby_7d"], "here_30d": ["fires_here_30d"],
        "here_365d": ["here_365d"], "here_month_old_or_more": ["here_365d_old"], "here_30d+365d": ["fires_here_30d", "here_365d"],
    }
    p = {k: b.predict(models.boosting(), x, PLACE_TIME + extra) for k, extra in sets.items()}
    before = b.reference.mean(axis=0) * len(b.y)
    change = b.y.sum(axis=0) - before
    order = np.argsort(-np.abs(change))
    gained = (((p["place"] - b.y) ** 2) - ((p["here_30d"] - b.y) ** 2)).sum(axis=0)
    cells = b.world.cells[b.world.usable.ravel()].iloc[order[:8]]
    return {k: b.gain(v, p["place"]) for k, v in p.items() if k != "place"} | {
        "share_of_gain_in_20_most_changed_cells": float(gained[order[:20]].sum() / gained.sum()),
        "most_changed": [[round(r.lat, 2), round(r.lon, 2), float(b.y[:, i].sum()), round(float(before[i]), 1)] for i, r in zip(order[:8], cells.itertuples())],
    }


def activity_without_surges(large):
    """Exploratory: does the fires_here_30d gain survive without the cells that surged in 2024?

    Cells are picked by their 2024 outcome, so this is a robustness check, not a claim.
    """
    b = Bench(large)
    x = b.inputs()
    place = b.predict(models.boosting(), x, PLACE_TIME)
    here = b.predict(models.boosting(), x, PLACE_TIME + ["fires_here_30d"])
    change = np.abs(b.y.sum(axis=0) - b.reference.mean(axis=0) * len(b.y))
    out = {}
    for drop in (0, 20, 50, 100):
        keep = np.argsort(-change)[drop:]
        out[f"drop_{drop}_most_changed"] = {
            "brier": gain_interval(b.y[:, keep], here[:, keep], place[:, keep], b.reference[:, keep]),
            "log": gain_interval(b.y[:, keep], here[:, keep], place[:, keep], b.reference[:, keep], logloss),
        }
    return out


def bakeoff(large):
    """Model comparison under the selection rule in docs/VALIDATION_2024.md."""
    import time

    b = Bench(large)
    x = b.inputs()
    sets = {"weather": PLACE_TIME + WEATHER_INPUTS, "everything": PLACE_TIME + WEATHER_INPUTS + ACTIVITY}
    out = {"climatology": b.score(b.reference) | ranking(b.y, b.reference) | at_top(b.y, b.reference)}
    for set_name, names in sets.items():
        p, seconds = {}, {}
        for name, make in [("logistic", models.logistic), ("forest", models.forest), ("boosting", models.boosting)]:
            start = time.time()
            p[name] = b.predict(make(), x, names)
            seconds[name] = time.time() - start
        start = time.time()
        p["boosting_5_seeds"] = np.mean([p["boosting"]] + [b.predict(models.boosting(seed=s), x, names) for s in range(1, 5)], axis=0)
        seconds["boosting_5_seeds"] = seconds["boosting"] + time.time() - start
        p["logistic+boosting"] = (p["logistic"] + p["boosting"]) / 2
        seconds["logistic+boosting"] = seconds["logistic"] + seconds["boosting"]
        order = list(p)
        for i, name in enumerate(order):
            row = b.score(p[name]) | ranking(b.y, p[name]) | at_top(b.y, p[name]) | {"seconds": round(seconds[name], 1)}
            row["gain_over_simpler"] = {o: b.gain(p[name], p[o]) for o in order[:i]}
            out[f"{set_name}/{name}"] = row
    return out


def at_top(y, p):
    precision, recall = precision_recall_at(y, p)
    return {"precision_top10": precision, "recall_top10": recall}


def tune(large):
    b = Bench(large)
    x, names, out = b.inputs(), PLACE_TIME + WEATHER_INPUTS + ACTIVITY, {}
    for leaves, trees, rate, minimum in [(7, 300, 0.05, 300), (7, 600, 0.03, 1000), (15, 200, 0.03, 300), (15, 400, 0.03, 1000), (31, 200, 0.03, 1000), (31, 400, 0.03, 300)]:
        p = b.predict(models.boosting(max_leaf_nodes=leaves, max_iter=trees, learning_rate=rate, min_samples_leaf=minimum), x, names)
        out[f"leaves={leaves} trees={trees} rate={rate} min={minimum}"] = [round(skill(b.y, p, b.reference), 4), round(skill(b.y, p, b.reference, logloss), 4)]
    return out


if __name__ == "__main__":
    name, large = sys.argv[1], "large" in sys.argv[2:]
    result = globals()[name](large)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}{'_large' if large else ''}.json").write_text(json.dumps(result, indent=1))
