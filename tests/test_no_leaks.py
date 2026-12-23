"""Can the model see the future? Corrupt the future and look for changes.

Each check also runs against planted bugs. A check that misses its bug is
worthless, so that is a failure too.
"""

import numpy as np
import pandas as pd
import pytest

from embercast import features
from embercast.config import WEATHER
from embercast.features import World, build_inputs, cell_rate

TRAIN = (2021, 2022)


def make_world(seed=0) -> World:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2021-01-01", "2023-12-31")
    shape = (len(days), 3, 4)
    rows = [(r, c, 40 - r / 4, -120 + c / 4, True) for r in range(3) for c in range(4)]
    cells = pd.DataFrame(rows, columns=["row", "col", "lat", "lon", "in_california"])
    count = rng.poisson(0.3, shape).astype("float32")
    return World(
        days, {n: rng.gamma(2, 2, shape).astype("float32") for n in WEATHER},
        count, np.zeros(shape, "float32"), cells, np.ones(shape[1:], bool),
    )


def inputs_that_see_too_much(lag: int) -> set[str]:
    """Scramble everything newer than day - lag. Which inputs for `day` move?"""
    world, day = make_world(), 900  # mid-2023, after training
    before = build_inputs(world, (world.count > 0).astype("float32"), lag, TRAIN)
    before = {n: np.array(a[day]) for n, a in before.items()}
    for a in world.weather.values():
        a[day - lag + 1 :] += 50
    world.count[day - max(lag, 1) + 1 :] += 50
    after = build_inputs(world, (world.count > 0).astype("float32"), lag, TRAIN)
    return {n for n in before if not np.array_equal(before[n], after[n][day], equal_nan=True)}


@pytest.mark.parametrize("lag", [0, 1, 2, 5])
def test_inputs_cannot_see_past_the_cutoff(lag):
    assert inputs_that_see_too_much(lag) == set()


def late_shift(a, lag, original=features.shift):
    return original(a, max(lag - 1, 0))


def centred_rolling(a, days, how):
    flat = pd.DataFrame(a.reshape(len(a), -1))
    return getattr(flat.rolling(days, center=True), how)().to_numpy("float32").reshape(a.shape)


def normal_from_all_years(a, days, years, original=features.unusual):
    return original(a, days, np.unique(days.year))


@pytest.mark.parametrize(
    "name, bug",
    [("shift", late_shift), ("rolling", centred_rolling), ("unusual", normal_from_all_years)],
)
def test_the_leak_check_catches_planted_bugs(monkeypatch, name, bug):
    monkeypatch.setattr(features, name, bug)
    assert inputs_that_see_too_much(lag=2)


def test_cell_rate_ignores_the_year_it_describes():
    world = make_world()
    y = (world.count > 0).astype("float32")
    year = world.days.year == 2021
    before = cell_rate(y, world.days, world.usable, TRAIN)[year]
    y[year] = 1 - y[year]
    after = cell_rate(y, world.days, world.usable, TRAIN)
    assert np.array_equal(before, after[year])
    # ...but the other training year must react, or the input is dead.
    assert not np.array_equal(before[0], after[world.days.year == 2022][0])
