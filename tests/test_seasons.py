"""Each season's numbers must come from that season's days."""

import numpy as np

from experiments import seasons


def example():
    """Forecasts are right in fire season and twice too high in the rest of the year."""
    months = np.repeat(np.arange(1, 13), 30)
    p = np.full((360, 200), 0.2)
    truth = np.where(np.isin(months, (6, 7, 8, 9, 10)), 0.2, 0.1)[:, None]
    y = (np.random.default_rng(0).random(p.shape) < truth).astype(float)
    return seasons.summarize(y, p, np.full_like(p, 0.3), months)


def test_finds_the_season_that_is_off():
    r = example()
    low, high = r["fire_season"]["interval"]
    assert low < 1 < high
    assert r["rest_of_year"]["interval"][1] < 0.6
    assert r["fire_season"]["days"] == 150


def test_the_check_catches_a_planted_bug(monkeypatch):
    monkeypatch.setattr(seasons, "FIRE_SEASON", (5, 6, 7, 8, 9))  # off by a month
    assert example()["fire_season"]["interval"][1] < 1
