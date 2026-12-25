import numpy as np

from embercast import level
from embercast.level import follow_level


def example(days=400):
    rng = np.random.default_rng(0)
    p = np.full((days, 3), 0.3)
    return p, (rng.random(p.shape) < [0.3, 0.05, 0.6]).astype("float32")


def test_moves_toward_what_was_reported():
    p, y = example()
    q = follow_level(p, y, lag=2, window=120, k=3)[-1]
    assert abs(q[0] - 0.3) < 0.08 and q[1] < 0.12 and q[2] > 0.4


def test_no_history_means_no_change():
    p, y = example()
    assert np.allclose(follow_level(p, y, lag=2, window=120, k=3)[:2], p[:2])


def sees_the_future(lag=2, day=200):
    """Change everything newer than day - lag. Does the forecast for `day` move?"""
    p, y = example()
    before = level.follow_level(p, y, lag, 60, 3)[day]
    y[day - lag + 1 :] = 1 - y[day - lag + 1 :]
    return not np.array_equal(before, level.follow_level(p, y, lag, 60, 3)[day])


def test_cannot_see_past_the_cutoff():
    assert not sees_the_future()


def test_the_check_catches_a_planted_bug(monkeypatch):
    monkeypatch.setattr(level, "follow_level", lambda p, y, lag, *rest: follow_level(p, y, lag - 1, *rest))
    assert sees_the_future()
