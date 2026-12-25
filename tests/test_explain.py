"""Shares must add up to the forecast and land on the inputs that caused them."""

import numpy as np
from scipy.special import expit, logit

from embercast import explain
from embercast.features import ACTIVITY, WEATHER_INPUTS

NAMES = ["place", "heat", "wind", "fires"]
GROUPS = {"heat": ["heat"], "wind": ["wind"], "fires": ["fires"]}


def predict(x):
    """Wind only matters when it is hot. Fires do nothing."""
    return expit(-3 + x[:, 0] + 0.5 * x[:, 1] + 0.8 * x[:, 1] * x[:, 2])


def example():
    rng = np.random.default_rng(0)
    return rng.normal(size=(5, 4)), rng.normal(size=(20, 5, 4))


def biggest_error():
    today, usual = example()
    base, share = explain.shares(predict, today, usual, NAMES, GROUPS)
    heat, wind = today[:, 1], today[:, 2]
    h, w = usual[..., 1], usual[..., 2]
    # The two orders, averaged by hand.
    by_hand = 0.5 * (0.8 * h * (wind - w) + 0.8 * heat * (wind - w)).mean(axis=0)
    total = base + sum(share.values()) - logit(predict(today))
    return max(np.abs(total).max(), np.abs(share["wind"] - by_hand).max(), np.abs(share["fires"]).max())


def test_shares_add_up_and_match_the_hand_calculation():
    assert biggest_error() < 1e-9


def test_the_check_catches_a_planted_bug(monkeypatch):
    monkeypatch.setattr(explain, "factorial", lambda n: 1)  # wrong weights
    assert biggest_error() > 0.1


def test_every_changing_input_is_in_one_group():
    grouped = [n for members in explain.GROUPS.values() for n in members]
    assert sorted(grouped) == sorted(WEATHER_INPUTS + ACTIVITY)
