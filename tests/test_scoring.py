"""Are the error bars honest? Simulate worlds where the true answer is known."""

import numpy as np
import pytest

from embercast.evaluate import gain_interval, reliability


def simulate(rng, days=182, cells=100):
    """Two equally good forecasts in a world with surprises.

    A shared shock (a lightning burst, say) lingers for days and hits every cell,
    and neither forecast sees it. That is what ties errors together. Without it,
    treating rows as independent looks harmless: an earlier version of this
    simulation made that mistake and got 88-90% coverage.
    """
    shock = np.zeros(days)
    for d in range(1, days):
        shock[d] = 0.6 * shock[d - 1] + rng.normal(0, 0.5)
    truth = 1 / (1 + np.exp(2.5 - shock))[:, None]
    y = (rng.random((days, cells)) < truth).astype(float)
    # The forecasts lean opposite ways, swapping at random from week to week.
    lean = np.repeat(rng.choice([-1, 1], days // 7 + 1), 7)[:days, None]
    a, b = (1 / (1 + np.exp(2.3 - s * 0.3 * lean)) * np.ones(cells) for s in (1, -1))
    return y, a, b, np.full((days, cells), y.mean())


def coverage(block, by_row=False, worlds=150):
    """How often the 95% interval contains the true gain, which averages zero."""
    rng, hits = np.random.default_rng(1), 0
    for _ in range(worlds):
        y, a, b, reference = simulate(rng)
        if by_row:  # the common mistake: treat every row as independent
            y, a, b, reference = (v.reshape(-1, 1) for v in (y, a, b, reference))
        _, (low, high) = gain_interval(y, a, b, reference, reps=200, block=block)
        hits += low <= 0 <= high
    return hits / worlds


def test_week_blocks_give_honest_intervals():
    assert 0.90 <= coverage(block=7) <= 0.99


def test_treating_rows_as_independent_is_overconfident():
    assert coverage(block=1, by_row=True, worlds=40) < 0.80


def test_reliability_exposes_an_overconfident_forecast():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 9, (500, 100))
    y = (rng.random(p.shape) < p).astype(float)
    honest = max(abs(m - o) for m, o, _ in reliability(y, p))
    inflated = max(abs(m - o) for m, o, _ in reliability(y, np.minimum(p * 1.5, 1)))
    assert honest < 0.02 < inflated
