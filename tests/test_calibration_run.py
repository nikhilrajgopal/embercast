"""The calibrator must never learn from the year it is scored on."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_calibration
from embercast.calibration import fit_platt

DAYS = pd.date_range("2024-01-01", "2025-12-31")


def fitted_ab(change_year):
    """Flip some outcomes in one year. What (a, b) does the run learn?"""
    rng = np.random.default_rng(0)
    p = rng.beta(1, 10, (len(DAYS), 20))
    y = (rng.random(p.shape) < p).astype("float32")
    y[DAYS.year == change_year, :5] = 1
    b = SimpleNamespace(world=SimpleNamespace(days=DAYS), check_years=(2024, 2025), y=y, reference=np.full(p.shape, 0.1))
    out = run_calibration.assess(b, p, 2024, 2025)
    return out["a"], out["b"]


def test_scoring_year_cannot_change_the_calibrator():
    assert fitted_ab(change_year=2025) == fitted_ab(change_year=None)
    assert fitted_ab(change_year=2024) != fitted_ab(change_year=None)


def test_the_check_catches_a_planted_bug(monkeypatch):
    """Planted bug: the fit also sees the scoring year."""
    everything = {}

    def leaky_assess(b, p, learn_year, score_year):
        everything["a"], everything["b"] = fit_platt(p, b.y)
        return everything

    monkeypatch.setattr(run_calibration, "assess", leaky_assess)
    assert fitted_ab(change_year=2025) != fitted_ab(change_year=None)
