import numpy as np
import pandas as pd
import pytest

from exercises.stage1.baseline import brier_skill, fit_climatology
from exercises.stage1.labels import assign_cells, build_labels


@pytest.fixture
def cells():
    """A 2 x 3 grid. Cell 5 is outside California."""
    rows = [(r, c, 40.0 - 0.25 * r, -120.0 + 0.25 * c) for r in range(2) for c in range(3)]
    df = pd.DataFrame(rows, columns=["row", "col", "lat", "lon"])
    df["in_california"] = [True] * 5 + [False]
    df.index.name = "cell"
    return df


def fires_at(*rows):
    df = pd.DataFrame(rows, columns=["discovered", "lat", "lon"])
    df["discovered"] = pd.to_datetime(df["discovered"], utc=True)
    return df


NOON = "2024-07-01T19:00Z"


# TODO 1
def test_assigns_nearest_cell(cells):
    fires = fires_at((NOON, 40.0, -120.0), (NOON, 39.80, -119.70), (NOON, 40.1, -119.45))
    assert assign_cells(fires, cells).tolist() == [0, 4, 2]


def test_keeps_the_fires_index(cells):
    fires = fires_at((NOON, 40.0, -120.0), (NOON, 39.75, -120.0))
    fires.index = [7, 3]
    assert assign_cells(fires, cells).to_dict() == {7: 0, 3: 3}


def test_bad_coordinates_become_na(cells):
    fires = fires_at((NOON, None, -120.0), (NOON, 0.0, 0.0), (NOON, 40.2, -120.0), (NOON, 40.0, -120.0))
    assert assign_cells(fires, cells).isna().tolist() == [True, True, True, False]


# TODO 2
def test_every_california_cell_and_day_appears_once(cells):
    days = pd.date_range("2024-07-01", "2024-07-03")
    labels = build_labels(fires_at((NOON, 40.0, -120.0)), cells, days)
    assert list(labels.columns) == ["cell", "day", "fire"]
    assert len(labels) == 5 * 3
    assert not labels.duplicated(["cell", "day"]).any()
    assert labels["cell"].tolist() == sorted(labels["cell"])
    assert labels["fire"].sum() == 1


def test_two_fires_in_one_cell_day_count_once(cells):
    fires = fires_at((NOON, 40.0, -120.0), (NOON, 40.01, -120.0))
    labels = build_labels(fires, cells, pd.DatetimeIndex(["2024-07-01"]))
    assert labels["fire"].tolist() == [1, 0, 0, 0, 0]


def test_uses_the_pacific_date(cells):
    # 03:00 UTC on July 2 is 8 pm on July 1 in California.
    fires = fires_at(("2024-07-02T03:00Z", 40.0, -120.0))
    labels = build_labels(fires, cells, pd.date_range("2024-07-01", "2024-07-02"))
    assert labels.loc[labels["fire"] == 1, "day"].tolist() == [pd.Timestamp("2024-07-01")]


def test_ignores_fires_elsewhere(cells):
    fires = fires_at((NOON, 39.75, -119.5), (NOON, 0.0, 0.0), ("2023-07-01T19:00Z", 40.0, -120.0))
    labels = build_labels(fires, cells, pd.DatetimeIndex(["2024-07-01"]))
    assert labels["fire"].sum() == 0


# TODO 3
def test_climatology_shrinks_toward_the_month():
    labels = pd.DataFrame(
        {
            "cell": [0] * 10 + [1] * 10,
            "day": list(pd.date_range("2024-01-01", periods=10)) * 2,
            "fire": [1] * 4 + [0] * 16,
        }
    )
    p = fit_climatology(labels, strength=10)
    # The statewide January rate is 4 / 20 = 0.2.
    assert p.loc[(0, 1)] == pytest.approx((4 + 10 * 0.2) / 20)
    assert p.loc[(1, 1)] == pytest.approx((0 + 10 * 0.2) / 20)


def test_climatology_keeps_months_apart():
    labels = pd.DataFrame(
        {"cell": [0, 0], "day": pd.to_datetime(["2024-01-01", "2024-07-01"]), "fire": [0, 1]}
    )
    p = fit_climatology(labels)
    assert p.loc[(0, 1)] == pytest.approx(0)
    assert p.loc[(0, 7)] == pytest.approx(1)


# TODO 4
def test_brier_skill():
    y, reference = np.array([1, 0]), np.array([0.5, 0.5])
    assert brier_skill(y, y, reference) == pytest.approx(1)
    assert brier_skill(y, reference, reference) == pytest.approx(0)
    assert brier_skill(y, 1 - y, reference) == pytest.approx(-3)
