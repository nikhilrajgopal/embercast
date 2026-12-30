from datetime import date

import pytest

from embercast import daily


@pytest.fixture
def calls(monkeypatch):
    """Replace the real steps and the waiting. `calls.broken` is how many times the map fails."""

    class Calls(list):
        broken = 0
        today = date(2027, 1, 5)

    log = Calls()

    def map_step():
        log.append("map")
        if log.count("map") <= log.broken:
            raise OSError("no network yet")

    class Today(date):
        @classmethod
        def today(cls):
            return log.today

    monkeypatch.setattr(daily.live, "main", map_step)
    monkeypatch.setattr(daily.weather_forecast, "main", lambda: log.append("weather"))
    monkeypatch.setattr(daily.score_live, "main", lambda: log.append("scores"))
    monkeypatch.setattr(daily.time, "sleep", lambda seconds: log.append(seconds // 60))
    monkeypatch.setattr(daily, "date", Today)
    return log


def test_no_waiting_when_all_is_well(calls):
    daily.main()
    assert calls == ["map", "weather", "scores"]


def test_only_the_failed_step_is_tried_again(calls):
    calls.broken = 3
    daily.main()
    assert calls == ["map", "weather", "scores", 10, "map", 30, "map", 60, "map"]


def test_gives_up_and_says_so(calls):
    calls.broken = 99
    with pytest.raises(SystemExit, match="map"):
        daily.main()
    assert calls.count("map") == 5


def test_a_new_day_runs_every_step(calls, monkeypatch):
    calls.broken = 1

    def sleep(seconds):
        calls.append("wait")
        calls.today = date(2027, 1, 6)

    monkeypatch.setattr(daily.time, "sleep", sleep)
    daily.main()
    assert calls == ["map", "weather", "scores", "wait", "map", "weather", "scores"]
