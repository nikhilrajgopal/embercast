import pytest

from embercast import daily
from embercast.daily import run


def test_one_failure_is_reported_and_does_not_stop_the_rest():
    done = []

    def broken():
        raise OSError("source is down")

    assert run([("a", broken), ("b", lambda: done.append("b"))]) == ["a"]
    assert done == ["b"]


def test_only_the_failed_step_is_tried_again(monkeypatch):
    calls = []

    def map_step():
        calls.append("map")
        if calls.count("map") == 1:
            raise OSError("no network yet")

    monkeypatch.setattr(daily.live, "main", map_step)
    monkeypatch.setattr(daily.weather_forecast, "main", lambda: calls.append("weather"))
    monkeypatch.setattr(daily.score_live, "main", lambda: calls.append("scores"))
    monkeypatch.setattr(daily.time, "sleep", lambda seconds: calls.append("wait"))
    daily.main()
    assert calls == ["map", "weather", "scores", "wait", "map"]


def test_a_second_failure_is_reported(monkeypatch):
    def broken():
        raise OSError("still down")

    monkeypatch.setattr(daily.live, "main", broken)
    monkeypatch.setattr(daily.weather_forecast, "main", lambda: None)
    monkeypatch.setattr(daily.score_live, "main", lambda: None)
    monkeypatch.setattr(daily.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="map"):
        daily.main()
