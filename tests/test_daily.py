from embercast.daily import run


def test_one_failure_is_reported_and_does_not_stop_the_rest():
    done = []

    def broken():
        raise OSError("source is down")

    assert run([("a", broken), ("b", lambda: done.append("b"))]) == ["a"]
    assert done == ["b"]
