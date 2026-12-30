"""Everything to run once a day.

    uv run python -m embercast.daily

The steps are independent: if one source is down, the others still run. Failed
steps are tried again a few times, because Wi-Fi may be off when the computer wakes.
"""

import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import date

from embercast import live, score_live, weather_forecast

WAITS = (10, 30, 60, 120)  # minutes before each new try


@contextmanager
def awake():
    """Keep a Mac from sleeping while the steps run, but not while waiting to try again."""
    keeper = subprocess.Popen(["caffeinate", "-i"]) if shutil.which("caffeinate") else None
    try:
        yield
    finally:
        if keeper:
            keeper.terminate()
            keeper.wait()


def run(steps) -> list[str]:
    """Run every step and return the names of the ones that failed."""
    failed = []
    with awake():
        for name, step in steps:
            try:
                step()
            except Exception:
                traceback.print_exc()
                failed.append(name)
    return failed


def main() -> None:
    steps = {"map": live.main, "weather forecast": weather_forecast.main, "scores": score_live.main}
    started = date.today()
    failed = run(steps.items())
    for minutes in WAITS:
        if not failed:
            return
        print(f"Trying again in {minutes} minutes: {', '.join(failed)}", flush=True)
        time.sleep(minutes * 60)
        if date.today() != started:  # slept past midnight, so a new day needs every step
            started, failed = date.today(), list(steps)
        failed = run((name, steps[name]) for name in failed)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
