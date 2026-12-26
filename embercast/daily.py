"""Everything to run once a day.

    uv run python -m embercast.daily

The steps are independent: if one source is down, the others still run. Failed
steps get one more try, because Wi-Fi may be off when the computer wakes.
"""

import sys
import time
import traceback

from embercast import live, score_live, weather_forecast

RETRY_AFTER = 600  # seconds


def run(steps) -> list[str]:
    """Run every step and return the names of the ones that failed."""
    failed = []
    for name, step in steps:
        try:
            step()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    return failed


def main() -> None:
    steps = {"map": live.main, "weather forecast": weather_forecast.main, "scores": score_live.main}
    failed = run(steps.items())
    if failed:
        print(f"Trying again in {RETRY_AFTER // 60} minutes: {', '.join(failed)}", flush=True)
        time.sleep(RETRY_AFTER)
        failed = run((name, steps[name]) for name in failed)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
