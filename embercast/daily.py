"""Everything to run once a day.

    uv run python -m embercast.daily

The steps are independent: if one source is down, the others still run.
"""

import sys
import traceback

from embercast import live, score_live, weather_forecast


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
    failed = run([("map", live.main), ("weather forecast", weather_forecast.main), ("scores", score_live.main)])
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
