"""Score saved forecasts against the fires reported since.

    uv run python -m embercast.score_live

Counts the last forecast made before each day began, or on the day itself, and
waits WAIT days because some reports arrive late. The reference is the usual
chance for the place and month.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd

from embercast.config import DATA
from embercast.labels import assign_cells

WAIT = 14
FOLDER = DATA / "live" / "forecasts"


def choose(forecasts: list[dict], today: pd.Timestamp) -> list[dict]:
    """The latest forecast for each day that is old enough, ignoring any made after the day."""
    best = {}
    for f in sorted(forecasts, key=lambda f: datetime.fromisoformat(f["made_at"])):
        made, day = f["made_at"][:10], f["forecast_day"]
        if made <= day and pd.Timestamp(day) <= today - pd.Timedelta(days=WAIT):
            best[day] = f
    return [best[d] for d in sorted(best)]


def score(forecasts: list[dict], fires: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per day: squares expected and reported, and both Brier scores."""
    local = fires["discovered"].dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d")
    cell = assign_cells(fires, cells)
    number = {(round(a, 3), round(o, 3)): i for i, (a, o) in enumerate(zip(cells.lat, cells.lon))}
    rows = []
    for f in forecasts:
        here = [number[round(c["lat"], 3), round(c["lon"], 3)] for c in f["cells"]]
        burned = set(cell[(local == f["forecast_day"]).to_numpy()].dropna().astype(int))
        y = np.array([i in burned for i in here], dtype=float)
        p, usual = (np.array([c[k] for c in f["cells"]]) for k in ("p", "usual"))
        rows.append({
            "day": f["forecast_day"], "expected": p.sum(), "reported": y.sum(),
            "brier": ((p - y) ** 2).mean(), "usual_brier": ((usual - y) ** 2).mean(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    today = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize()
    forecasts = [json.loads(p.read_text()) for p in sorted(FOLDER.glob("*.json"))]
    ready = choose(forecasts, today)
    if not ready:
        print(f"{len(forecasts)} forecasts saved, none old enough to score yet (needs {WAIT} days)")
        return
    fires = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "live").glob("fires_*.parquet"))], ignore_index=True)
    result = score(ready, fires, pd.read_parquet(DATA / "cells.parquet"))
    result.to_csv(DATA / "live" / "scores.csv", index=False)
    print(f"{len(result)} days scored: skill {1 - result.brier.sum() / result.usual_brier.sum():+.3f}, "
          f"reported / expected {result.reported.sum() / result.expected.sum():.2f}")


if __name__ == "__main__":
    main()
