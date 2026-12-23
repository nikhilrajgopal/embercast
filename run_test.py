"""The frozen Stage 2 test, as fixed in docs/PROTOCOL.md and docs/VALIDATION_2024.md.

    uv run python run_test.py            # dry run: fit 2021-2023, score 2024
    uv run python run_test.py --final    # fit 2021-2024, score 2025. Once.

Primary: boosting on place + weather. Also reported in full: logistic, and both
models with recent fires added.
"""

import json
import sys
from pathlib import Path

from embercast import models
from embercast.evaluate import logloss, precision_recall_at, ranking, reliability, skill_interval
from embercast.features import ACTIVITY, PLACE_TIME, WEATHER_INPUTS
from experiments.explore import Bench, wrong_year

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = {"boosting": models.boosting, "logistic": models.logistic}  # first is primary
INPUTS = {"weather": PLACE_TIME + WEATHER_INPUTS, "weather+recent_fires": PLACE_TIME + WEATHER_INPUTS + ACTIVITY}


def relative_log_gain(y, new, old):
    """Share of the no-weather model's log-loss that weather removes, with an interval."""
    point = 1 - logloss(y, new).sum() / logloss(y, old).sum()
    return float(point), skill_interval(y, new, old, logloss)


def run(large, final):
    years = dict(last_year=2025, fit=(2021, 2022, 2023, 2024), check=(2025,)) if final else {}
    b = Bench(large, **years)
    x, fake = b.inputs(), b.inputs(weather=wrong_year(b.world))
    same_day = b.inputs(lag=0)
    out = {"climatology": b.score(b.reference) | ranking(b.y, b.reference)}
    for name, make in MODELS.items():
        place = b.predict(make(), x, PLACE_TIME)
        out[f"{name}/place"] = b.score(place) | ranking(b.y, place)
        for inputs, names in INPUTS.items():
            p = b.predict(make(), x, names)
            precision, recall = precision_recall_at(b.y, p)
            out[f"{name}/{inputs}"] = b.score(p) | ranking(b.y, p) | {
                "precision_top10": precision,
                "recall_top10": recall,
                "reliability": reliability(b.y, p),
            }
        weather = b.predict(make(), x, INPUTS["weather"])
        out[f"{name}/claims"] = {
            "1_and_2_weather_gain_live": b.gain(weather, place),
            "2_weather_gain_same_day_upper_bound": b.gain(b.predict(make(), same_day, INPUTS["weather"]), place),
            "3_relative_log_gain": relative_log_gain(b.y, weather, place),
            "4_wrong_year_gain": b.gain(b.predict(make(), fake, INPUTS["weather"]), place),
        }
    return out


if __name__ == "__main__":
    final = "--final" in sys.argv
    path = RESULTS / ("test_2025.json" if final else "dry_run_2024.json")
    if final and path.exists():
        sys.exit(f"{path} exists: 2025 has been scored. A second look must be justified in the write-up.")
    result = {"all_fires": run(False, final), "large_fires": run(True, final)}
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    for target, rows in result.items():
        print(f"== {target}")
        for key, row in rows.items():
            if "brier_skill" in row:
                print(f"{key:36s} Brier skill {row['brier_skill']:+.4f}  log skill {row['log_skill']:+.4f}  PR-AUC {row['pr_auc']:.4f} (base {row['base_rate']:.4f})")
