"""Exploratory: do small neural networks beat boosting? Plan in docs/PROTOCOL.md.

    uv run python -m experiments.networks [large]
"""

import json
import sys
import time

import numpy as np

from embercast import models
from embercast.evaluate import ranking
from embercast.features import LIVE_LAG, PLACE_TIME, WEATHER_INPUTS, build_inputs
from embercast.nets import Scaler, predict, stack, train
from experiments.explore import RESULTS, Bench

NAMES = PLACE_TIME + WEATHER_INPUTS
KERNELS = {"net_cell": 1, "net_map": 3}
MAX_EPOCHS, SEEDS = 40, 3


def maps(b, inputs, fit, other):
    usable = b.world.usable
    x = stack(b.world, inputs, NAMES, fit)
    scale = Scaler().fit(x, usable)
    label = lambda years: b.cube[np.isin(b.world.days.year, years)]
    return scale(x, usable), label(fit), scale(stack(b.world, inputs, NAMES, other), usable), label(other)


def run(large):
    benches = {y: Bench(large, last_year=2025, check=(y,)) for y in (2024, 2025)}
    b = Bench(large, last_year=2025, check=(2024, 2025))
    usable, x = b.world.usable, b.inputs()
    p, notes = {}, {}
    for name, make in (("logistic", models.logistic), ("boosting", models.boosting)):
        p[name] = b.predict(make(), x, NAMES)
    # cell_rate is built from fire labels, so the epoch search needs inputs made without 2023.
    inner = maps(b, build_inputs(b.world, b.cube, LIVE_LAG, (2021, 2022)), (2021, 2022), (2023,))
    outer = maps(b, x, b.fit_years, b.check_years)
    for name, kernel in KERNELS.items():
        start = time.time()
        curves = [train(*inner[:2], usable, kernel, MAX_EPOCHS, s, watch=inner[2:])[1] for s in range(SEEDS)]
        curve = np.mean(curves, axis=0)
        epochs = int(curve.argmin()) + 1
        p[name] = np.mean([predict(train(*outer[:2], usable, kernel, epochs, s)[0], outer[2], usable) for s in range(SEEDS)], axis=0)
        notes[name] = {"epochs": epochs, "loss_2023_by_epoch": curve.tolist(), "seconds": round(time.time() - start)}
    p["boosting+net_map"] = (p["boosting"] + p["net_map"]) / 2
    days = b.world.days[np.isin(b.world.days.year, b.check_years)]
    out = {"training": notes}
    for year, one in benches.items():
        q = {k: v[days.year == year] for k, v in p.items()}
        out[str(year)] = {k: one.score(v) | ranking(one.y, v) for k, v in q.items()} | {
            "gains": {f"{new} over {old}": one.gain(q[new], q[old]) for new, old in
                      [("net_cell", "boosting"), ("net_map", "boosting"), ("net_map", "net_cell"), ("boosting+net_map", "boosting")]}
        }
    return out


if __name__ == "__main__":
    large = "large" in sys.argv[1:]
    result = run(large)
    (RESULTS / f"networks{'_large' if large else ''}.json").write_text(json.dumps(result, indent=1))
    print({k: (v["epochs"], v["seconds"]) for k, v in result["training"].items()})
    for year in ("2024", "2025"):
        for k, r in result[year].items():
            if k == "gains":
                for g, v in r.items():
                    print(year, f"{g:32s} Brier {v['brier'][0]:+.4f} [{v['brier'][1][0]:+.4f}, {v['brier'][1][1]:+.4f}]  log {v['log'][0]:+.4f} [{v['log'][1][0]:+.4f}, {v['log'][1][1]:+.4f}]")
            else:
                print(year, f"{k:18s} Brier skill {r['brier_skill']:+.4f}  log {r['log_skill']:+.4f}  capture {r['capture']:.3f}  PR-AUC {r['pr_auc']:.4f}")
