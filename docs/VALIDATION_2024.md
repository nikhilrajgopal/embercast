# Stage 2 validation notes (2024)

Fit on 2021-2023, scored on 2024. 2025 has not been touched. Numbers are gains
over climatology, with 95% intervals from resampling 7-day blocks. Raw output is
in `results/`, produced by `experiments/explore.py`.

## Claims from PROTOCOL.md, on validation only

| Claim | All fires | 10+ acre fires |
|---|---|---|
| 1. Weather helps (logistic, live lag) | Brier +0.007 [0.003, 0.011]; log +0.016 [0.010, 0.023]: **holds** | Brier +0.0014 [0.0004, 0.0023]; log +0.019 [0.005, 0.031]: **holds** |
| 1. Weather helps (boosting, live lag) | Brier +0.001 [-0.002, 0.006]: **fails**; log +0.011 [0.007, 0.018]: holds | Brier +0.0015 [-0.0001, 0.0033], log +0.008 [-0.009, 0.023]: **fails** |
| 2. Survives the delay (boosting) | Same day: Brier +0.006 [0.001, 0.012]. At 2 days the Brier gain is gone and the log gain halves | The same pattern, noisier |
| 3. Matters more for large fires | Logistic log gain is 0.016 for all fires and 0.019 for large fires, with overlapping intervals: **not shown** | |
| 4. Wrong-year weather erases it | Gain turns negative: **holds** | Log −0.040, clearly negative: **holds** |

The biggest finding: weather from the forecast day or the day before helps.
Weather two days old, which is what gridMET actually delivers, helps much less.
From day 3 onward the Brier gain is near zero. A live system needs forecast weather.

## Exploratory (thought of after seeing results)

- **Recent fires predict new ones.** `fires_here_30d` adds Brier +0.025, more
  than all the weather inputs together. Last year's count adds nothing, and news a
  month old or older hurts. So the signal is short-lived, not a permanent shift in
  a cell's base rate.
- **But it is concentrated.** 58% of that gain sits in the 20 cells whose 2024
  totals moved furthest from climatology, most of them in LA County. Dropping
  them from scoring shrinks the gain: 0.025 → 0.013 (drop 20) → 0.009 (drop 50) →
  0.003 [0.0003, 0.006] (drop 100). It never quite disappears. Two caveats: the
  cells were picked using 2024 outcomes, and dropping high-change cells also
  drops the busiest cells. A surge in reporting that began in 2024 would look the
  same as real clustering here, because last year's count can't see it.
- **Tuning doesn't matter.** Six boosting settings all score 0.049-0.050 Brier
  skill with every input. Keep the defaults.


## Model selection rule (written 2026-12-23, before the model comparison ran)

The candidates are climatology, logistic, random forest, boosting, a 5-seed
boosting average, and an average of logistic and boosting. All use live-lag
inputs. Each is run on two input sets: place + weather, and place + weather +
recent fires.

1. Rank by 2024 Brier skill on all fires.
2. Prefer a simpler model (order: logistic < forest < boosting < averages) unless
   the more complex one's paired gain interval over it excludes 0.
3. A model whose 10+ acre Brier skill is below zero is dropped.
4. The recent-fires question is left to the author; both input sets go forward.

PR-AUC, ROC-AUC and precision/recall at the top 10% are reported but do not
decide the choice.

## Decision (author, 2026-12-23, before the model comparison finished)

Logistic and boosting both go to the 2025 test, and both are reported in full.
Which one is primary is settled by rule 2 above on 2024: logistic, unless
boosting's paired Brier gain over logistic excludes 0. This is fixed before 2025
is scored, and the 2025 results cannot change it.

Recent fires (author, 2026-12-23): primary inputs are place + weather. Place +
weather + recent fires is reported as a secondary result, with the caveat that
reporting changes may explain part of its gain. Both are scored on 2025.

## Model comparison results (2024, `results/bakeoff*.json`)

Brier skill over climatology on all fires (base rate 3.8% of cell-days):

| Model | Place + weather | + recent fires | PR-AUC (weather) |
|---|---|---|---|
| Climatology | 0 | | 0.383 |
| Logistic | 0.009 | 0.047 | 0.389 |
| Forest | 0.022 | 0.048 | 0.401 |
| Boosting | 0.020 | 0.049 | 0.404 |
| Boosting, 5 seeds | 0.020 | 0.050 | 0.402 |
| Logistic + boosting | 0.019 | 0.050 | 0.400 |

**Rule applied:** on place + weather, boosting beats logistic by Brier +0.010
[0.005, 0.015]. The interval excludes 0, so **boosting is primary**. Its 10+ acre
Brier skill is +0.0025 > 0, so rule 3 keeps it.

Notes:
- Most of boosting's edge over logistic does not come from weather. Boosting
  with place and time alone already beats climatology (it uses weekday, holidays
  and a finer map of place). Its weather gain over that is small: Brier +0.001,
  log +0.011.
- On 10+ acre fires, logistic is as good as boosting on Brier and better on log
  loss (−0.012 for boosting [−0.024, −0.000]). The forest is clearly worse there.
- Averaging 5 seeds changes almost nothing.

`run_test.py` holds the frozen test. Its dry run on 2024 is `results/dry_run_2024.json`.

## Dry run of the frozen test (2024): where each claim stands

| Claim | Boosting (primary) | Logistic |
|---|---|---|
| 1/2. Weather gain, live lag, all fires | Brier +0.001 [−0.002, 0.006] **fails**; log +0.011 holds | Brier +0.007 [0.003, 0.011] holds |
| 2. Same-day weather (upper bound) | Brier +0.006 [0.001, 0.012] | Brier +0.010 |
| 3. Relative log gain, large vs all | 0.008 vs 0.012: **fails** | 0.021 vs 0.016: larger, intervals overlap |
| 4. Wrong-year weather | Negative: holds | Gain drops from 0.007 to 0.002 [−0.002, 0.006]: holds |

Takeaway before 2025: the best overall model (boosting) gets most of its skill
from a sharper model of place and season, and live weather adds little on top.
Weather helps the simpler logistic model clearly. Two-day-old weather is the
bottleneck in both.

## 2025 test, scored once (`results/test_2025.json`)

Fit on 2021-2024, after commit cbe6c4e froze every choice.

| Claim | Boosting (primary) | Logistic |
|---|---|---|
| 1. Weather helps, live lag, all fires | Brier −0.001 [−0.007, 0.005] **fails**; log +0.010 [0.004, 0.018] holds | Brier +0.010 [0.005, 0.016] holds |
| 2. Survives the delay | Same-day Brier +0.010 [0.002, 0.019] vs live −0.001: **fails** | Same-day +0.018 vs live +0.010: survives, smaller |
| 3. Larger relative gain for 10+ acre fires | 0.028 vs 0.010: **holds** | 0.026 vs 0.018: holds |
| 4. Wrong-year weather erases the gain | Brier −0.007: **holds** | Brier +0.005 [0.0005, 0.009]: **fails**, about half the gain remains |

What this means:
- With the primary model, live weather does not improve Brier. Same-day
  weather does, so the two-day delay is what removes the gain. This repeats 2024.
- Logistic's weather gain is partly not weather. Wrong-year weather from the same
  calendar day recovers about half of it, so those inputs are partly acting as a
  finer season and place signal. On 2025, logistic with place alone scores below
  climatology (−0.011).
- Weather matters more for large fires (Claim 3). The riskiest 10% of cell-days
  held 62% of 2025's 10+ acre fires with boosting, against 49% for climatology.
  For all fires the figures are 61% vs 59%.
- Without recent fires, neither model's total Brier skill over climatology is
  clearly above zero on 2025 (boosting +0.002 [−0.008, 0.012]). With recent
  fires, boosting scores +0.036 [0.026, 0.047], with the reporting caveat from 2024.
