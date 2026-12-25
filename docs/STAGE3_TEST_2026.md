# Stage 3 test on 2026, scored once

Run on 2026-12-24 after commit 0c40c14 froze the choices. Model fit on 2021-2024,
calibrator fit on 2025, scored on January-November 2026. 2026 records were still
being completed. Raw output: `results/calibration_test_2026.json`.

| Claim | Boosting (primary) | Logistic |
|---|---|---|
| 1. Fixes 10+ acre fires | Brier -0.0016 [-0.0026, -0.0007], log -0.011 [-0.021, -0.002]: **fails, calibration does harm** | Brier -0.0034 [-0.0056, -0.0012], log -0.013 [-0.025, -0.002]: **fails, does harm** |
| 2. No harm on all fires | Brier +0.032 [0.026, 0.037]: **holds** | Brier +0.031 [0.026, 0.036]: **holds** |
| 3. Slope within 0.8-1.25, large fires (exploratory) | b = 0.91: in range | b = 1.18: in range |

Large fires happened 1.00 times as often as boosting's raw forecast, and 0.68
times as often as its calibrated forecast. The 2025 calibrator raised forecasts
that were already right in total. For all fires, forecasts were too high both
before (0.72) and after (0.74): calibration improved the scores but did not
fix the total.

## Why (exploratory, from raw counts after seeing the result)

January-November of each year:

| Year | Cell-days with a fire | With 10+ acres | Reports with no size |
|---|---|---|---|
| 2021 | 8,128 | 157 | 86% |
| 2022 | 9,528 | 236 | 48% |
| 2023 | 8,645 | 235 | 44% |
| 2024 | 9,087 | 460 | 43% |
| 2025 | 8,739 | 471 | 36% |
| 2026 | 6,504 | 342 | 46% |

- 2026 has about a quarter fewer fire cell-days than 2025, for large fires and for
  all fires. A calibrator fitted on one year carries that year's level with it.
- A report with no size counts as "not large". Sizes were mostly missing in 2021,
  so the training labels probably undercount large fires. Some of the "miss" that
  calibration was meant to fix may be paperwork rather than fire.
- We can't tell yet how much of the 2026 drop is real and how much is late or
  missing reports.

## Consequence

The app should not show a percentage for large fires. Keeping the raw large-fire
forecast because it did well here would be a choice made on the test year.
