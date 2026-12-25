# Stage 3 development notes (2025)

Model fit on 2021-2023, calibrator fit on 2024, scored on 2025, which is
development data here. 2026 has not been scored. Gains are in skill units with
95% intervals from resampling 7-day blocks. Raw output:
`results/calibration_dev_2025.json`, from `run_calibration.py`.

## Claims from PROTOCOL.md, on development data only

| Claim | Boosting (primary) | Logistic |
|---|---|---|
| 1. Fixes 10+ acre fires | Brier +0.0020 [0.0003, 0.0034], log +0.035 [0.020, 0.046]: **holds** | Log +0.032 [0.014, 0.044], but Brier +0.0014 [-0.0022, 0.0042]: **fails** |
| 2. No harm on all fires | Brier +0.0057 [0.0044, 0.0073]: **holds**, it helps | Brier -0.0001 [-0.0018, 0.0013]: **holds**, no clear change |
| 3. Slope within 0.8-1.25, large fires | b = 0.85, a = -0.09: in range | b = 1.15, a = +1.74: in range |

- Large fires happened 2.27 times as often as boosting forecast before
  calibration, and 1.01 times after. In the riskiest 10% of cell-days the
  forecast rose from 0.49% to 0.94%, against 1.05% observed.
- **Claim 3's reading is wrong for boosting.** The slope is in range, but the
  intercept is near 0, so the slope does the work: for rare events, a slope below
  1 raises every small probability. The range did not test what we meant it to.
- By season, large fires: the ratio after calibration is 1.03 in fire season and
  0.96 in the rest of the year. The Brier interval for fire season alone includes 0.
- For all fires, the total was already right (0.98) and is slightly worse after
  (0.96), although the scores improve.

## Neural networks (exploratory, `results/networks*.json`)

Brier gain over boosting, before calibration:

| | All fires 2024 | All fires 2025 | 10+ acres 2025 |
|---|---|---|---|
| One cell at a time | -0.002 [-0.004, 0.002] | -0.001 [-0.005, 0.004] | -0.0006 [-0.0020, 0.0008] |
| CNN | +0.003 [-0.002, 0.009] | +0.004 [-0.001, 0.011] | -0.0009 [-0.0023, 0.0004] |
| Boosting + CNN average | +0.005 [0.002, 0.008] | +0.006 [0.003, 0.009] | -0.0001 [-0.0008, 0.0006] |

- Neither network alone clearly beats boosting.
- Seeing neighbours improves Brier for all fires (+0.005 [0.003, 0.008] on 2025)
  but makes log loss worse (-0.004 [-0.007, -0.001]).
- Averaging boosting with the CNN gives a small gain in both years for all fires.
  On 10+ acre fires it improves log loss, not Brier.
- The average was compared with *uncalibrated* boosting. Calibration alone gains
  about as much, so part of this may be the same fix twice. Not tested yet.
