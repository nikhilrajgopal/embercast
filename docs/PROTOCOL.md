# Test plan

Written on 2026-12-23, after seeing one result (climatology scores 0.209 over a
constant on 2024) and before fitting any model that uses weather.

## Question

How much does weather improve fire forecasts beyond knowing the place and the
time of year, and does the gain survive using only weather that would have
arrived by the morning of the forecast?

## Setup

- One row is one 0.25 degree California cell on one Pacific calendar day.
- Main target: at least one reported wildfire. Second target: at least one
  reported fire of 10+ acres.
- Fit on 2021-2023. Make every choice on 2024. Then freeze the choices, refit on
  2021-2024 and score 2025 **once**. 2026 is a second untouched check, reported
  separately because its records are still being completed.
- "Live" means weather up to two days before the forecast day, which is what
  gridMET's delay allows. "Same day" is an unreachable upper bound.

## Scores

- Main: Brier skill against climatology (cell x month).
- Also: log-loss skill, calibration, and the share of fires caught in the
  riskiest 10% of cell-days.
- Uncertainty: 95% intervals from resampling whole 7-day blocks. Cells on the
  same day are correlated, so resampling rows would give false confidence.

## Claims and what would sink them

1. **Weather helps.** Compared with the *same* model minus weather, not just with
   climatology. Fails if the interval for the difference includes 0.
2. **It survives the delay.** The same comparison using live weather.
3. **Weather matters more for large fires.** Fails if the relative log-loss gain
   on 10+ acre fires is not larger than on all fires.
4. **It isn't an artefact.** Giving the model weather from the wrong year (same
   place and calendar day) must erase the gain.

## Rules

- A result that fails is reported as failed.
- Anything thought of after seeing results is labelled exploratory.
- If 2025 is ever scored a second time, the write-up says so and why.

# Stage 3: calibration

Written on 2026-12-23, after seeing the 2024 reliability tables from the
Stage 2 dry run (all fires were close to calibrated, and 10+ acre fires were
under-predicted by about 2.3 times) and before fitting any calibrator.

## Setup

- Method: Platt scaling. Fit P(fire) = sigmoid(a + b * logit(p)) on a year the
  model was not trained on. It preserves the ranking, so it changes Brier and
  log loss but not PR-AUC, ROC-AUC or capture.
- Models: boosting and logistic on place + weather, as frozen in Stage 2.
- Development: model fit 2021-2023, calibrator fit 2024, scored on 2025. 2025
  was scored once in Stage 2, so it is now openly development data.
- Test: model fit 2021-2024, calibrator fit 2025, scored on 2026 **once**.
  Only Jan 1 to Nov 30 2026 is scored, so that late reports can arrive. The
  write-up must say 2026 records were still being completed.

## Claims and what would sink them

1. **Calibration fixes large fires.** On 10+ acre fires, calibrated beats
   uncalibrated on Brier and log loss. Fails if either paired interval includes 0.
2. **It does no harm on all fires.** Fails if calibrated is worse with an interval
   that excludes 0.
3. **The miss is a base-rate shift, not a shape problem.** The fitted slope b is
   within 0.8-1.25 for large fires, so the fix is mostly the intercept a.
   Exploratory: it describes the fix rather than testing a prediction.

Reliability is reported by season: fire season (Jun-Oct) and the rest.
Isotonic calibration and per-season calibrators are exploratory.

## Exploratory: neural networks

Added on 2026-12-24, after Stage 2 and before training any network. These were
not in the Stage 2 comparison, so nothing here changes which model is primary.

- Two networks with the same code, inputs (place + weather, live lag) and
  training. `net_cell` uses 1x1 filters and sees one cell at a time. `net_map`
  uses 3x3 filters (a CNN) and also sees the cells around it. The difference
  between them measures what the map pattern adds.
- The number of epochs is chosen by fitting 2021-2022 and checking 2023. The
  network is then refitted on 2021-2023 for that many epochs. Three seeds are
  averaged. No other setting is tuned.
- Scored on 2024 and 2025, both development years by now. Compared with boosting
  and with each other by paired Brier and log-loss gains.

# Stage 4: following reporting changes (exploratory)

Written on 2026-12-24, after seeing that fire days around Riverside fell from
1,875 (January-November 2022) to 473 (2026), and before running any fix.

- **2026 is scored a second time here**, because the problem was found in 2026.
  It is development data from now on. A clean test needs 2027.
- Fix A, "level": multiply each cell's odds by
  (fires reported + k) / (fires expected + k) over the last N days, using only
  days up to the forecast day minus the live lag. N (60, 120, 365) and k (1, 3, 10)
  are chosen by 2024 log loss and then fixed.
- Fix B, "recent fires": the boosting model with the ACTIVITY inputs, already the
  secondary model in Stage 2. Fix A+B applies both.
- All are compared with the shipped model (calibrated boosting) on 2025 and on
  January-November 2026, for all fires.
- Rule: a fix must beat the shipped model on Brier and log loss, with intervals
  above 0, in both years. If several do, take the best average log skill.
- Old records are more complete than live ones: a fire can be reported late. So
  these gains are an upper bound on what a live system would get.

## Reliability by season for the live method (exploratory)

Written on 2026-12-28, before computing it. Stage 3 asked for reliability by
season; this does it for the forecast the map now uses (recent fires + level).

- Same setup as `experiments/reporting.py`: 2025, and January-November 2026.
  Fire season is June-October. Months are shown too.
- Reported: reported fires / expected fires with a 7-day-block interval, a
  ten-bin reliability table, and Brier skill over climatology.
- A season is "off" in a year if its interval excludes 1. A steady seasonal bias
  needs the same direction in both years. Only that would justify a seasonal fix,
  and any fix would need new data to test.
- No setting changes because of this. 2025 and 2026 are both development data.
