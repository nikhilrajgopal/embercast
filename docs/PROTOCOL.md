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
