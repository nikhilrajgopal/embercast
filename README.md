# Embercast

Daily wildfire ignition risk for California. Pick a place and see the chance of a
reported fire, why the model thinks so, and how reliable past forecasts have been.

![Map of California with a chance of fire for each square, and a panel explaining the Los Angeles forecast](docs/images/map.png)

> Embercast is a student project, not a safety tool. A low number does not mean a
> place is safe. For evacuation orders and warnings, follow local officials,
> [CAL FIRE](https://www.fire.ca.gov) and the
> [National Weather Service](https://www.weather.gov).

## What it predicts

The chance of at least one reported wildfire in each 0.25 degree square
(about 17 by 14 miles) on a given day. Most of these fires are small.

Every score is **skill over climatology**: how much smaller the squared error is
than when guessing the usual rate for that place and month. 0 means no better than
that guess. Accuracy would mislead, because about 96% of square-days have no fire.

## What I found

| Boosting on all fires, 2025 test | Brier skill over climatology |
|---|---|
| Place and date | +0.003 [-0.004, 0.011] |
| + weather from two days earlier | +0.002 [-0.008, 0.012] |
| + weather and recent fires | +0.036 [0.026, 0.047] |

- **Weather helps, but not when it is two days old.** Same-day weather adds 0.010
  to the Brier skill. The public weather data arrives two days late, and the gain is
  gone by then. Forecast weather is being saved each day to see if it closes the gap.
- **Recent fires help most**, but part of that may be changes in reporting.
- **Calibration failed its test for large fires.** It fixed 2025 and then made 2026
  worse, so the map shows no percentage for them.
- **Neural networks did not clearly beat boosting**, including a CNN that sees the
  surrounding squares.
- **Reporting changed around Riverside.** Reported fire days fell from 1,875 to 473
  between 2022 and 2026 (January-November). Letting each square follow its recent
  reports raised 2026 skill from about 0 to 0.086. That was tuned after seeing 2026,
  so it is not a clean test.

Details: [2024 and 2025](docs/VALIDATION_2024.md), [2026 test](docs/STAGE3_TEST_2026.md),
[reporting changes](docs/STAGE4_REPORTING.md), [seasons](docs/SEASONS.md).

## How the results are kept honest

- Years are split by time, never at random.
- Claims, and what would sink them, are written down [before scoring](docs/PROTOCOL.md).
  Later ideas are labelled exploratory.
- Inputs use only what would have been known when the forecast was made. Tests check
  this by corrupting the future.
- Every live forecast is saved, to be scored once late reports are in.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

    uv run python -m embercast.download     # get the data
    uv run pytest tests                     # check the code
    uv run python run_baseline.py           # the baseline
    uv run python -m embercast.daily        # update the map
    uv run python -m http.server 8000 --bind 127.0.0.1 --directory web

Then open http://localhost:8000.

| Folder | What is in it |
|---|---|
| `embercast/` | Data, inputs, models, scoring and the live forecast |
| `experiments/` | Comparisons behind the choices, saved in `results/` |
| `exercises/` | Core functions written as practice, with their own tests |
| `docs/` | The plan and the write-ups |
| `web/` | The map |

## Roadmap

- [x] 1. Data, labels and a climatology baseline
- [x] 2. Weather features, logistic regression, random forest, gradient boosting
- [x] 3. Calibration, reliability by season, explanations
- [ ] 4. Web map with a daily update (running) from forecast weather (being collected)
- [ ] 5. Next-day fire spread from satellite maps (U-Net and others)
- [ ] 6. Crew placement in a simulator: hand-written rules, then RL

## Data

| Source | Used for |
|---|---|
| WFIGS Incident Locations (National Interagency Fire Center) | Reported wildfires |
| gridMET (Climatology Lab) | Daily weather and fuel dryness |
| CFSv2 adjusted to gridMET (Climatology Lab) | Weather forecasts, saved for testing |
| US Census TIGERweb | State border |

Known problems:

- **Reporting changed.** California reports rose from about 2,100 in 2014 to
  14,000 in 2024, while fires of 100+ acres show no such trend. Training starts in 2021.
- **Fields are incomplete.** Some fires lack coordinates, and many lack a size.
- **No report is not proof of no fire.** The model predicts reports.
- **Squares are coarse.** Each uses the weather at one point.
