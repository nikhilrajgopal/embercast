# Embercast

Daily wildfire ignition risk for California: enter a place, see today's risk,
why the model thinks so, and how reliable it has been in past seasons.

**Status:** Stage 4. The map runs locally and explains each forecast. Models are trained and scored on 2025 (`docs/VALIDATION_2024.md`).
Calibration helped for all fires but failed for 10+ acre fires in its 2026 test
(`docs/STAGE3_TEST_2026.md`). Forecasts show no steady bias by season (`docs/SEASONS.md`).

> Embercast is a student project, not a safety tool. For evacuation orders and
> warnings, follow local officials, [CAL FIRE](https://www.fire.ca.gov) and the
> [National Weather Service](https://www.weather.gov).

## Roadmap

- [x] 1. Data, labels and a climatology baseline
- [x] 2. Weather features, logistic regression, random forest, gradient boosting
- [x] 3. Calibration, reliability by season, explanations
- [ ] 4. Web map with a daily update from forecast weather (**first usable release**)
- [ ] 5. Next-day fire spread from satellite maps (U-Net and others)
- [ ] 6. Crew placement in a simulator: hand-written rules, then RL

## Run the map

    uv run python -m embercast.daily
    uv run python -m http.server 8000 --bind 127.0.0.1 --directory web

Then open http://localhost:8000. The forecast uses weather and fire reports from two
days earlier. `embercast.daily` updates the map, scores saved forecasts that are at
least 14 days old, and saves the day's weather forecast. The map won't use forecast
weather until there are enough saved days to test it.

## Stage 1

    uv run python -m embercast.download     # get the data
    uv run pytest -x                        # stops at your next task
    uv run python run_baseline.py           # your first result

You write four functions:

1. `assign_cells` in `embercast/labels.py`
2. `build_labels` in `embercast/labels.py`
3. `fit_climatology` in `embercast/baseline.py`
4. `brier_skill` in `embercast/baseline.py`

The question: **how well can you predict fires from only the place and the
month?** Every later model has to beat this. If weather can't, it isn't helping.

### Questions to answer in your own words

1. Why is accuracy a bad metric when most cell-days have no fire?
2. Why split by year instead of at random?
3. `strength` is 30. What does the estimate become as it goes to 0? To infinity?
4. The data holds *reported* fires. How could that mislead the model?

## Data

| Source | Used for |
|---|---|
| WFIGS Incident Locations (National Interagency Fire Center) | Reported wildfires |
| gridMET (Climatology Lab) | Daily weather and fuel dryness |
| US Census TIGERweb | State border |

Known problems:

- **Reporting changed.** California reports rose from about 2,100 in 2014 to
  14,000 in 2024, while fires of 100+ acres show no such trend. We start in 2021.
- **Fields are incomplete.** Some fires lack coordinates, and many lack a size.
- **Weather arrives about two days late.** Past weather is fine for training,
  but a live forecast needs forecast weather, which will be less accurate.
- **Cells are coarse.** Each is 0.25 degrees and uses the weather at one point.
