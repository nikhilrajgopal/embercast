# Embercast

Wildfire ignition risk for California. README.md has the roadmap and status.

## How to work here

- This is a learning and interview project. The user's unsolved functions are in
  `exercises/`. Don't fill them in unless asked, and don't point to the solved
  versions in `embercast/`; explain, hint and review instead.
- The user knows probability (Data 140), Data 100 and linear algebra, but hasn't
  taken an ML class. Build new ideas from those.
- Claude handles plumbing: downloads, tests, tooling and the web app.
- After each stage, ask interview-style questions about it.

## Rules for honest results

- Split by year, as set in `embercast/config.py`. Never split at random.
- Use the test year once, at the end of a stage. Tune on validation.
- Report skill against the climatology baseline, not accuracy.
- Features may use only what would be known when the forecast is made. gridMET is
  about two days late, so scores from observed weather overstate live skill.
- The app must link to official sources and never imply that a place is safe.

- `docs/PROTOCOL.md` fixes the claims and scoring. Label later ideas exploratory.
- A new test must be shown to fail on a planted bug before it counts.

## Commands

    uv run python -m embercast.download
    uv run pytest -x
    uv run python run_baseline.py
