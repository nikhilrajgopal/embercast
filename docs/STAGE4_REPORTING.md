# Following reporting changes (exploratory)

Plan and rule: `docs/PROTOCOL.md`, Stage 4. Raw output: `results/reporting.json`,
from `experiments/reporting.py`. **This scores 2026 a second time**, because the
problem was found there. 2026 is development data now; a clean test needs 2027.

Skill over climatology, all fires, 2026 being January-November. Intervals are for
the gain over the model the map first shipped with.

| | 2025 Brier skill | 2026 Brier skill | 2026 gain | Riverside 2026, actual / forecast |
|---|---|---|---|---|
| First shipped | +0.007 | -0.001 | | 0.36 |
| A. Level | +0.040 | +0.074 | +0.075 [0.063, 0.086] | 0.64 |
| B. Recent fires | +0.043 | +0.083 | +0.084 [0.072, 0.095] | 0.71 |
| A + B | +0.045 | +0.086 | +0.086 [0.074, 0.099] | 0.84 |

- Every fix passes the rule in both years. A + B has the best average log skill,
  so it is now live. B alone had better log skill in 2025.
- Level settings chosen on 2024 log loss: 60 days, k = 3.
- Statewide, 2026 fires were 0.93 times the A + B forecast, against 0.74 before.
- The climatology it is compared with cannot adapt, so part of this skill is
  following reporting, not predicting fire.
- Reports that arrive late are in the past data but not in live data, so live
  gains will be smaller. Every live forecast is saved for later scoring.
