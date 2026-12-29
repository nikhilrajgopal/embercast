# Reliability by season, live method (exploratory)

Plan: `docs/PROTOCOL.md`. Raw output: `results/seasons.json`, from
`experiments/seasons.py`. Fire season is June-October; 2026 stops at November 30.
2025 and 2026 are development data, so this is not a clean test.

| | Reported / expected fires | Brier skill over climatology |
|---|---|---|
| 2025 fire season | 0.99 [0.90, 1.11] | +0.027 [0.019, 0.037] |
| 2025 rest of year | 0.99 [0.91, 1.05] | +0.075 [0.057, 0.098] |
| 2026 fire season | 0.92 [0.89, 0.96] | +0.097 [0.088, 0.108] |
| 2026 rest of year | 0.93 [0.86, 1.01] | +0.068 [0.047, 0.097] |

- **No steady seasonal bias.** Only the 2026 fire season is off, at about 8% too
  high. The rest of 2026 is about as high, so it looks like the year, not the season.
- The riskiest tenth is a little too high in both seasons and both years: in the
  2026 fire season, 21% forecast and 19% reported.
- Single months range from 0.80 to 1.17. They have no intervals here, so don't
  read much into any one month.
- No seasonal fix is justified, and nothing was changed.
- Live forecasts will probably do worse, because reports that arrived late are
  already in this data.
