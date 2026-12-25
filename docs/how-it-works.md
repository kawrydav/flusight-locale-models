# How the forecast works

A plain summary of the live model (`kawrydav-halfhalf`), as of December 2026. Code references are relative to the repo root.

## The task

Every week, forecast each state's (plus DC, Puerto Rico and the US total) flu hospital admissions for the reference week and
the 3 weeks after it (horizons 0-3), and the share of ER visits that are for flu over the same weeks. Each forecast is a range: 23 quantiles, from 1% to 99%. The CDC scores it with the
weighted interval score (WIS), in patient counts, so large states such as California and New York count most.

## Step by step, each Wednesday

1. **Get the data** (`localeflu/data.py`). The hub's file `target-data/time-series.parquet`, published Wednesday, holds every
   past release of two series:
   - weekly flu admissions (NHSN), with the newest week ending last Saturday;
   - the share of ER visits that are for flu (NSSP), for the same weeks.

   Also downloaded: daily temperature and humidity at each state's population center (NASA POWER), and Open-Meteo's humidity
   forecast for the rest of the reference week.
2. **Fix the newest week** (`localeflu/corrections.py`). The CDC's first number for a week is usually revised up later, as
   late hospitals report. The newest week is raised by the location's typical revision:
   - The revision is learned on older, settled weeks, at least 4 weeks old and up to 130 weeks back. June-August weeks count 0.3.
   - Each state uses the all-state revision, unless it has 20+ settled weeks and differs from it by 3+ standard errors.
3. **Build the clues** (`localeflu/clues.py`). Everything is on a log scale, so changes are growth rates.

   | Clue | Columns | What it is |
   |---|---|---|
   | `admissions_growth` | 2 | growth in the latest week, and in the week before |
   | `admissions_level` | 1 | admissions high or low compared with the state's own average |
   | `national_growth` | 1 | US total's growth in the latest week |
   | `season` | 4 | time of year as yearly and half-yearly sine/cosine waves |
   | `er_growth` | 2 | ER flu share growth, latest week and the week before |
   | `er_vs_admissions` | 2 | ER growing faster or slower than admissions |
   | `er_level` | 1 | ER share high or low for the current admissions level |
   | `er_burden` | 1 | flu so far this season: running total since August of the weekly ER flu %, log(1 + total) |

   These are the 14 columns (`er_burden` added December 25, 2026: a rough measure of how many people have already had flu
   this season; 2023-26 0.995 log / 0.975 counts vs without, 2026-27 held back to check 0.961 / 0.981, 43 of 52 states better). The trees also get weather: last week's temperature and humidity vs normal, the target week's
   normal humidity, and the reference week's humidity vs normal (`localeflu/weather.py`).
4. **Forecast growth with two models, then average them** (`half_and_half` in `locales.toml`). Both predict how much
   admissions will grow from the newest week to the target week, one model per horizon.
   - **Regression, `shared_start`** (`localeflu/models/shared_start.py`):
     - First learns one set of weights from all states together, comparing each state with itself.
     - Then fits each state's own ridge regression, held toward those shared weights (`pull = 300`), so a state moves away
       only as far as its own past supports.
     - The range comes from the state's own past misses.
     - Training weeks: September-May count 1, June-August 0.1.
   - **Trees, `trees`** (`localeflu/models/trees.py`):
     - LightGBM decision trees, trained on all states together (settings fixed, not tuned). They can learn combinations,
       such as fast growth meaning one thing early in the season and another near the peak.
     - Their misses are measured on seasons they did not train on: seasons are split into 3 groups, each predicted by trees
       trained on the other two.
     - Each state then corrects the trees with a small ridge regression on its own misses (`pull = 300`).
     - The range comes from those out-of-sample misses.
   - **Average:** the two forecasts are averaged quantile by quantile, and their mistakes partly cancel.
5. **Turn growth into counts.** Corrected newest week x predicted growth, for each quantile and horizon.
5b. **ER visits too** (`er_visits = true` under `[submission]`). The same models, recipes and inputs (including corrected
   admissions) are run a second time predicting growth of the ER flu share instead of admissions (each model's `target`
   setting, `localeflu/submission.py: for_target`). Written as the hub target `wk inc flu prop ed visits`, shares 0-1.
   Locations whose latest ER share is not reported (lately FL, SC; PR never) are left out of this part only.
   Backtest on 2026-27 (Oct 10 - Dec 19): 2nd of 24 models by relative WIS (log 0.396 vs NAU-ABERT 0.389, CDC ensemble 0.408).
6. **Submit** (`localeflu/weekly.py`, `localeflu/hub_pr.py`, `.github/workflows/weekly.yml`). A GitHub job runs on Wednesday,
   waits for the data, checks it, saves the CSV and opens a pull request to the CDC hub. Moved deadlines are listed under
   `[deadlines]` in `locales.toml`.

## Exceptions

- **New York** uses `half_and_half_own_past`: the regression half learns only from NY's own past, because shared weights did
  worse in all four seasons.
- **California** uses the same recipe as New York: never worse in 2023-24 to 2025-26 (patient counts), and 2.8% better on
  2026-27, which was held back to check (switched December 25, 2026).
- **US total** uses `admissions_er`: a regression on its own past only.

## Same or different per state?

The method and settings (clues, `pull`, tree settings, correction rule) are the same everywhere. What differs is learned from
data: each state's regression weights (pulled toward the shared ones), its tree correction, its range, and possibly its
own revision rate.

## How good it is

- Backtests with data as published at each deadline: WIS relative to the CDC baseline, about 0.58 (log) and 0.60 (counts),
  2023-24 to now (README table).
- This season against the leader NAU-ABERT: about 9% worse (counts 0.912 ratio in their favor). Six states make up about 72%
  of the gap: CA, NC, NY, OH, PA and KY, mostly in steep rising weeks.
- Roughly 10th of 71 models.

## How changes are tested

- Choose on 2023-24 to 2025-26, then check on this season (2026-27), which was not used for choosing.
- Scores are reported as ratios against the live model (below 1 = better), on log and count scale.
- The test harness and every idea tried are in the local research folder `flusight-data` (`IDEAS.md`, `scripts/`).

## Things that are deliberately NOT in it

Each of these was tested and did not help (details in `flusight-data/IDEAS.md`):
- lab positivity;
- ILI+ as extra training seasons;
- travel routes, neighbour and north/south growth;
- holidays, storms, crowding;
- Texas age groups;
- other newest-week correction rules.
