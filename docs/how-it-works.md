# How the forecast works

A plain summary of the live model (`kawrydav-halfhalf`), as of December 29, 2026: a weighted blend of five models (since December 28;
before: half regression, half trees, still sent as `kawrydav-hh_orig`) and a neural network. Code references are relative to the repo root.

## The task

Every week, forecast each state's (plus DC, Puerto Rico and the US total) flu hospital admissions for the reference week and
the 3 weeks after it (horizons 0-3), and the share of ER visits that are for flu over the same weeks. Each forecast is a range: 23 quantiles, from 1% to 99%. The CDC scores it with the
weighted interval score (WIS), in patient counts, so large states such as California and New York count most.

## Step by step, each Wednesday

1. **Get the data** (`localeflu/data.py`). The hub's file `target-data/time-series.parquet`, published Wednesday, holds every
   past release of two series:
   - weekly flu admissions (NHSN), with the newest week ending last Saturday;
   - the share of ER visits that are for flu (NSSP), for the same weeks.

   Also downloaded: COVID-19 and RSV admissions and ER shares (from the CDC's other forecast hubs), daily temperature and humidity at each state's population center (NASA POWER), and Open-Meteo's humidity
   forecast for the rest of the reference week.
2. **Fix the newest week** (`localeflu/corrections.py`). The CDC's first number for a week is usually revised up later, as
   late hospitals report. The CDC also publishes how many beds the hospitals that have reported have (`localeflu/hospitals.py`), so each
   state's number is multiplied by usual beds / beds reporting: doubled if half of the usual beds are missing. It is never lowered. "Usual"
   is the median of the weeks 2 to 5 before. Where beds are not known, the number of hospitals is used the same way.
   A nearly empty first report is too little to scale up: if a state's number is below a quarter of what the weeks before suggest and more
   than half of its usual beds are missing, it is replaced by the expected number (`failures`, since December 30, 2026).
   The week before the newest is raised the same way, for the few hospitals still missing. The US number is raised by as much as all the states' numbers together.
   Where the counts are missing or belong to another release, the location's typical revision is used instead:
   - The revision is learned on older, settled weeks, at least 4 weeks old and up to 130 weeks back. June-August weeks count 0.3.
   - Each state uses the all-state revision, unless it has 20+ settled weeks and differs from it by 3+ standard errors.
   The newest ER visit shares are first published too low as well (by about 5% on average). The CDC does not publish how many emergency
   departments have reported, so they are raised by their typical revision (`localeflu/er_revisions.py`, since December 28, 2026):
   the average percentage by which each location's shares of the same age were raised within about a month, over up to 52 weeks, held to the
   all-state average as if by 5 extra weeks. The week before the newest is raised the same way.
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
4. **Forecast growth with six models, then blend them** (`blend` in `locales.toml`). Each predicts how much
   admissions will grow from the newest week to the target week, one model per horizon.
   - **Regression on the state's own past, `admissions_er`** (`localeflu/models/ridge_growth.py`): the same clues, the state's
     own weeks only; range from its own past misses.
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
   - **Quantile trees, `qtrees`** (`localeflu/models/quantile_trees.py`): LightGBM trees with the same inputs as `trees`, but one
     model per quantile level that predicts that level directly (all states together, no per-state step). Narrower ranges.
     For trying out ideas there is a quick mode (`quick = true`): 7 levels are trained and the other 16 filled in. Backtest vs all 23:
     quantile trees 1.004 (log) in 2023-26 and 1.001 in 2026-27, the blend 1.001 and 0.999. Submissions always train all 23.
   - **Flat line, `flat`** (`localeflu/models/flat.py`): the newest week carried forward, with a range from how much admissions
     changed over the same number of weeks in the past, pooled across states. Admissions only, no clues.
   - **Neural network, `network`** (`localeflu/models/network.py`, since December 29, 2026): sees what the trees see plus the last seven
     weeks of admissions, ER share and US total. It first learns from flu, COVID-19 and RSV admissions and the flu seasons since 2010
     together (`localeflu/lessons.py`), then from today's flu alone; the average of 8 networks with different random starts. States only.
     If PyTorch or the other epidemics' data is missing, the blend is made without it, and the weekly job reports it.
   - **Blend:** a weighted average, quantile by quantile: the network 0.35, and the other five share 0.65 in these proportions:
     own-past regression 0.12, shared regression 0.23, trees 0.10, quantile trees 0.46, flat line 0.09. The network's share was set by hand:
     20%, 35% and 50% all lowered the error in all four seasons, while weights fitted freely (0.61) did worse from August 2026.
     Backtest vs the blend without it (log): 2023-24 0.970, 2024-25 0.959, 2025-26 0.979, 2026-27 to December 19 0.979; past year
     0.978 (log) / 0.936 (counts). COVID-19, RSV and old flu are used as known today, not as first published. The five's weights were fitted on the 2023-24 to 2025-26 backtests (log WIS) and then frozen.
     Backtest vs the old half-and-half: 2023-26 0.952 (log) / 0.962 (counts); 2026-27, held back to check, 0.975 / 0.957, 35 of 52
     states better. Different models' mistakes partly cancel; quantile trees carry the most weight.
5. **Turn growth into counts.** Corrected newest week x predicted growth, for each quantile and horizon.
5b. **ER visits too** (`er_visits = true` under `[submission]`). Half of the ER share comes from the old half-and-half models (`[er]` in
   `locales.toml`; New York and California with their own-past regression), because the flat line forecasts admissions only. Those
   models and inputs (including corrected admissions) are run a second time predicting growth of the ER flu share instead of admissions (each model's `target`
   setting, `localeflu/submission.py: for_target`). Written as the hub target `wk inc flu prop ed visits`, shares 0-1.
   Locations whose latest ER share is not reported (lately FL, SC; PR never) are left out of this part only.
   The other half comes from a neural network of its own (`localeflu/models/er_network.py`, since December 29, 2026), for all locations and the US.
   It is built like the admissions network, but learns from flu, COVID-19 and RSV ER shares and the flu seasons since 2010.
   Backtest vs without it (80 rounds, October to May, log): states 2024-25 0.854, fall 2025 0.839, past year 0.914; US 0.667, 0.583, 0.808.
   Before December 2025 there are no dated copies of the ER shares, so those rounds used later-corrected values.
   Backtest without the network on 2026-27 (Oct 10 - Dec 19): 2nd of 24 models by relative WIS (log 0.396 vs NAU-ABERT 0.389, CDC ensemble 0.408).
6. **Submit** (`localeflu/weekly.py`, `localeflu/hub_pr.py`, `.github/workflows/weekly.yml`). A GitHub job runs on Wednesday,
   waits for the data, checks it, saves one CSV per hub model (and how it was made, in `forecasts/records/`) and opens one pull request each to the CDC hub (see below). Moved deadlines are listed under
   `[deadlines]` in `locales.toml`.

## Exceptions

- **US total** (since December 29, 2026): half `admissions_er`, a regression on its own past only, and half the sum of the states' blend forecasts
  (`localeflu/models/state_sum.py`): the same quantile of every state added up, then scaled so that it starts from the US total's newest number.
  If fewer than 45 states can be forecast, the regression is used alone and the weekly job reports it.
  Backtest vs the regression alone (99 rounds, October to May, log / counts): 0.885 / 0.837; 2023-24 0.889, 2024-25 0.874, 2025-26 0.865 (log), but 2026-27 to
  December 19 1.075; past year 0.927, better in 17 of 35 rounds. The regression's 80% range held the final number in 64% of cases, the mix's in 83%.
  The CDC's season rankings have left the US total out. The other two hub models still use the regression alone.
- **New York and California** use the blend like every state. Their own-past regression (`half_and_half_own_past`) is kept for
  their ER-share forecasts and in `kawrydav-hh_orig` / `kawrydav-qhalf`.

## The three models sent to the hub

From the 2026-12-26 round (deadline Monday December 28), the job sends three models, each with its own metadata in `hub/`:

| Hub model | What | Ensemble |
|---|---|---|
| `kawrydav-halfhalf` | the blend above (version 3.2, with the neural network), plus ER-share forecasts with their own network | designated |
| `kawrydav-qhalf` | half regression (`shared_start`; own past for NY, CA), half quantile trees; admissions only | not designated |
| `kawrydav-hh_orig` | the previous live model, half regression, half trees; admissions only | not designated |

They are listed under `[variants]` in `locales.toml` (`localeflu/submission.py: hub_models`).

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

## Rate change (since the round of January 9, 2027)

The main model's chances of a large decrease, decrease, stable, increase or large increase per 100,000 people, for the four weeks (`rates.py`). They are read off the
admissions quantiles, against the corrected newest week, which is taken as certain.

## Sample paths (built December 31, 2026; paused, not sent)

The main model also sends 100 possible futures per place and target (`paths.py`). Each week's 100 values are read off that week's quantiles, so the
forecast is the same; six correlations each for the states and the US say how a miss in one week goes with a miss in another. They are added when the
forecast is sent, not saved. `python -m localeflu score` compares them with other teams' paths (whole path, total, highest week, links).

## Things that are deliberately NOT in it

Each of these was tested and did not help (details in `flusight-data/IDEAS.md`):
- lab positivity;
- ILI+ as extra training seasons;
- travel routes, neighbour and north/south growth;
- holidays, storms, crowding;
- Texas age groups;
- other newest-week correction rules.
