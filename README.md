# Flu forecasts from locale-specific models

Weekly forecasts of flu hospital admissions, and of the share of ER visits that are for flu, for the [CDC FluSight challenge](https://github.com/cdcepi/FluSight-forecast-hub).
Instead of one model for the whole country, each locale (a state, DC, Puerto Rico or the US) is mapped to its own model,
and the results are combined into a single submission.

**Status:** early. All states use the same default recipe, an average of a regression and decision trees; New York, California and the US total differ slightly. Submitted to the CDC hub as `kawrydav-halfhalf` from 2026-12-26.

## How it fits together

A step-by-step summary of the algorithm is in [docs/how-it-works.md](docs/how-it-works.md).

| File | What it does |
|---|---|
| `locales.toml` | Says which model forecasts which locale. **Edit this to refine a state.** |
| `localeflu/clues.py` | Building blocks: the inputs a model can use, such as last week's growth in ER visits |
| `localeflu/models/` | The models |
| `localeflu/data.py` | Downloads the hub's data, and works out what was known at each past deadline |
| `localeflu/submission.py` | Runs every locale's model and combines the results |
| `localeflu/backtest.py` | Scores the models on past seasons |

## Setup

Needs Python 3.11 or newer.

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -e ".[dev]"

## Use

    python -m localeflu update       # download the latest data
    python -m localeflu forecast     # write this week's file to forecasts/
    python -m localeflu score        # provisional score of the newest round against all other teams (or: score 2026-12-26)
    python -m localeflu backtest     # score on past seasons
    python -m localeflu plot         # pictures of this season, admissions with our forecasts, saved in plots/
    pytest                           # run the tests

`plot` needs `pip install -e ".[plot]"`. Options: `--season 2025`, `--locales NY,US`, `--latest` to show only the newest forecast
(in `plots/<season>/latest/`), `--steps` for one wide picture per locale with each week's forecast side by side
(needs `--locales`; in `plots/<season>/steps/`), `--seasons` for every season's real curve on one chart (needs `--locales`; in
`plots/seasons/`), and `--replay` to show today's model re-run on each past week (with only the data known then)
instead of the forecasts the weekly job saved. The pictures stay
on your computer: `plots/` is not part of the repo.

The CDC publishes new data on Wednesday, and forecasts are due that night (11 PM Eastern).

## Weekly forecasts

Every Wednesday from October to May, GitHub runs `python -m localeflu weekly` a few times (see `.github/workflows/weekly.yml`).
Once the CDC's new data is out, it saves a forecast to `forecasts/`, before the 11 PM Eastern deadline. When the CDC moves
a deadline (around holidays), list it under `[deadlines]` in `locales.toml` and add runs on that day to the workflow. The date of the
commit shows it was made before the results were known. Saved forecasts are never changed.

The same run then sends the forecast to the [CDC hub](https://github.com/cdcepi/FluSight-forecast-hub) as a pull request
from the fork named in `locales.toml` (`python -m localeflu submit`, see `localeflu/hub_pr.py`). It needs a GitHub token
with `public_repo` access, saved as the repository secret `FLUSIGHT_PR_TOKEN`. Later runs change nothing, and nothing is sent
after the deadline. The model's hub metadata is `hub/kawrydav-halfhalf.yml`; changing it opens a pull request for it.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`localeflu/record.py`, since December 29, 2026): the version of the code,
all settings, the software versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed, such as whether
the neural network was used. The inputs themselves are not copied there.

## Refining a state

Every state starts on the default recipe, `half_and_half`. To improve one, for example Pennsylvania:

1. Compare recipes there: `python -m localeflu backtest --locales PA --recipes half_and_half,shared_start`
2. To try something new, add a recipe to `locales.toml`. If it needs a new input, add a clue in `clues.py`; if it needs a
   different method, add a model in `models/`.
3. When a recipe wins convincingly, add a line under `[locales]` in `locales.toml`: `PA = "my_new_recipe"`

Other locales are not affected. Differences of a few percent, or over a single season, are often just luck.

## The recipes

All of them predict how much admissions will grow, from recent growth in admissions and in the share of ER visits that are
for flu, how high each one is, national growth, the time of year, and how much flu the state has had so far this season
(`er_burden`, from ER visits; added December 25, 2026).

- **`half_and_half` (default):** the average of `shared_start` and `trees`. Their mistakes partly cancel out.
- **`shared_start`:** a ridge regression. It first learns one set of weights from all states together; each state starts from
  those and moves away only as far as its own past supports (`pull`).
- **`trees`:** decision trees (LightGBM) trained on all states together, then corrected with each state's own past. The range
  around a forecast comes from the trees' misses on seasons they did not learn from. The trees also see the weather
  (`localeflu/weather.py`): how warm and humid the past week was at the state's center of population compared with normal,
  and how humid the target week normally is, from NASA POWER. A state whose latest week of weather is missing gets the
  trees without weather. Adding weather lowered error by 0.5% (log) and 0.7% (counts) on 2023-26, where it was chosen,
  and by 1.2% and 2.6% on this season to December 19, which was held back to check it. Holidays and regional growth were
  tried the same way and did not help.
  The trees also see how humid the week ending on the reference date will be compared with normal (`humidity_ahead`). At the
  deadline its last days are still ahead, so they come from Open-Meteo's forecast; if that download fails, the trees leave it out.
  Backtests use the actual weather in its place: on 2024-26, real archived Open-Meteo forecasts scored the same. It lowered
  error by 1.3% (log) and 1.8% (counts) on 2024-26, where it was chosen (2023-24 alone: 0.2% and 0.6% worse), and by 0.5%
  and 2.1% on this season to December 19, which was held back to check it. The gain is in weeks 2-4 ahead; the first week
  got slightly worse.
- **`admissions_er`:** a ridge regression that learns only from the locale's own past. Half of the US total (the other half is the states' forecasts added up, `us_blend`), and used as the
  regression half for New York (`half_and_half_own_past`), which did worse with shared weights in all four seasons.

Error (weighted interval score) relative to the official CDC baseline, where lower is better, for all locales except the US total:

| | 2023-24 | 2024-25 | 2025-26 | 2026-27 to Dec 12 | All |
|---|---|---|---|---|---|
| Current setup, log scale | 0.69 | 0.57 | 0.52 | 0.48 | 0.58 |
| Previous setup (Dec 21, regression only), log scale | 0.65 | 0.60 | 0.56 | 0.49 | 0.59 |
| Current setup, patient counts | 0.72 | 0.56 | 0.58 | 0.59 | 0.60 |
| Previous setup, patient counts | 0.69 | 0.64 | 0.68 | 0.62 | 0.66 |

The log scale treats small and large states about equally; counts are dominated by the largest. The trees did poorly in the
first season, when they had only about a year and a half of data to learn from. The current setup beats the baseline in all 53 locales.

These are backtests, so expect live results to be somewhat worse:

- The clues were developed on New York, and the recipes, `pull` and the exceptions for New York and the US were chosen, after
  seeing results on these seasons. The trees' settings were fixed before testing and not tuned.
- Admissions are as they were known at each deadline, but ER visits before December 2025 are later-corrected values.

A backtest of every locale takes a few minutes, mostly for the trees.

## Rate change

The main model also gives the chances of a large decrease, decrease, stable, increase or large increase from the newest published week (`rates.py`), read off the
admissions forecast and our estimate of that week's final value. Average error (ranked probability score) in the states over 11 rounds of fall 2026: 9% below the hub ensemble's
(ours is a backtest).

## Sample paths

**Paused** since December 31, 2026, while we check them against the hub's guidance for samples; none are sent.

Along with the ranges, the main model sends the hub 100 possible futures for each place and target (`paths.py`, settings under `[paths]`). Each week's 100 values are read off that week's
range, so they hold the same forecast. How the weeks go together was learned from where the real numbers fell in our past forecasts' ranges: six
correlations each for the states and the US (a Gaussian copula). The paths are added when the forecast is sent and not saved here; the same
forecast always gives the same paths. `python -m localeflu score` also compares them with other teams' paths: the whole path (energy score), the
total, the highest week, and the differences between weeks (variogram score).

## No ready-made forecasting models

We decided on December 29, 2026 not to use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they
are. These forecasts are meant to come from our own choice and combination of data, clues, corrections and models, all trained here on data about
respiratory viruses. Standard building blocks such as regression, LightGBM and PyTorch are used, but nothing that arrives already trained. In a test
in December 2026, mixing Chronos-2 into the flu admissions forecast also made it worse.

## The newest week

The CDC's first number for a week is often revised later, usually upward (since fall 2024 by a median of about 7%, mostly
within one or two weeks). Before forecasting, the newest week is raised to an estimate of its final value
(`localeflu/corrections.py`, settings under `[correction]` in `locales.toml`).

**By beds reporting** (`by_hospitals`, since December 27, 2026). The CDC publishes how many hospitals have reported so far and how many beds
they have. Each state's number is multiplied by usual beds / beds reporting, and the US number is raised by as much as all the states'
together (`localeflu/hospitals.py`). The week before the newest is raised the same way (`second_week`). Where beds are not known, as in the backtests of past weeks, hospitals are counted instead. Judged only
against the final numbers (102 weeks, December 2024 - November 2026, CDC's first published numbers), the typical miss on the log scale was
0.094 as reported, 0.078 counting hospitals and 0.065 counting beds in the states, and 0.078, 0.036 and 0.022 for the US.

**By typical revision**, where those counts are missing:

- Each week, every location's typical revision is measured on older, settled weeks, using only releases published by the deadline.
- A location uses its own typical revision if it has at least 20 settled weeks and differs from the all-state revision by at
  least 3 standard errors (`cutoff`); otherwise it uses the all-state revision. This is rechecked every week.

**ER visits:** the newest shares are also published too low at first. The CDC gives no counts of the emergency departments reporting, so they are
raised by the typical percentage of past revisions (`localeflu/er_revisions.py`, added December 28, 2026). Typical miss of the newest share: 5.6% before,
3.7% after in the states; 3.9% and 1.3% for the US.

In backtests, the typical revision lowered error by about 2% on the log scale and 0.6% on patient counts (4% one week ahead), and helped in 51 of
53 locales. The cutoff was picked after comparing a few on these same weeks; 2 and 3 scored almost the same.

## Data sources and credit

- **Flu admissions and ER visits:** the CDC FluSight hub's target data (CDC's NHSN and NSSP), downloaded each week and not stored here. US federal data, in the public domain.
- **Hospitals reporting:** CDC's NHSN data ([mpgq-jmmr](https://data.cdc.gov/d/mpgq-jmmr)), in the public domain. Past releases
  (`hospitals-reporting.csv`) come from the copies kept by Carnegie Mellon's Delphi group, also public domain.
- **Weather:** The data was obtained from the National Aeronautics and Space Administration (NASA) Langley Research Center's
  Prediction Of Worldwide Energy Resources (POWER) project, funded through the NASA Earth Science Division. The data was obtained from the POWER
  Project's Daily API (version v2.10.6), downloaded at each run. `weather-normals.csv` (2005-2019 averages) was computed from it in December 2026.
  NASA asks users to [cite POWER](https://power.larc.nasa.gov/docs/referencing/) this way.
- **Humidity forecast:** [Weather data by Open-Meteo.com](https://open-meteo.com/), under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), downloaded at each run from its free non-commercial API. The
  forecast is not saved in this repo.
- **Forecasts** in `forecasts/` and those sent to the CDC hub are released under CC-BY-4.0.

## License

Copyright (C) 2026 kawrydav

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
It comes with no warranty. See [LICENSE](LICENSE) for the full terms.
