# Flu forecasts from locale-specific models

Weekly forecasts of flu hospital admissions for the [CDC FluSight challenge](https://github.com/cdcepi/FluSight-forecast-hub).
Instead of one model for the whole country, each locale (a state, DC, Puerto Rico or the US) is mapped to its own model,
and the results are combined into a single submission.

**Status:** early. All locales use one default recipe except New York and the US total, and nothing has been submitted to the CDC.

## How it fits together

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
    python -m localeflu backtest     # score on past seasons
    pytest                           # run the tests

The CDC publishes new data on Wednesday, and forecasts are due that night (11 PM Eastern).

## Weekly forecasts

Every Wednesday from October to May, GitHub runs `python -m localeflu weekly` a few times (see `.github/workflows/weekly.yml`).
Once the CDC's new data is out, it saves a forecast to `forecasts/`, before the 11 PM Eastern deadline. The date of the
commit shows it was made before the results were known. Saved forecasts are never changed.

## Refining a state

Every state starts on the default recipe, `shared_start`. To improve one, for example Pennsylvania:

1. Compare recipes there: `python -m localeflu backtest --locales PA --recipes shared_start,admissions_er`
2. To try something new, add a recipe to `locales.toml`. If it needs a new input, add a clue in `clues.py`; if it needs a
   different method, add a model in `models/`.
3. When a recipe wins convincingly, add a line under `[locales]` in `locales.toml`: `PA = "my_new_recipe"`

Other locales are not affected. Differences of a few percent, or over a single season, are often just luck.

## The recipes

Both main recipes are ridge regressions. They predict how much admissions will grow, from recent growth in admissions and in the
share of ER visits that are for flu, how high each one is, national growth, and the time of year. They differ in who they learn from:

- **`shared_start` (default):** first learns one set of weights from all states together. Each state starts from those and moves away
  only as far as its own past supports; `pull` sets how hard that is. Its typical growth and forecast range still come from its own past.
- **`admissions_er` (used for New York and the US total, and the default until December 21, 2026):** learns only from the locale's own past.

Error (weighted interval score) relative to the official CDC baseline, where lower is better, for all locales except the US total:

| | 2023-24 | 2024-25 | 2025-26 | 2026-27 to Dec 12 | All |
|---|---|---|---|---|---|
| `shared_start`, log scale | 0.65 | 0.60 | 0.56 | 0.50 | 0.59 |
| `admissions_er`, log scale | 0.70 | 0.65 | 0.57 | 0.51 | 0.62 |
| `shared_start`, patient counts | 0.69 | 0.64 | 0.69 | 0.62 | 0.66 |
| `admissions_er`, patient counts | 0.68 | 0.69 | 0.66 | 0.59 | 0.67 |

The log scale treats small and large states about equally; counts are dominated by the largest. `shared_start` helps small states most.
It does worse than `admissions_er` in a few large ones, most clearly New York (0.58 against 0.51 on counts), which therefore keeps
`admissions_er`. The table shows each recipe used for every state.

The chosen recipes beat the baseline in all 53 locales over the four seasons combined.

These are backtests, so expect live results to be somewhat worse:

- The clues were developed on New York, and `pull` and the exceptions for New York and the US were chosen, after seeing results on these seasons.
- Admissions are as they were known at each deadline, but ER visits before December 2025 are later-corrected values.

## License

Copyright (C) 2026 kawrydav

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
It comes with no warranty. See [LICENSE](LICENSE) for the full terms.
