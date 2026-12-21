# Flu forecasts from locale-specific models

Weekly forecasts of flu hospital admissions for the [CDC FluSight challenge](https://github.com/cdcepi/FluSight-forecast-hub).
Instead of one model for the whole country, each locale (a state, DC, Puerto Rico or the US) is mapped to its own model,
and the results are combined into a single submission.

**Status:** early. Only New York is covered, and nothing has been submitted to the CDC.

## How it fits together

| File | What it does |
|---|---|
| `locales.toml` | Says which model forecasts which locale. **Edit this to add a state.** |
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

## Adding a state

1. See how the existing recipes do there: `python -m localeflu backtest --locales CA --recipe admissions_er`
2. Add a line under `[locales]` in `locales.toml`: `CA = "admissions_er"`

If a state needs something new, add a clue in `clues.py` or a model in `models/`, then a recipe that uses it.

The same `admissions_er` recipe, unchanged, beats the CDC baseline in backtests for all 53 locales (typical relative error 0.72),
so it is a reasonable starting point anywhere.

## The New York model

A ridge regression trained only on New York's past weeks. It predicts how much admissions will grow, from recent growth in
admissions and in the share of ER visits that are for flu, how high each one is, national growth, and the time of year.

Error (weighted interval score) relative to the official CDC baseline, where lower is better:

| 2023-24 | 2024-25 | 2025-26 | 2026-27 to Dec 12 | All |
|---|---|---|---|---|
| 0.67 | 0.58 | 0.42 | 0.52 | 0.51 |

These are backtests, so expect live results to be somewhat worse:

- The model was chosen after seeing its results on these seasons.
- Admissions are as they were known at each deadline, but ER visits before December 2025 are later-corrected values.
