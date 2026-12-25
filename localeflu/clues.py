"""Building blocks: each clue turns the data into one or more columns, with one row per week.

To add a clue, write a function taking a `Context` and returning a list of columns, and decorate it with @clue.
It can then be named in locales.toml. A clue for week t may only use values from week t or earlier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Snapshot, log_counts

CLUES = {}


def clue(f):
    CLUES[f.__name__] = f
    return f


def growth(x: np.ndarray, weeks: int = 1) -> np.ndarray:
    """Change over the given number of weeks. On log values this is a growth rate."""
    return np.r_[np.full(weeks, np.nan), x[weeks:] - x[:-weeks]]


def two_weeks(x: np.ndarray) -> list[np.ndarray]:
    """Growth in the latest week, and in the week before it."""
    return [growth(x), growth(x, 2) - growth(x)]


ER_OFFSET = 1e-4   # ER shares are kept as log(share + ER_OFFSET)


@dataclass
class Context:
    weeks: pd.DatetimeIndex
    admissions: np.ndarray   # log scale
    national: np.ndarray     # log scale
    er: np.ndarray           # log scale, NaN where missing

    @classmethod
    def build(cls, snap: Snapshot, location: str) -> "Context":
        a = snap.admissions
        er = snap.er[location].reindex(a.index) if location in snap.er else pd.Series(np.nan, a.index)
        return cls(a.index, log_counts(a[location].to_numpy()), log_counts(a["US"].to_numpy()), np.log(er.to_numpy() + ER_OFFSET))


@clue
def admissions_growth(c):
    return two_weeks(c.admissions)


@clue
def admissions_level(c):
    """High or low compared with this locale's average."""
    return [c.admissions - np.nanmean(c.admissions)]


@clue
def national_growth(c):
    return [growth(c.national)]


@clue
def season(c):
    """Time of year, as smooth yearly and half-yearly waves."""
    day = 2 * np.pi * c.weeks.strftime("%j").astype(int).to_numpy() / 365.25
    return [f(k * day) for k in (1, 2) for f in (np.sin, np.cos)]


# ER clues are 0 ("no information") for weeks without ER data.
@clue
def er_growth(c):
    return [np.nan_to_num(x) for x in two_weeks(c.er)]


@clue
def er_vs_admissions(c):
    """Are ER visits growing faster or slower than admissions?"""
    return [np.nan_to_num(e - a) for e, a in zip(two_weeks(c.er), two_weeks(c.admissions))]


@clue
def er_level(c):
    """Are ER visits high or low for the current level of admissions?"""
    gap = c.er - c.admissions
    return [np.nan_to_num(gap - np.nanmean(gap))] if np.isfinite(gap).any() else [np.zeros(len(gap))]


@clue
def er_burden(c):
    """How much flu the locale has had so far this season: running total since August of the weekly ER flu share (in %),
    as log(1 + total). Weeks without ER data count 0."""
    pct = np.nan_to_num((np.exp(c.er) - ER_OFFSET) * 100)
    season = c.weeks.year - (c.weeks.month < 8)
    return [np.log1p(pd.Series(pct).groupby(np.asarray(season)).cumsum().to_numpy())]
