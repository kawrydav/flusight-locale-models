"""The CDC's first number for a week is often revised later, usually upward. This estimates the final number for the newest week.

Each state's typical revision is learned from older weeks, comparing the first published number with the number
as it stands at the deadline. A state uses its own typical revision only when it has been clearly and consistently
different from the all-state one; otherwise it uses the all-state one.

Where the CDC's counts of the hospitals reporting and their beds are known (see hospitals.py), they are used instead: if the hospitals
that have reported have half of the usual beds, the number is doubled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(weeks=1)


@dataclass
class NewestWeek:
    settle: int = 4             # a week counts as settled this many weeks after the newest one
    weeks: int = 130            # how many settled weeks to learn from
    min_weeks: int = 20         # a state needs at least this many to use its own revision
    cutoff: float = 2.0         # ... and its average must differ from the all-state one by this many standard errors
    summer_weight: float = 0.3  # June-August weeks count this much
    second_week: bool = False   # the same for the week before the newest (needs by_hospitals)
    by_hospitals: bool = False  # use the hospitals reporting and their beds, where known
    er_visits: bool = False     # also raise the newest ER visit shares, by their typical revision (er_revisions.py)
    bad_below: float = 0.0      # a newest week below this share of the expected number (see failures) is a reporting failure (0: never)
    er_above: float = 0.7       # ... unless the ER share itself fell below this share of the week before
    min_expected: float = 20.0  # ... and only where at least this many admissions were expected
    bad_missing: float = 2.0    # ... and the state's usual beds (or hospitals) are at least this many times those reporting: 2 = half are missing

    def table(self, first: pd.DataFrame, released: pd.DataFrame, now: pd.DataFrame, deadline) -> pd.DataFrame:
        """first: first published value of each week (rows) and location (columns); released: when it was published;
        now: the numbers as known at the deadline. Returns each location's revision in log(x + 1) and where it came from."""
        newest = now.index[-1]
        old = now.index[(now.index <= newest - self.settle * WEEK) & now.index.isin(first.index)][-self.weeks:]
        f, n = first.reindex(index=old, columns=now.columns), now.loc[old]
        ok = f.notna() & n.notna() & (n >= 1) & (released.reindex(index=old, columns=now.columns) <= deadline)
        y = (np.log1p(n.clip(lower=0)) - np.log1p(f.clip(lower=0))).where(ok)
        each = np.where(old.month.isin([6, 7, 8]), self.summer_weight, 1.0)
        w = pd.DataFrame(np.repeat(each[:, None], len(now.columns), axis=1), index=old, columns=now.columns).where(ok)
        states = [c for c in now.columns if c != "US"]
        overall = (y[states] * w[states]).sum().sum() / w[states].sum().sum() if w[states].sum().sum() > 0 else 0.0
        mean = (y * w).sum() / w.sum()
        spread = np.sqrt((w * (y - mean) ** 2).sum() / w.sum())
        se = spread / np.sqrt(w.sum())
        own = (w.sum() >= self.min_weeks) & ((mean - overall).abs() >= self.cutoff * se)
        return pd.DataFrame({"revision": np.where(own, mean, overall), "source": np.where(own, "own", "all states"),
                             "own_average": mean, "weeks": w.sum()}).fillna({"revision": overall})

    def failures(self, now: pd.DataFrame, er: pd.DataFrame, factor: pd.Series) -> pd.Series:
        """States whose newest number is implausibly low, such as 1 after 126, with a stand-in for it: the lower of last week's number
        and the median of the four weeks before the newest, moved by the median state's growth this week. A drop that most states
        share is therefore not a failure. Nor is one where most hospitals have reported, or where that is not known (`factor`, from hospitals.py)."""
        states = [c for c in now.columns if c != "US"]
        x = now[states]
        if self.bad_below <= 0 or len(x) < 5:
            return pd.Series(dtype=float)
        last, before = x.iloc[-1], x.iloc[-2]
        expected = np.minimum(before, x.iloc[-5:-1].median())
        growth = np.nanmedian((np.log1p(last) - np.log1p(before))[before >= self.min_expected]) if (before >= self.min_expected).any() else 0.0
        share = er.reindex(index=x.index[-2:], columns=states)
        steady = ~(share.iloc[-1] / share.iloc[-2] <= self.er_above)   # no ER data: judged on admissions alone
        bad = (expected >= self.min_expected) & ((last + 1) / (expected + 1) < self.bad_below * np.exp(min(growth, 0))) & steady
        bad &= factor.reindex(states) >= self.bad_missing
        return np.expm1(np.log1p(expected[bad]) + growth)

    def use_hospitals(self, now: pd.DataFrame, table: pd.DataFrame, factor: pd.Series, skip=()) -> pd.DataFrame:
        """The same table with revisions from the hospitals reporting (`factor`, by location) where known. The US number is raised by
        as much as all the states' numbers together. skip: states whose newest number is a stand-in already."""
        if not self.by_hospitals:
            return table
        last, out = now.iloc[-1].clip(lower=0), table.copy()
        states = [c for c in now.columns if c != "US" and np.isfinite(last[c])]
        known = [c for c in states if c in factor.index and c not in skip]
        if not known:
            return out
        for c in known:
            out.loc[c, "revision"], out.loc[c, "source"] = np.log1p(last[c] * factor[c]) - np.log1p(last[c]), "hospitals"
        if "US" in out.index and len(known) >= 0.8 * len(states) and last[states].sum() > 0:
            up = np.expm1(np.log1p(last[states]) + out.loc[states, "revision"]).sum() / last[states].sum()
            out.loc["US", "revision"], out.loc["US", "source"] = np.log1p(last["US"] * up) - np.log1p(last["US"]), "hospitals"
        return out

    def raise_second_week(self, now: pd.DataFrame, factor: pd.Series) -> pd.DataFrame:
        """The week before the newest, raised for the hospitals still missing. Without counts it stays as published."""
        if not (self.by_hospitals and self.second_week) or len(now) < 2:
            return now
        out, week, x = now.copy(), now.index[-2], now.iloc[-2]
        states = [c for c in now.columns if c != "US" and np.isfinite(x[c])]
        known = [c for c in states if c in factor.index]
        out.loc[week, known] = x[known] * factor[known]
        if "US" in out and known and len(known) >= 0.8 * len(states) and x[states].sum() > 0:
            out.loc[week, "US"] = x["US"] * out.loc[week, states].sum() / x[states].sum()
        return out

    def apply(self, now: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
        out = now.copy()
        last = out.index[-1]
        out.loc[last] = np.expm1(np.log1p(out.loc[last].clip(lower=0)) + table["revision"].reindex(out.columns).fillna(0))
        return out
