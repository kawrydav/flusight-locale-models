"""The CDC's first number for a week's share of ER visits is usually raised later. This estimates the final number for the newest weeks.

The CDC does not publish how many emergency departments have reported, so the raise is learned from past releases: by how many percent
each location's numbers of the same age (weeks between the end of the week and the release) were raised within about a month. Comparing
with the numbers of a month later, not today's, matters: in early 2026 a year of California's COVID shares was rewritten 25% lower, which
says nothing about how late reports change a new number. Only releases known at the deadline are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETTLED, LATEST = 4, 9   # the settled number is the first one released this many weeks after the week ended
WEEKS = 52       # how many settled weeks to learn from
FLOOR = 5e-4     # smaller shares are left out: they are published rounded, so their percentage changes mean little
PULL = 5         # a location's own average is held to the all-location one as if by this many extra weeks
LARGEST = 0.5    # a single revision counts at most this much (log scale)
MIN_WEEKS, MIN_VALUES = 6, 50   # with fewer settled weeks, or values in all, there is no correction


def releases_by_age(releases: dict, age: int) -> dict:
    """{week: (release date, its row)} for the first release `age` weeks after the week ended."""
    out = {}
    for released in sorted(releases):
        t = releases[released]
        for week in t.index[-4:]:
            if (released - week).days // 7 == age:
                out.setdefault(week, (released, t.loc[week]))
    return out


def settled(releases: dict) -> dict:
    """{week: (release date, its row)} for the first release SETTLED to LATEST weeks after the week ended."""
    out = {}
    for released in sorted(releases):
        t = releases[released]
        for week in t.index[-LATEST - 2:]:
            if SETTLED <= (released - week).days // 7 <= LATEST:
                out.setdefault(week, (released, t.loc[week]))
    return out


def typical_raise(old: dict, final: dict, now: pd.DataFrame, deadline) -> pd.Series | None:
    """Average log(settled / as released) by location; the US from its own numbers. old: from releases_by_age, final: from settled."""
    since = now.index[-1] - pd.Timedelta(weeks=SETTLED + WEEKS)
    weeks = [w for w in old if w in final and since < w < now.index[-1] and final[w][0] <= deadline]
    if len(weeks) < MIN_WEEKS:
        return None
    first, last = (pd.DataFrame({w: x[w][1] for w in weeks}).T.reindex(columns=now.columns).astype(float) for x in (old, final))
    r = np.log(last.clip(lower=1e-5) / first.clip(lower=1e-5)).where(first >= FLOOR).clip(-LARGEST, LARGEST)
    states = r.columns.drop("US", errors="ignore")
    n = r.notna().sum()
    if n[states].sum() < MIN_VALUES:
        return None
    average = r[states].sum().sum() / n[states].sum()
    out = (r.sum() + PULL * average) / (n + PULL)
    if n.get("US", 0) >= MIN_WEEKS:
        out["US"] = r["US"].mean()
    return out


def corrected(releases: dict, released, deadline, weeks: int = 2, cache: dict | None = None) -> pd.DataFrame:
    """The table published on `released`, with its newest `weeks` weeks raised to their expected final values."""
    now, cache = releases[released], {} if cache is None else cache
    out = now.copy()
    if "settled" not in cache:
        cache["settled"] = settled(releases)
    for week in now.index[-weeks:]:
        age = (released - week).days // 7
        if age not in cache:
            cache[age] = releases_by_age(releases, age)
        up = typical_raise(cache[age], cache["settled"], now, deadline)
        if up is not None:
            out.loc[week] = np.minimum(now.loc[week] * np.exp(up.reindex(now.columns).fillna(0)), 1.0)
    return out
