"""The CDC's first number for a week is often revised later, usually upward. This estimates the final number for the newest week.

Each state's typical revision is learned from older weeks, comparing the first published number with the number
as it stands at the deadline. A state uses its own typical revision only when it has been clearly and consistently
different from the all-state one; otherwise it uses the all-state one.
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

    def apply(self, now: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
        out = now.copy()
        last = out.index[-1]
        out.loc[last] = np.expm1(np.log1p(out.loc[last].clip(lower=0)) + table["revision"].reindex(out.columns).fillna(0))
        return out
