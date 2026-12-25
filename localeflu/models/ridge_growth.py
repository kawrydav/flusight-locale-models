"""Linear (ridge) regression that predicts how much admissions will grow from the last reported week.

One regression per week ahead, trained only on the locale's own past. The range around the forecast
comes from how far off the regression was on those past weeks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..clues import CLUES, ER_OFFSET, Context
from ..data import Snapshot
from ..scoring import LEVELS


def weighted_quantiles(x: np.ndarray, w: np.ndarray, levels: np.ndarray) -> np.ndarray:
    o = np.argsort(x)
    return np.interp(levels, (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum(), x[o])


def ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: float) -> np.ndarray:
    """w = (X'X + penalty)^-1 X'y with weighted rows. The first column (the fixed start) is almost unpenalized."""
    P = np.diag([1e-6] + [penalty] * (X.shape[1] - 1))
    return np.linalg.solve((X * w[:, None]).T @ X + P, (X * w[:, None]).T @ y)


@dataclass
class RidgeGrowth:
    clues: list[str]
    penalty: float = 1.0
    summer_weight: float = 0.1   # June-August weeks count this much in training
    min_weeks: int = 40
    target: str = "admissions"   # what is forecast: "admissions" (counts) or "er" (share of ER visits for flu); same clues either way

    def __post_init__(self):
        unknown = set(self.clues) - set(CLUES)
        if unknown:
            raise ValueError(f"Unknown clues: {sorted(unknown)}. Available: {sorted(CLUES)}")
        if self.target not in ("admissions", "er"):
            raise ValueError(f"Unknown target {self.target!r}: use 'admissions' or 'er'")

    def series(self, c: Context) -> np.ndarray:
        """The forecast series, on the log scale the clues use."""
        return c.er if self.target == "er" else c.admissions

    def to_values(self, out: np.ndarray) -> np.ndarray:
        """From the log scale back to admissions, or to ER shares between 0 and 1."""
        if self.target == "er":
            return np.clip(np.exp(out) - ER_OFFSET, 0, 1)
        return np.maximum(np.expm1(out), 0)

    def latest(self, c: Context, location: str) -> float:
        last = self.series(c)[-1]
        if not np.isfinite(last):
            raise ValueError(f"{location}: no {self.target} value for the latest week")
        return last

    def inputs(self, snap: Snapshot, location: str) -> tuple[Context, np.ndarray, np.ndarray]:
        """The locale's data, the clues (one row per week, first column all ones), and how much each week counts."""
        c = Context.build(snap, location)
        X = np.stack([np.ones(len(c.weeks))] + [col for name in self.clues for col in CLUES[name](c)], axis=1)
        month = c.weeks.month.to_numpy()
        return c, X, np.where((month >= 9) | (month <= 5), 1.0, self.summer_weight)

    def past_weeks(self, c: Context, X: np.ndarray, w: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Weeks to learn from: the clues, the growth over the following `step` weeks, and how much each week counts."""
        s = self.series(c)
        y = s[step:] - s[:-step]
        ok = np.isfinite(X[:-step]).all(axis=1) & np.isfinite(y)
        return X[:-step][ok], y[ok], w[:-step][ok]

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, snap: Snapshot, step: int) -> np.ndarray:
        """One weight per column. Other models can override this."""
        return ridge(X, y, w, self.penalty)

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        c, X, w = self.inputs(snap, location)
        if not np.isfinite(X[-1]).all():
            raise ValueError(f"{location}: missing data in the latest weeks")
        last, out = self.latest(c, location), []
        for h in horizons:
            step = h + snap.weeks_to_reference
            Xt, yt, wt = self.past_weeks(c, X, w, step)
            if len(yt) < self.min_weeks:
                raise ValueError(f"{location}: only {len(yt)} past weeks to learn from")
            b = self.fit(Xt, yt, wt, snap, step)
            out.append(last + X[-1] @ b + weighted_quantiles(yt - Xt @ b, wt, LEVELS))
        return self.to_values(np.array(out))
