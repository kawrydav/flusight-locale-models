"""Flat line: the coming weeks equal the latest week. The range comes from how much admissions changed over the same number of
weeks in the past, pooled across all states (June-August weeks count less). A yardstick, and a small part of the blend."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..clues import Context
from ..data import Snapshot
from ..locales import CODES
from ..scoring import LEVELS
from .ridge_growth import weighted_quantiles


@dataclass
class Flat:
    summer_weight: float = 0.1
    target: str = "admissions"

    def changes(self, snap: Snapshot, step: int) -> np.ndarray:
        key = ("flat", self.summer_weight, step)
        if key not in snap.cache:
            y, w = [], []
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                c = Context.build(snap, location); a = c.admissions; month = c.weeks.month.to_numpy()
                d = a[step:] - a[:-step]; ok = np.isfinite(d)
                y.append(d[ok]); w.append(np.where((month >= 9) | (month <= 5), 1.0, self.summer_weight)[:-step][ok])
            snap.cache[key] = weighted_quantiles(np.concatenate(y), np.concatenate(w), LEVELS)
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if self.target != "admissions":
            raise ValueError("the flat line forecasts admissions only")
        last = Context.build(snap, location).admissions[-1]
        if not np.isfinite(last):
            raise ValueError(f"{location}: no admissions value for the latest week")
        return np.maximum(np.expm1(np.array([last + self.changes(snap, h + snap.weeks_to_reference) for h in horizons])), 0)
