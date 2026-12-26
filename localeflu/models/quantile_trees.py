"""Quantile trees: LightGBM trees that predict each of the 23 quantiles directly (objective 'quantile'), trained on all states
together with the same clues and weather as the trees model. Forecast = latest week + each level's prediction, sorted so levels never cross.
No per-state adjustment: the range comes straight from the trees, so it is usually narrower than one built from past misses.
Quick mode (quick = true) trains only 7 of the 23 levels and fills in the rest. For trying out ideas, not for submissions."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from ..data import Snapshot
from ..locales import CODES
from ..scoring import LEVELS, QUICK_LEVELS, fill_levels
from .trees import ROUNDS, SETTINGS, TreeGrowth


@dataclass
class QuantileTrees(TreeGrowth):
    quick: bool = False   # train 7 levels instead of 23, for tests

    def levels(self) -> np.ndarray:
        return QUICK_LEVELS if self.quick else LEVELS

    def growth(self, models, now: np.ndarray) -> np.ndarray:
        """All 23 quantiles of the growth, in order."""
        q = np.sort([m.predict(now)[0] for m in models])
        return fill_levels(q) if self.quick else q

    def train_quantiles(self, snap: Snapshot, step: int, use_weather: int):
        """One model per level for `step` weeks ahead, trained on every state's past weeks known at this deadline. Worked out once per deadline."""
        key = ("qtrees", self.target, tuple(self.clues), self.summer_weight, self.min_weeks, self.quick, step, use_weather)
        if key not in snap.cache:
            F, y, w = [], [], []
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                c, X, wt = self.inputs(snap, location)
                Xt, yt, ww = self.past_weeks(c, X, wt, step)
                if len(yt) < self.min_weeks:
                    continue
                s = self.series(c)
                known = np.isfinite(X[:-step]).all(axis=1) & np.isfinite(s[step:] - s[:-step])
                F.append(self.features(snap, location, c.weeks, X, step, use_weather)[:-step][known]); y.append(yt); w.append(ww)
            if not F:
                raise ValueError("no state has enough past weeks to train quantile trees")
            F, y, w = np.concatenate(F), np.concatenate(y), np.concatenate(w)
            snap.cache[key] = [lgb.train({**SETTINGS, "objective": "quantile", "alpha": float(a)}, lgb.Dataset(F, y, weight=w), ROUNDS)
                               for a in self.levels()]
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if location == "US":
            raise ValueError("US: the quantile trees are for states only")
        c, X, w = self.inputs(snap, location)
        if not np.isfinite(X[-1]).all():
            raise ValueError(f"{location}: missing data in the latest weeks")
        last, level = self.latest(c, location), self.weather_level(snap, location)
        out = []
        for h in horizons:
            step = h + snap.weeks_to_reference
            now = self.features(snap, location, c.weeks[-1:], X[-1:], step, level)
            out.append(last + self.growth(self.train_quantiles(snap, step, level), now))
        return self.to_values(np.array(out))
