"""Decision trees (LightGBM) trained on all states together, then adjusted to each state.

Trees can learn combinations, such as fast growth meaning something different early in the season than near the peak.
Each state corrects them with its own past, and the range around its forecast comes from its own past misses. Those are
measured in seasons the trees did not learn from, because trees remember their own training weeks too well.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from .. import weather
from ..data import Snapshot
from ..locales import CODES
from ..scoring import LEVELS
from .ridge_growth import RidgeGrowth, ridge, weighted_quantiles

SETTINGS = dict(objective="regression", learning_rate=0.06, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.7,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True,
                num_threads=1, verbose=-1)
ROUNDS = 120


@dataclass
class TreeGrowth(RidgeGrowth):
    pull: float = 300.0   # how strongly a state is held to the trees' answer
    groups: int = 3       # past seasons are split into this many groups; each is predicted by trees trained on the others
    weather: bool = False   # also give the trees weather clues (weather.py)
    humidity_ahead: bool = False   # and the coming week's humidity, partly forecast (needs weather)

    def features(self, snap: Snapshot, location: str, weeks, X: np.ndarray, step: int, use_weather: int) -> np.ndarray:
        """What the trees see: the clues, without the column of ones, and maybe the weather (2: with the coming week's)."""
        if not use_weather:
            return X[:, 1:]
        return np.c_[X[:, 1:], weather.clues(snap.weather, location, weeks, step, ahead=use_weather == 2)]

    def weather_level(self, snap: Snapshot, location: str) -> int:
        """0: no weather for the latest week; 1: the latest week's; 2: also the coming week's humidity."""
        if not self.weather or snap.weather is None:
            return 0
        last = snap.admissions.index[-1:]
        row = weather.clues(snap.weather, location, last, 1, ahead=True)[0]
        if not np.isfinite(row[:3]).all():
            return 0
        return 2 if self.humidity_ahead and np.isfinite(row[4]) else 1

    def weather_ready(self, snap: Snapshot, location: str) -> bool:
        return self.weather_level(snap, location) > 0

    def train(self, snap: Snapshot, step: int, use_weather: int = 0):
        """Trees for `step` weeks ahead, and their predictions for each state's past weeks. Worked out once per deadline."""
        key = ("trees", self.target, tuple(self.clues), self.summer_weight, self.min_weeks, self.groups, step, use_weather)
        if key not in snap.cache:
            past = {}
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                c, X, w = self.inputs(snap, location)
                rows = self.past_weeks(c, X, w, step)
                if len(rows[1]) < self.min_weeks:
                    continue
                s = self.series(c)
                known = np.isfinite(X[:-step]).all(axis=1) & np.isfinite(s[step:] - s[:-step])
                weeks = c.weeks[:-step][known]
                F = self.features(snap, location, c.weeks, X, step, use_weather)[:-step][known]
                past[location] = (*rows, (weeks.year - (weeks.month < 8)).to_numpy(), F)
            if not past:
                raise ValueError("no state has enough past weeks to train trees")
            X, y, w, season, F = (np.concatenate(p) for p in zip(*past.values()))
            fit = lambda use: lgb.train(SETTINGS, lgb.Dataset(F[use], y[use], weight=w[use]), ROUNDS)
            unseen, group = np.zeros(len(y)), season % self.groups
            for g in np.unique(group):
                others = group != g
                unseen[~others] = fit(others).predict(F[~others]) if others.sum() > 500 else np.average(y, weights=w)
            ends = np.cumsum([len(p[1]) for p in past.values()])[:-1]
            snap.cache[key] = fit(np.ones(len(y), bool)), dict(zip(past, np.split(unseen, ends)))
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if location == "US":
            raise ValueError("US: the trees are for states only")
        c, X, w = self.inputs(snap, location)
        if not np.isfinite(X[-1]).all():
            raise ValueError(f"{location}: missing data in the latest weeks")
        last = self.latest(c, location)
        out, use_weather = [], self.weather_level(snap, location)   # trees trained with the same weather as this week has
        for h in horizons:
            step = h + snap.weeks_to_reference
            trees, unseen = self.train(snap, step, use_weather)
            if location not in unseen:
                raise ValueError(f"{location}: too few past weeks to learn from")
            Xt, yt, wt = self.past_weeks(c, X, w, step)
            miss = yt - unseen[location]
            own = ridge(Xt, miss, wt, self.pull)
            now = self.features(snap, location, c.weeks[-1:], X[-1:], step, use_weather)
            center = last + trees.predict(now)[0] + X[-1] @ own
            out.append(center + weighted_quantiles(miss - Xt @ own, wt, LEVELS))
        return self.to_values(np.array(out))
