"""Decision trees (LightGBM) trained on all states together, then adjusted to each state.

Trees can learn combinations, such as fast growth meaning something different early in the season than near the peak.
Each state corrects them with its own past, and the range around its forecast comes from its own past misses. Those are
measured in seasons the trees did not learn from, because trees remember their own training weeks too well.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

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

    def train(self, snap: Snapshot, step: int):
        """Trees for `step` weeks ahead, and their predictions for each state's past weeks. Worked out once per deadline."""
        key = ("trees", tuple(self.clues), self.summer_weight, self.min_weeks, self.groups, step)
        if key not in snap.cache:
            past = {}
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                c, X, w = self.inputs(snap, location)
                rows = self.past_weeks(c, X, w, step)
                if len(rows[1]) < self.min_weeks:
                    continue
                known = np.isfinite(X[:-step]).all(axis=1) & np.isfinite(c.admissions[step:] - c.admissions[:-step])
                weeks = c.weeks[:-step][known]
                past[location] = (*rows, (weeks.year - (weeks.month < 8)).to_numpy())
            if not past:
                raise ValueError("no state has enough past weeks to train trees")
            X, y, w, season = (np.concatenate(p) for p in zip(*past.values()))
            fit = lambda use: lgb.train(SETTINGS, lgb.Dataset(X[use, 1:], y[use], weight=w[use]), ROUNDS)
            unseen, group = np.zeros(len(y)), season % self.groups
            for g in np.unique(group):
                others = group != g
                unseen[~others] = fit(others).predict(X[~others, 1:]) if others.sum() > 500 else np.average(y, weights=w)
            ends = np.cumsum([len(p[1]) for p in past.values()])[:-1]
            snap.cache[key] = fit(np.ones(len(y), bool)), dict(zip(past, np.split(unseen, ends)))
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if location == "US":
            raise ValueError("US: the trees are for states only")
        c, X, w = self.inputs(snap, location)
        if not np.isfinite(X[-1]).all():
            raise ValueError(f"{location}: missing data in the latest weeks")
        out = []
        for h in horizons:
            step = h + snap.weeks_to_reference
            trees, unseen = self.train(snap, step)
            if location not in unseen:
                raise ValueError(f"{location}: too few past weeks to learn from")
            Xt, yt, wt = self.past_weeks(c, X, w, step)
            miss = yt - unseen[location]
            own = ridge(Xt, miss, wt, self.pull)
            center = c.admissions[-1] + trees.predict(X[-1:, 1:])[0] + X[-1] @ own
            out.append(center + weighted_quantiles(miss - Xt @ own, wt, LEVELS))
        return np.maximum(np.expm1(np.array(out)), 0)
