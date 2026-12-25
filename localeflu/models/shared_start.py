"""Like RidgeGrowth, but a state starts from weights learned on all states together.

It moves away from those shared weights only as far as its own past supports. Its typical growth and the range around its
forecast still come from its own past alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Snapshot
from ..locales import CODES
from .ridge_growth import RidgeGrowth, ridge


@dataclass
class SharedStart(RidgeGrowth):
    pull: float = 300.0   # penalty for moving away from the shared weights (`penalty` applies to the shared weights themselves)

    def shared_weights(self, snap: Snapshot, step: int) -> np.ndarray:
        """One weight per clue, learned from every state's past known at this deadline. Worked out once per deadline."""
        key = ("shared_start", self.target, tuple(self.clues), self.penalty, self.summer_weight, self.min_weeks, step)
        if key not in snap.cache:
            XX, Xy = 0.0, 0.0
            for name, location in CODES.items():
                if name == "US" or location not in snap.admissions:
                    continue
                X, y, w = self.past_weeks(*self.inputs(snap, location), step)
                if len(y) < self.min_weeks:
                    continue
                X, y = X[:, 1:] - np.average(X[:, 1:], axis=0, weights=w), y - np.average(y, weights=w)   # compare each state with itself
                XX, Xy = XX + (X * w[:, None]).T @ X, Xy + (X * w[:, None]).T @ y
            if np.isscalar(XX):
                raise ValueError("no state has enough past weeks to learn shared weights from")
            snap.cache[key] = np.linalg.solve(XX + self.penalty * np.eye(len(Xy)), Xy)
        return snap.cache[key]

    def fit(self, X, y, w, snap, step):
        shared = np.r_[0.0, self.shared_weights(snap, step)]
        return shared + ridge(X, y - X @ shared, w, self.pull)
