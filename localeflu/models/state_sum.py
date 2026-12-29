"""The US total as the sum of the states' forecasts, quantile by quantile, scaled to the US total's newest number.

Adding the same quantile of every state assumes that the states miss in the same direction. That makes the range wide on its own; averaged with a
model of the US total, whose range is too narrow, it comes out about right.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Snapshot
from ..locales import CODES
from .network import Unavailable


class TooFewStates(Unavailable):
    part, note = "the sum of the states", "states warning"


@dataclass
class StateSum:
    states: object            # the model that forecasts each state
    min_states: int = 45

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if location != "US":
            raise ValueError(f"{location}: the sum of the states is for the US total only")
        newest, total, known, n = snap.admissions.iloc[-1], 0.0, 0.0, 0
        for name, code in CODES.items():
            if name == "US" or code not in newest or not np.isfinite(newest[code]):
                continue
            try:
                total = total + self.states.forecast(snap, code, horizons)
            except ValueError:   # no forecast for this state: the scaling makes up for it
                continue
            known, n = known + newest[code], n + 1
        if n < self.min_states or not known:
            raise TooFewStates(f"only {n} states could be forecast")
        return total * newest["US"] / known
