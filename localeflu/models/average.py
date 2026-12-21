"""The average of several models' forecasts, quantile by quantile. Different models' mistakes partly cancel out."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Snapshot


@dataclass
class Average:
    models: list

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        return np.mean([m.forecast(snap, location, horizons) for m in self.models], axis=0)
