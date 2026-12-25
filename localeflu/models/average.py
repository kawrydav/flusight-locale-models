"""The average of several models' forecasts, quantile by quantile. Different models' mistakes partly cancel out.
Optional weights (one per model, normalised to sum to 1); equal weights when left out."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Snapshot


@dataclass
class Average:
    models: list
    weights: list | None = None

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if self.weights is not None and len(self.weights) != len(self.models):
            raise ValueError("an average needs one weight per model")
        return np.average([m.forecast(snap, location, horizons) for m in self.models], axis=0, weights=self.weights)
