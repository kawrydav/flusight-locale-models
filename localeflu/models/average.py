"""The average of several models' forecasts, quantile by quantile. Different models' mistakes partly cancel out.
Optional weights (one per model, normalised to sum to 1); equal weights when left out."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Snapshot
from .network import Unavailable


@dataclass
class Average:
    models: list
    weights: list | None = None

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        if self.weights is not None and len(self.weights) != len(self.models):
            raise ValueError("an average needs one weight per model")
        parts, weights = [], []
        for m, w in zip(self.models, self.weights or [1.0] * len(self.models)):
            try:
                parts.append(m.forecast(snap, location, horizons))
                weights.append(w)
            except Unavailable as e:   # the others go on without it, at the same proportions
                if snap.cache.setdefault("network warning", e) is e:   # say it once
                    print(f"WARNING: the blend is made without the neural network: {e}")
        return np.average(parts, axis=0, weights=weights)
