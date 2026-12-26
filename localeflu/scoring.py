from statistics import NormalDist

import numpy as np
from scipy.interpolate import PchipInterpolator

LEVELS = np.round(np.r_[0.01, 0.025, np.arange(0.05, 0.951, 0.05), 0.975, 0.99], 3)
QUICK_LEVELS = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])   # the levels trained in quick mode (quantile_trees.py)


def fill_levels(q: np.ndarray) -> np.ndarray:
    """(..., 7 sorted QUICK_LEVELS) -> (..., 23 LEVELS): a smooth, never-decreasing curve through the 7, drawn against the normal distribution's quantiles."""
    z = lambda levels: np.array([NormalDist().inv_cdf(float(a)) for a in levels])
    return PchipInterpolator(z(QUICK_LEVELS), q, axis=-1)(z(LEVELS))


def wis(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weighted interval score, lower is better. q: (..., 23 quantiles), y: (...)."""
    d = np.asarray(y)[..., None] - q
    return 2 * np.mean(np.where(d >= 0, LEVELS * d, (LEVELS - 1) * d), axis=-1)
