import numpy as np

LEVELS = np.round(np.r_[0.01, 0.025, np.arange(0.05, 0.951, 0.05), 0.975, 0.99], 3)


def wis(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weighted interval score, lower is better. q: (..., 23 quantiles), y: (...)."""
    d = np.asarray(y)[..., None] - q
    return 2 * np.mean(np.where(d >= 0, LEVELS * d, (LEVELS - 1) * d), axis=-1)
