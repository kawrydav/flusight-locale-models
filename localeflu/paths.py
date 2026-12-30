"""100 possible futures (sample trajectories) for each place, made from the forecast's quantiles, and scores for such paths.

Each week's 100 values are equally likely values read off that week's quantiles, so the paths hold the same forecast. What is added is how the
weeks go together: if a number comes in above the middle of our range one week, it often does the next week too. How often was learned from
past forecasts: where the real number fell in our range, on the scale of the normal distribution, and how that place correlates between weeks
(a Gaussian copula). Those correlations are under [paths] in the settings: six numbers, for weeks 1-2, 1-3, 1-4, 2-3, 2-4 and 3-4.
Places are drawn independently of each other. The draw depends only on the date, place and target, so it can be repeated exactly.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import ADMISSIONS, ER
from .scoring import LEVELS

COUNT = 100   # the number of paths the hub asks for
MAX_ER = 0.25   # the hub rejects a whole file if any ER visit share is higher
TINY = 1e-4   # added to ER shares before taking logs, as in the models
HORIZONS = (0, 1, 2, 3)
KINDS = {ADMISSIONS: ("adm", "hosp", 0), ER: ("er", "ed", 5)}   # target: name in the settings, in the path's label, decimals
normal = np.vectorize(NormalDist().inv_cdf)
Z = normal(LEVELS)


def log(x, target: str):
    return np.log1p(x) if target == ADMISSIONS else np.log(np.asarray(x, dtype=float) + TINY)


def unlog(x, target: str):
    return np.expm1(x) if target == ADMISSIONS else np.exp(x) - TINY


def table(six) -> np.ndarray:
    """The six correlations as a 4 x 4 matrix."""
    m = np.eye(4)
    m[np.triu_indices(4, 1)] = six
    return m + np.triu(m, 1).T


def values(q: np.ndarray, target: str, count: int = COUNT) -> np.ndarray:
    """(..., 23 quantiles) -> (..., count) equally likely values: between the quantiles, and beyond the outermost ones, along a straight line
    on the log scale against the normal distribution."""
    a, z = log(np.asarray(q, dtype=float), target), normal((np.arange(count) + 0.5) / count)
    i = np.clip(np.searchsorted(Z, z) - 1, 0, len(Z) - 2)
    out = a[..., i] + (a[..., i + 1] - a[..., i]) * (z - Z[i]) / (Z[i + 1] - Z[i])
    out = np.clip(unlog(out, target), 0, None)
    return out if target == ADMISSIONS else np.minimum(out, MAX_ER)


def draw(q: np.ndarray, links: np.ndarray, target: str, rng: np.random.Generator, count: int = COUNT) -> np.ndarray:
    """(4 weeks, 23 quantiles) -> (count paths, 4 weeks). Every one of a week's values is used exactly once."""
    order = (rng.standard_normal((count, len(q))) @ np.linalg.cholesky(links).T).argsort(axis=0).argsort(axis=0)
    return np.take_along_axis(values(q, target, count).T, order, axis=0)


def add(config: dict, forecast: pd.DataFrame) -> pd.DataFrame:
    """The hub's submission table with the paths added below the quantiles, for the targets that have correlations under [paths]."""
    settings, parts = config.get("paths", {}), [forecast]
    for target, (kind, label, decimals) in KINDS.items():
        for location, t in forecast[(forecast["target"] == target) & (forecast["output_type"] == "quantile")].groupby("location"):
            six = settings.get(f"{kind}_{'us' if location == 'US' else 'states'}")
            q = t.assign(horizon=t["horizon"].astype(int), level=t["output_type_id"].astype(float).round(3), value=t["value"].astype(float))
            q = q.pivot(index="horizon", columns="level", values="value").reindex(index=HORIZONS, columns=LEVELS)
            if six is None or q.isna().any(axis=None):
                continue
            day = pd.Timestamp(t["reference_date"].iloc[0])
            rng = np.random.default_rng([int(day.strftime("%Y%m%d")), *f"{label}{location}".encode()])
            s = np.round(draw(q.to_numpy(), table(six), target, rng), decimals)
            ends = [str((day + pd.Timedelta(weeks=h)).date()) for h in HORIZONS]
            parts.append(pd.DataFrame({
                "reference_date": str(day.date()), "target": target, "horizon": np.tile(HORIZONS, len(s)), "location": location,
                "target_end_date": np.tile(ends, len(s)), "output_type": "sample",
                "output_type_id": np.repeat([f"{label}{location}-{i + 1:03d}" for i in range(len(s))], len(HORIZONS)),
                "value": s.ravel().astype(int) if decimals == 0 else s.ravel()}, dtype=object))
    return pd.concat([p.astype(object) for p in parts], ignore_index=True)[list(forecast.columns)]


def check(t: pd.DataFrame, count: int = COUNT) -> None:
    """Every path is complete, no value is missing or negative, and the paths' middle agrees with the forecast's median."""
    s = t[t["output_type"] == "sample"].assign(value=lambda x: x["value"].astype(float), horizon=lambda x: x["horizon"].astype(int))
    if s.empty:
        raise ValueError("no paths were made")
    groups = s.groupby(["target", "location"])
    if (groups.size() != count * len(HORIZONS)).any() or (groups["output_type_id"].nunique() != count).any() or (s.groupby("output_type_id").size() != len(HORIZONS)).any():
        raise ValueError("a place has missing paths")
    if not np.isfinite(s["value"]).all() or (s["value"] < 0).any() or (s["output_type_id"].str.len() > 15).any():
        raise ValueError("paths have missing or negative values, or labels that are too long")
    q = t[(t["output_type"] == "quantile")]
    q = q[q["output_type_id"].astype(float) == 0.5].assign(horizon=lambda x: x["horizon"].astype(int)).set_index(["target", "location", "horizon"])["value"].astype(float)
    middle = s.groupby(["target", "location", "horizon"])["value"].median()
    if ((middle - q.reindex(middle.index)).abs() > 0.02 * middle + np.where(middle.index.get_level_values(0) == ADMISSIONS, 1.5, 0.0005)).any():
        raise ValueError("the paths do not match the forecast")


# --- Scores. s: (paths, weeks), y: (weeks). Lower is better. ---

def crps(s: np.ndarray, y: float) -> float:
    """Error of one number's forecast given as equally likely values: like the weighted interval score, with all intervals."""
    s, n = np.sort(s), len(s)
    return float(np.abs(s - y).mean() - ((2 * np.arange(1, n + 1) - n - 1) * s).sum() / n ** 2)


def energy(s: np.ndarray, y: np.ndarray) -> float:
    """The same for whole paths: the average distance to the real path, minus half the average distance between two of ours."""
    gaps = np.sqrt(np.maximum(((s[:, None] - s[None]) ** 2).sum(-1), 0))
    return float(np.sqrt(((s - y) ** 2).sum(-1)).mean() - gaps.mean() / 2)


def variogram(s: np.ndarray, y: np.ndarray) -> float:
    """Are the differences between the weeks as large as in reality? Of these scores, the one that sees wrong links best."""
    a, b = np.triu_indices(s.shape[1], 1)
    return float(((np.sqrt(np.abs(y[a] - y[b])) - np.sqrt(np.abs(s[:, a] - s[:, b])).mean(0)) ** 2).sum())


def scores(s: np.ndarray, y: np.ndarray, target: str) -> dict[str, float]:
    """All on the log scale, as the hub scores its forecasts."""
    ls, ly = log(s, target), log(y, target)
    return {"whole path": energy(ls, ly), "total": crps(log(s.sum(1), target), log(y.sum(), target)),
            "highest week": crps(ls.max(1), ly.max()), "links": variogram(ls, ly)}
