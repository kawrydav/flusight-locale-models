"""The neural network for the share of ER visits that are for flu. The same kind of network as network.py, for all locations and the US total.

It sees the trees' clues, the last seven weeks of the place's and the US ER share and of the place's admissions, the level and the time of year. First it
learns from flu, COVID-19 and RSV ER shares and earlier flu seasons (lessons.py) together, then from flu ER shares alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import lessons
from ..clues import ER_OFFSET
from ..data import Snapshot, log_counts
from ..locales import CODES
from ..scoring import LEVELS
from .network import HORIZONS, LIMIT, Network, Unavailable

ER_FROM = "2022-10-01"
OLD_HIGH = 0.06    # earlier flu seasons are scaled so that a state's 95th percentile is this share
OWN = 3            # the tag of today's flu among the sources: 0 COVID-19, 1 RSV, 2 earlier flu
WEATHER = 5        # columns of weather clues


def log_share(x):
    return np.log(x + ER_OFFSET)


def level(a: np.ndarray) -> np.ndarray:
    return a - np.nanmean(a) if np.isfinite(a).any() else a


def recent(own: np.ndarray, admissions: np.ndarray, us: np.ndarray, weeks: pd.DatetimeIndex) -> np.ndarray:
    """What every series has, one row per week: 7 own lags, the value, 7 lags of admissions, 7 of the US, US level; level, admissions known, season."""
    lag, day = lessons.lags(admissions), np.asarray(weeks.day_of_year) * 2 * np.pi / 365.25
    season = [f(k * day) for k in (1, 2) for f in (np.sin, np.cos)]
    return np.c_[lessons.lags(own), own, lag, lessons.lags(us), level(us), level(own), np.isfinite(lag).all(axis=1), np.stack(season, axis=1)]


VALUE, US_PART = lessons.BACK, slice(2 * lessons.BACK + 1, 3 * lessons.BACK + 2)   # positions in recent()


def growth(a: np.ndarray, steps) -> np.ndarray:
    return np.stack([np.r_[a[k:], np.full(k, np.nan)] - a for k in steps], axis=1)


def month_weights(weeks: pd.DatetimeIndex, summer: float) -> np.ndarray:
    return np.where((weeks.month >= 9) | (weeks.month <= 5), 1.0, summer)


def other_epidemics(other: dict) -> dict[str, np.ndarray]:
    """One row per series and week, everything but today's flu; y: growth over the next 1 to 7 weeks."""
    old = other["flu", "history"]
    old = old * OLD_HIGH / old.quantile(0.95)
    sources = [(other["covid", "er"].loc[ER_FROM:], other["covid", "admissions"], 1.0), (other["rsv", "er"].loc[ER_FROM:], other["rsv", "admissions"].loc[lessons.RSV_FROM:], 0.3),
               (old.assign(US=old.mean(axis=1)), None, 0.1)]
    parts = []
    for source, (share, admissions, summer) in enumerate(sources):
        a = log_share(share)
        for place in a.columns.drop("US"):
            if a[place].notna().sum() < 40:
                continue
            x, known = a[place].to_numpy(float), admissions is not None and place in admissions
            adm = np.log1p(admissions[place].reindex(a.index)).to_numpy(float) if known else np.full(len(x), np.nan)
            G, y = recent(x, adm, a["US"].to_numpy(float), a.index), growth(x, range(1, lessons.AHEAD + 1))
            ok = np.isfinite(G[:, :VALUE + 1]).all(axis=1) & np.isfinite(G[:, US_PART]).all(axis=1) & np.isfinite(y).any(axis=1)
            parts.append((G[ok], np.clip(y[ok], -3, 3), month_weights(a.index, summer)[ok], np.full(ok.sum(), source), a.index[ok].to_numpy()))
    return dict(zip(("G", "y", "weight", "source", "week"), (np.concatenate(p) for p in zip(*parts))))


@dataclass
class ErNetwork(Network):
    target: str = "er"

    def flu_rows(self, snap: Snapshot) -> dict[str, np.ndarray]:
        """Past weeks of every location and, marked `now`, the newest one."""
        share = log_share(snap.er.loc[ER_FROM:])
        weeks, gap = share.index, (snap.reference_date - share.index[-1]).days // 7
        if gap > 4:
            raise Unavailable("the newest ER shares are too old")
        parts = []
        for location in CODES.values():
            if location not in share or location not in snap.admissions:
                continue
            c, X, _ = self.inputs(snap, location)
            if location == "US" or snap.weather is None or not self.weather:
                F = np.c_[X[:, 1:], np.full((len(X), WEATHER), np.nan)]
            else:
                F = np.array(self.features(snap, location, c.weeks, X, 1, 2), float)
                known = self.weather_level(snap, location)
                F[-1, X.shape[1] - 1 + (0 if known == 0 else 4 if known == 1 else WEATHER):] = np.nan
            F = pd.DataFrame(F, c.weeks).reindex(weeks).to_numpy()
            x, adm = share[location].to_numpy(float), pd.Series(log_counts(snap.admissions[location]), snap.admissions.index).reindex(weeks).to_numpy(float)
            G, y = recent(x, adm, share["US"].to_numpy(float), weeks), growth(x, [gap + h for h in HORIZONS])
            now = np.arange(len(x)) == len(x) - 1
            ok = np.isfinite(G[:, [0, 1, VALUE, 2 * lessons.BACK + 1]]).all(axis=1) & (np.isfinite(y).any(axis=1) | now)
            parts.append((F[ok], G[ok], y[ok], month_weights(weeks, self.summer_weight)[ok], np.full(ok.sum(), location, object), now[ok]))
        d = dict(zip(("F", "G", "y", "weight", "location", "now"), (np.concatenate(p) for p in zip(*parts))))
        return d | {"last": weeks[-1].to_datetime64(), "gap": gap}

    def predict(self, snap: Snapshot) -> dict[str, np.ndarray]:
        """{location: growth, horizons x quantiles} for the newest week. Worked out once per deadline."""
        key = ("er network", repr(self))
        if key in snap.cache:
            return snap.cache[key]
        try:
            import torch
        except ImportError as e:
            raise Unavailable("PyTorch is not installed") from e
        if snap.other is None:
            raise Unavailable("no data on other epidemics")
        torch.set_num_threads(1)
        d, o = self.flu_rows(snap), other_epidemics(snap.other)
        past, now, last, gap = np.isfinite(d["y"]).any(axis=1), d["now"], d["last"], d["gap"]
        X, clues = np.c_[d["F"], d["G"]].astype(float), d["F"].shape[1]
        with np.errstate(all="ignore"):
            middle, spread = np.nan_to_num(np.nanmean(X[past], axis=0)), np.nan_to_num(np.nanstd(X[past], axis=0)) + 1e-6
        scale = lambda x, m, s: np.clip(np.nan_to_num((x - m) / s), -LIMIT, LIMIT)
        tensor = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        ready = tensor(np.c_[scale(X, middle, spread), np.eye(4)[np.full(len(X), OWN)]])
        flu = ready[past], tensor(d["y"][past]), tensor(d["weight"][past] / d["weight"][past].mean())
        # other epidemics: only outcomes known a week before the newest flu week
        week = np.timedelta64(7, "D")
        keep = o["week"] <= last - 2 * week
        y = o["y"][keep][:, gap - 1:gap + 3].copy()
        for h in HORIZONS:
            y[o["week"][keep] + (gap + h) * week > last - week, h] = np.nan
        ok = np.isfinite(y).any(axis=1)
        o, y = {k: v[keep][ok] for k, v in o.items()}, y[ok]
        others = tensor(np.c_[np.zeros((len(y), clues)), scale(o["G"], middle[clues:], spread[clues:]), np.eye(4)[o["source"]]]), tensor(y)
        chance = o["weight"] / np.bincount(o["source"], o["weight"])[o["source"]]   # every source equally often
        chance = chance / chance.sum()
        size, total = tensor(np.nanstd(d["y"][past], axis=0)), 0
        for seed in range(self.seeds):
            net = self.train_one(torch, seed, flu, others, chance, size)
            with torch.no_grad():
                total = total + net(ready[now]).view(-1, 4, len(LEVELS)).numpy() * size.numpy()[None, :, None] / self.seeds
        snap.cache[key] = dict(zip(d["location"][now], np.sort(total, axis=-1) + d["G"][now][:, VALUE][:, None, None]))
        return snap.cache[key]

    def forecast(self, snap: Snapshot, location: str, horizons=HORIZONS) -> np.ndarray:
        if self.target != "er" or not set(horizons) <= set(HORIZONS):
            raise ValueError("this network forecasts ER shares at horizons 0 to 3 only")
        made = self.predict(snap)
        if location not in made:
            raise ValueError(f"{location}: no ER share for the latest weeks")
        return self.to_values(made[location][list(horizons)])
