"""A small neural network trained on all states together, which first also learns from other epidemics (lessons.py).

It sees what the trees see, plus the last seven weeks in more detail, and predicts all 23 quantiles of the growth for the four horizons at once,
trained on the score itself (weighted interval score of log admissions). First it learns from flu, COVID-19 and RSV admissions and earlier flu
seasons together, then from flu alone. The average of several networks that differ only in their random start.

Needs PyTorch. Without it, or without the other epidemics' data, it raises Unavailable, and an average goes on without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .. import lessons
from ..clues import Context
from ..data import Snapshot
from ..locales import CODES
from ..scoring import LEVELS
from .trees import TreeGrowth

HORIZONS = (0, 1, 2, 3)
OWN = 5        # the tag of today's flu admissions among the sources; 3 and 4 are not used (sources that did not help in tests)
LIMIT = 5.0    # standardized inputs are cut off here


class Unavailable(ValueError):
    """The network cannot be used at all now (not a problem of one location)."""
    part, note = "the neural network", "network warning"


@dataclass
class Network(TreeGrowth):
    seeds: int = 8             # networks averaged
    width: int = 64
    dropout: float = 0.15
    blur: float = 0.2          # random noise added to the inputs in training, so that it does not memorize them
    decay: float = 0.01
    rate: float = 0.004
    batch: int = 512
    passes_all: int = 14       # over flu and other epidemics
    passes_flu: int = 6        # then over flu only, at a quarter of the learning rate
    others_per_row: float = 3.0   # rows from other epidemics per flu row in each pass

    def flu_rows(self, snap: Snapshot) -> dict[str, np.ndarray]:
        """Past weeks of every state and, marked `now`, the newest one."""
        parts, us = [], Context.build(snap, "US").admissions
        for name, location in CODES.items():
            if name == "US" or location not in snap.admissions:
                continue
            c, X, w = self.inputs(snap, location)
            a, n = c.admissions, len(c.weeks)
            if snap.weather is None or not self.weather:
                F = np.c_[X[:, 1:], np.full((n, 5), np.nan)]
            else:
                F = np.array(self.features(snap, location, c.weeks, X, 1, 2), float)
                level = self.weather_level(snap, location)
                F[-1, X.shape[1] - 1 + (0 if level == 0 else 4 if level == 1 else 5):] = np.nan
            y = np.stack([np.r_[a[s:], np.full(s, np.nan)] - a for s in (h + snap.weeks_to_reference for h in HORIZONS)], axis=1)
            now = np.arange(n) == n - 1
            ok = np.isfinite(X).all(axis=1) & (np.isfinite(y).any(axis=1) | now)
            parts.append((F[ok], lessons.recent(a, c.er, us)[ok], y[ok], w[ok], np.full(ok.sum(), int(location)), c.weeks[ok].to_numpy(), now[ok]))
        return dict(zip(("F", "G", "y", "weight", "location", "week", "now"), (np.concatenate(p) for p in zip(*parts))))

    @staticmethod
    def all_inputs(F, G, place, week, virus, source) -> tuple[np.ndarray, np.ndarray]:
        """The network's inputs (0 where unknown) and the tags that say which virus and source a row is from."""
        _, k = np.unique(place, return_inverse=True)
        own = G[:, lessons.BACK].astype(float)
        level = own - (np.bincount(k, own) / np.bincount(k))[k]
        er_known = np.isfinite(G[:, lessons.BACK + 1:2 * lessons.BACK + 1]).all(axis=1)
        day = week.astype("datetime64[D]").astype(int) % 365.25 * 2 * np.pi / 365.25
        season = [f(k * day) for k in (1, 2) for f in (np.sin, np.cos)]
        return np.c_[np.nan_to_num(F), np.nan_to_num(G), level, er_known, np.stack(season, axis=1)].astype("f4"), np.c_[np.eye(3)[virus], np.eye(6)[source]].astype("f4")

    def predict(self, snap: Snapshot) -> dict[int, np.ndarray]:
        """{location: growth, horizons x quantiles} for the newest week. Worked out once per deadline."""
        key = ("network", repr(self))
        if key in snap.cache:
            return snap.cache[key]
        try:
            import torch
        except ImportError as e:
            raise Unavailable("PyTorch is not installed") from e
        if snap.other is None:
            raise Unavailable("no data on other epidemics")
        torch.set_num_threads(1)   # the same result on every computer of a kind
        d, o = self.flu_rows(snap), lessons.table(snap.other, snap.admissions)
        last, gap = d["week"].max(), snap.weeks_to_reference
        past = np.isfinite(d["y"]).any(axis=1)
        middle, spread = np.nanmean(d["F"][past], axis=0), np.nanstd(d["F"][past], axis=0) + 1e-6
        F = np.clip((d["F"] - middle) / spread, -LIMIT, LIMIT).astype("f4")
        X, tags = self.all_inputs(F, d["G"].astype("f4"), d["location"], d["week"], np.zeros(len(F), int), np.full(len(F), OWN))
        m, s = X[past].mean(axis=0), X[past].std(axis=0) + 1e-6
        m[:F.shape[1]], s[:F.shape[1]] = 0, 1   # already standardized
        ready = lambda X, tags: torch.tensor(np.c_[np.clip((X - m) / s, -LIMIT, LIMIT), tags], dtype=torch.float32)
        tensor = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        now = d["now"]
        flu = ready(X, tags)[past], tensor(d["y"][past]), tensor(d["weight"][past] / d["weight"][past].mean())
        # other epidemics: only outcomes known a week before the newest flu week
        week = np.timedelta64(7, "D")
        keep = o["week"] <= last - 2 * week
        y = o["y"][keep][:, gap - 1:gap + 3].copy()
        for h in HORIZONS:
            y[o["week"][keep] + (gap + h) * week > last - week, h] = np.nan
        ok = np.isfinite(y).any(axis=1)
        o, y = {k: v[keep][ok] for k, v in o.items()}, y[ok]
        X2, tags2 = self.all_inputs(np.zeros((len(y), F.shape[1])), o["G"].astype("f4"), o["series"], o["week"], o["virus"], o["source"])
        others = ready(X2, tags2), tensor(y)
        chance = o["weight"] / np.bincount(o["source"], o["weight"])[o["source"]]   # every source equally often
        chance = chance / chance.sum()
        size = tensor(np.nanstd(d["y"][past], axis=0).astype("f4"))
        growth = 0
        for seed in range(self.seeds):
            net = self.train_one(torch, seed, flu, others, chance, size)
            with torch.no_grad():
                growth = growth + net(ready(X, tags)[now]).view(-1, 4, len(LEVELS)).numpy() * size.numpy()[None, :, None] / self.seeds
        snap.cache[key] = dict(zip(d["location"][now], np.sort(growth, axis=-1)))
        return snap.cache[key]

    def train_one(self, torch, seed: int, flu, others, chance, size):
        nn, levels = torch.nn, torch.tensor(np.asarray(LEVELS), dtype=torch.float32)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n = flu[0].shape[1]
        net = nn.Sequential(nn.Linear(n, self.width), nn.SiLU(), nn.Dropout(self.dropout), nn.Linear(self.width, self.width), nn.SiLU(),
                            nn.Dropout(self.dropout), nn.Linear(self.width, 4 * len(LEVELS)))
        nn.init.zeros_(net[-1].weight)
        with torch.no_grad():   # start from a plain bell curve around "no change"
            net[-1].bias.copy_((torch.tensor([NormalDist().inv_cdf(float(q)) for q in LEVELS], dtype=torch.float32) * 0.8).repeat(4))
        for passes, rate, extra in ((self.passes_all, self.rate, int(self.others_per_row * len(flu[0]))), (self.passes_flu, self.rate / 4, 0)):
            steps = passes * -(-(len(flu[0]) + extra) // self.batch)
            optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=self.decay)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps)
            for _ in range(passes):
                X, y, w = flu
                if extra:
                    i = torch.tensor(rng.choice(len(chance), extra, p=chance))
                    X, y, w = torch.cat([X, others[0][i]]), torch.cat([y, others[1][i]]), torch.cat([w, torch.ones(extra)])
                for i in torch.randperm(len(X)).split(self.batch):
                    known = torch.isfinite(y[i])
                    miss = torch.nan_to_num(y[i])[..., None] - net(X[i] + self.blur * torch.randn_like(X[i])).view(-1, 4, len(LEVELS)) * size[None, :, None]
                    loss = (torch.maximum(levels * miss, (levels - 1) * miss).mean(-1) * known * w[i][:, None]).sum() / known.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
        return net.eval()

    def forecast(self, snap: Snapshot, location: str, horizons=HORIZONS) -> np.ndarray:
        if location == "US":
            raise ValueError("US: the network is for states only")
        if self.target != "admissions" or not set(horizons) <= set(HORIZONS):
            raise ValueError("the network forecasts admissions at horizons 0 to 3 only")
        growth = self.predict(snap)
        if int(location) not in growth:
            raise ValueError(f"{location}: missing data in the latest weeks")
        return self.to_values(self.latest(Context.build(snap, location), location) + growth[int(location)][list(horizons)])
