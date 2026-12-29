"""Other epidemics for the neural network to learn from: COVID-19 and RSV hospital admissions, and earlier flu seasons.

COVID-19 and RSV: the CDC's COVID-19 and RSV forecast hubs, newest release (downloaded by `update`). Earlier flu: flu-history.csv, the share of
doctor visits for flu-like illness times the share of flu tests that are positive, by state, 2010-11 to 2019-20 and 2022-23 (CDC FluView: ILINet
and WHO/NREVSS). All are US government data in the public domain.
"""
from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/CDCgov/{}-forecast-hub/main/target-data/time-series.parquet"
HUBS = {"covid": "covid19", "rsv": "rsv"}
FLU = Path(__file__).resolve().parents[1] / "flu-history.csv"
FILE = "other-viruses.parquet"
RSV_FROM = "2024-11-09"   # before, few hospitals reported RSV
TYPICAL = 300             # earlier flu is scaled to the state's admissions, or to this where they are unknown
BACK, AHEAD = 7, 7        # weeks of history among the inputs; the furthest week predicted


def newest(table: pd.DataFrame, virus: str) -> pd.DataFrame:
    """The newest release of admissions and ER shares in one long table."""
    out = []
    for kind, target in (("admissions", f"wk inc {virus} hosp"), ("er", f"wk inc {virus} prop ed visits")):
        t = table[table["target"] == target]
        t = t[t["as_of"].astype(str) == t["as_of"].astype(str).max()]
        if t.empty:
            raise ValueError(f"no {target} in the {virus} hub's data")
        out.append(pd.DataFrame({"virus": virus, "kind": kind, "week": pd.to_datetime(t["target_end_date"]).to_numpy(),
                                 "location": t["location"].to_numpy(), "value": t["observation"].to_numpy(float)}))
    return pd.concat(out)


def update(folder: Path, tries: int = 4) -> None:
    got = []
    for virus, hub in HUBS.items():
        for i in range(tries):
            try:
                with urllib.request.urlopen(URL.format(hub), timeout=60) as r:
                    got.append(newest(pd.read_parquet(io.BytesIO(r.read())), virus))
                break
            except OSError:
                if i == tries - 1:
                    raise
                time.sleep(2 ** i)
    pd.concat(got).to_parquet(folder / FILE, index=False)


def load(folder: Path) -> dict | None:
    """{(virus, "admissions" or "er"): weeks x locations}, and ("flu", "history"). None if the download is missing."""
    if not (folder / FILE).exists():
        return None
    t = pd.read_parquet(folder / FILE)
    out = {k: g.pivot_table(index="week", columns="location", values="value").asfreq("7D") for k, g in t.groupby(["virus", "kind"])}
    flu = pd.read_csv(FLU, index_col="week", parse_dates=True)
    return out | {("flu", "history"): flu.asfreq("7D")}


def lags(a: np.ndarray) -> np.ndarray:
    """The log level 1 to 7 weeks earlier, minus now."""
    return np.stack([np.r_[np.full(k, np.nan), a[:-k]] - a for k in range(1, BACK + 1)], axis=1)


def recent(own: np.ndarray, er: np.ndarray, national: np.ndarray) -> np.ndarray:
    """The inputs every epidemic has: one row per week, all on the log scale."""
    return np.c_[lags(own), own, lags(er), lags(national), national - np.nanmean(national)]


def table(other: dict, flu_admissions: pd.DataFrame) -> dict[str, np.ndarray]:
    """One row per series and week. y: log growth over the next 1 to 7 weeks; source: 0 COVID-19, 1 RSV, 2 earlier flu; virus: 0 flu, 1 COVID-19, 2 RSV."""
    since = flu_admissions.loc["2022-10-01":].quantile(0.95).to_dict()
    old = other["flu", "history"]
    size = {g: since.get(g, TYPICAL) for g in old}
    total = (old * pd.Series(size) / old.quantile(0.95)).sum(axis=1, min_count=20)
    rsv = other["rsv", "admissions"].loc[RSV_FROM:]
    parts, series = [], 0
    for source, virus, x, national, er in ((0, 1, other["covid", "admissions"], None, other["covid", "er"]), (1, 2, rsv, None, other["rsv", "er"]),
                                           (2, 0, old, total * TYPICAL / np.nanpercentile(total, 95), None)):
        us = np.log1p((x["US"] if national is None else national.reindex(x.index)).to_numpy(float))
        month = x.index.month
        weight = np.where((month >= 9) | (month <= 5), 1.0, 0.3 if virus else 0.1)
        for place in x.columns.drop("US", errors="ignore"):
            if x[place].notna().sum() <= 40:
                continue
            v = x[place].to_numpy(float)
            if source == 2:
                v = v * size[place] / max(np.nanpercentile(v, 95), 1e-9)
            a = np.log1p(np.maximum(v, 0))
            e = np.log(er[place].reindex(x.index).to_numpy(float) + 1e-4) if er is not None and place in er else np.full(len(a), np.nan)
            y = np.stack([np.r_[a[k:], np.full(k, np.nan)] - a for k in range(1, AHEAD + 1)], axis=1)
            G = recent(a, e, us)
            ok = np.isfinite(G[:, :BACK + 1]).all(axis=1) & np.isfinite(G[:, 2 * BACK + 1:]).all(axis=1) & np.isfinite(y).any(axis=1)
            n = ok.sum()
            parts.append((G[ok], np.clip(y[ok], -3, 3), weight[ok], np.full(n, source), np.full(n, virus), np.full(n, series), x.index[ok].to_numpy()))
            series += 1
    return dict(zip(("G", "y", "weight", "source", "virus", "series", "week"), (np.concatenate(p) for p in zip(*parts))))
