"""Replays past weeks: forecast with only what was known then, and compare with the CDC baseline."""
from __future__ import annotations

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ADMISSIONS, DATA, HUB, WEEK, History
from .scoring import LEVELS, wis

HORIZONS = (0, 1, 2, 3)


def baseline(date: pd.Timestamp, folder: Path = DATA / "baseline") -> pd.DataFrame | None:
    """The official FluSight-baseline forecast, downloaded once. None if there was no round that week."""
    name = f"{date.date()}-FluSight-baseline.csv"
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(HUB + "model-output/FluSight-baseline/" + name, timeout=60) as r:
                path.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
    t = pd.read_csv(path, dtype={"location": str, "output_type_id": str})
    t = t[(t["target"] == ADMISSIONS) & (t["output_type"] == "quantile")]
    return t.assign(level=t["output_type_id"].astype(float).round(3)).pivot_table(
        index=["location", "horizon"], columns="level", values="value").reindex(columns=LEVELS)


def run(models: dict[str, object], history: History, start="2023-10-07") -> pd.DataFrame:
    """models: hub location code -> model. Returns one row per forecast, with our WIS and the baseline's."""
    truth = history.truth()
    dates = [d for d in pd.date_range(start, truth.index[-1], freq="W-SAT") if d.month >= 9 or d.month <= 6]
    with ThreadPoolExecutor(8) as ex:
        base = dict(zip(dates, ex.map(baseline, dates)))
    rows = []
    for d in dates:
        if base[d] is None:
            continue
        snap = history.snapshot(d)
        for loc, model in models.items():
            try:
                q = model.forecast(snap, loc, HORIZONS)
            except ValueError as e:
                print(f"skipped {d.date()} {e}")
                continue
            for h in HORIZONS:
                week = d + h * WEEK
                y = truth[loc].get(week, np.nan)
                if np.isfinite(y) and (loc, h) in base[d].index:
                    b = base[d].loc[(loc, h)].to_numpy()
                    rows.append((d, d.year - (d.month < 8), loc, h, y, float(wis(q[h], y)), float(wis(b, y)), snap.er_as_published))
    return pd.DataFrame(rows, columns=["reference_date", "season", "location", "horizon", "actual", "wis", "baseline_wis", "er_as_published"])


def summary(r: pd.DataFrame) -> pd.DataFrame:
    """Error relative to the CDC baseline (below 1 is better), per season and overall."""
    f = lambda g: g["wis"].sum() / g["baseline_wis"].sum()
    out = {s: r[r["season"] == s].groupby("location")[["wis", "baseline_wis"]].apply(f) for s in sorted(r["season"].unique())}
    return pd.DataFrame({**out, "all": r.groupby("location")[["wis", "baseline_wis"]].apply(f)})
