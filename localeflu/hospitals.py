"""How many hospitals had reported when a week's admissions were first published, from the CDC's NHSN data (US public domain).

Live: downloaded from the CDC's Wednesday file. Past weeks: hospitals-reporting.csv, from the releases kept by Carnegie Mellon's
Delphi group (December 2024 - September 2026). Weeks in neither are corrected by the typical past revision instead.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .locales import CODES

URL = "https://data.cdc.gov/resource/mpgq-jmmr.json"   # NHSN weekly hospital data, preliminary (Wednesday)
ADMISSIONS, HOSPITALS = "totalconfflunewadm", "totalconfflunewadmhosprep"
PAST = Path(__file__).resolve().parents[1] / "hospitals-reporting.csv"
LIVE = "hospitals-live.csv"
WEEK = pd.Timedelta(weeks=1)


def update(folder: Path, tries: int = 4) -> None:
    """Download the newest week's counts and each place's usual count."""
    since = (pd.Timestamp.now() - 12 * WEEK).date()
    query = urllib.parse.urlencode({"$select": f"weekendingdate,jurisdiction,{ADMISSIONS},{HOSPITALS}",
                                    "$where": f"weekendingdate>='{since}'", "$limit": 5000})
    for i in range(tries):
        try:
            with urllib.request.urlopen(f"{URL}?{query}", timeout=60) as r:
                got = json.loads(r.read())
            break
        except (OSError, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 ** i)
    summary(pd.DataFrame(got)).to_csv(folder / LIVE, index=False)


def summary(raw: pd.DataFrame) -> pd.DataFrame:
    """The newest week, one row per place: first number, hospitals reporting, and the usual number of hospitals
    (the median of the weeks 2 to 5 before, by when nearly all reports are in)."""
    t = raw.assign(week=pd.to_datetime(raw["weekendingdate"]).dt.normalize(), location=raw["jurisdiction"].map(CODES),
                   admissions=pd.to_numeric(raw[ADMISSIONS]), hospitals=pd.to_numeric(raw[HOSPITALS])).dropna(subset=["location"])
    newest = t["week"].max()
    usual = t[t["week"].between(newest - 5 * WEEK, newest - 2 * WEEK)].groupby("location")["hospitals"].median()
    out = t[t["week"] == newest].assign(usual=lambda x: x["location"].map(usual))
    return out[["week", "location", "admissions", "hospitals", "usual"]].dropna()


def load(folder: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p, dtype={"location": str}, parse_dates=["week"]) for p in (PAST, folder / LIVE) if p.exists()]
    return pd.concat(parts).drop_duplicates(["week", "location"], keep="last")


def factors(table: pd.DataFrame | None, newest: pd.Series) -> pd.Series:
    """What to multiply each place's newest number by: usual hospitals / hospitals reporting, never below 1.
    newest: the published numbers. A place is left out if the counts belong to another release (its number differs)."""
    if table is None:
        return pd.Series(dtype=float)
    t = table[table["week"] == newest.name].set_index("location")
    t = t[(t["hospitals"] > 0) & (t["usual"] > 0) & (t["admissions"] == newest.reindex(t.index))]
    return (t["usual"] / t["hospitals"]).clip(lower=1)
