"""How much of a state had reported when a week's admissions were first published, from the CDC's NHSN data (US public domain).

Measured in beds: the hospitals that have reported so far have so many of the usual beds. Late hospitals are often small, so counting
hospitals raises the number a little too much. Where beds are not known (such as all past weeks below), hospitals are counted.

Live: downloaded from the CDC's Wednesday file. Past weeks: hospitals-reporting.csv, from the releases kept by Carnegie Mellon's
Delphi group (December 2024 - September 2026). Weeks in neither are corrected by the typical past revision instead.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .locales import CODES

URL = "https://data.cdc.gov/resource/mpgq-jmmr.json"   # NHSN weekly hospital data, preliminary (Wednesday)
ADMISSIONS, HOSPITALS = "totalconfflunewadm", "totalconfflunewadmhosprep"
PAST = Path(__file__).resolve().parents[1] / "hospitals-reporting.csv"
LIVE = "hospitals-live.csv"
BEDS = "numinptbeds"   # inpatient beds of the hospitals that reported
WEEK = pd.Timedelta(weeks=1)


def update(folder: Path, tries: int = 4) -> None:
    """Download the two newest weeks' counts and each place's usual count."""
    since = (pd.Timestamp.now() - 12 * WEEK).date()
    query = urllib.parse.urlencode({"$select": f"weekendingdate,jurisdiction,{ADMISSIONS},{HOSPITALS},{BEDS}",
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
    """The two newest weeks (weeks_old 0 and 1), one row per place: admissions, hospitals reporting and their beds, and the usual number of both
    (the median of the weeks 2 to 5 before, by when nearly all reports are in)."""
    t = raw.assign(week=pd.to_datetime(raw["weekendingdate"]).dt.normalize(), location=raw["jurisdiction"].map(CODES),
                   admissions=pd.to_numeric(raw[ADMISSIONS]), hospitals=pd.to_numeric(raw[HOSPITALS]),
                   beds=pd.to_numeric(raw[BEDS]) if BEDS in raw else np.nan).dropna(subset=["location"])
    newest = t["week"].max()
    usual = t[t["week"].between(newest - 5 * WEEK, newest - 2 * WEEK)].groupby("location")[["hospitals", "beds"]].median()
    out = t[t["week"] >= newest - WEEK].assign(weeks_old=lambda x: (newest - x["week"]).dt.days // 7,
                                               usual=lambda x: x["location"].map(usual["hospitals"]), usual_beds=lambda x: x["location"].map(usual["beds"]))
    return out[["week", "location", "admissions", "hospitals", "usual", "beds", "usual_beds", "weeks_old"]].dropna(subset=["admissions", "hospitals", "usual"])


def load(folder: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p, dtype={"location": str}, parse_dates=["week"]) for p in (PAST, folder / LIVE) if p.exists()]
    return pd.concat(parts).drop_duplicates(["week", "location", "weeks_old"], keep="last")


def factors(table: pd.DataFrame | None, newest: pd.Series, weeks_old: int = 0) -> pd.Series:
    """What to multiply each place's number by, for the newest week (weeks_old 0) or the one before (1): usual beds / beds of the hospitals reporting (without beds: the same with
    the number of hospitals), never below 1.
    newest: that week's published numbers. A place is left out if the counts belong to another release (its number differs)."""
    if table is None:
        return pd.Series(dtype=float)
    t = table[(table["week"] == newest.name) & (table["weeks_old"] == weeks_old)].set_index("location")
    t = t[(t["hospitals"] > 0) & (t["usual"] > 0) & (t["admissions"] == newest.reindex(t.index))]
    factor = t["usual"] / t["hospitals"]
    if "beds" in t:
        known = (t["beds"] > 0) & (t["usual_beds"] > 0)
        factor = factor.mask(known, t["usual_beds"] / t["beds"])
    return factor.clip(lower=1)
