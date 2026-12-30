"""Hub data, and what was known of it at each forecast deadline."""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import er_revisions, hospitals, lessons, weather

DATA = Path(__file__).resolve().parents[1] / "data"
HUB = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main/"
ADMISSIONS, ER = "wk inc flu hosp", "wk inc flu prop ed visits"
WEEK = pd.Timedelta(weeks=1)


def fetch(path: str, tries: int = 5) -> bytes | None:
    """Download a hub file, retrying temporary failures. None if the file does not exist."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(HUB + path, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == tries - 1:
                raise
        time.sleep(2 ** i)


def update(folder: Path = DATA) -> Path:
    """Download the hub's data file, which holds every past release (about 4 MB)."""
    folder.mkdir(parents=True, exist_ok=True)
    path, tmp = folder / "time-series.parquet", folder / "download.tmp"
    content = fetch("target-data/time-series.parquet")
    if content is None:
        raise SystemExit("The hub's data file was not found. Has it moved?")
    tmp.write_bytes(content)
    pd.read_parquet(tmp, columns=["as_of"])  # fails here, before replacing the old file, if the download is broken
    tmp.replace(path)
    try:
        hospitals.update(folder)
    except Exception as e:   # the newest week is then corrected by the typical past revision
        (folder / hospitals.LIVE).unlink(missing_ok=True)
        print(f"WARNING: hospital counts download failed: {e}")
    try:
        lessons.update(folder)
    except Exception as e:   # the blend then goes on without the neural network
        (folder / lessons.FILE).unlink(missing_ok=True)
        print(f"WARNING: COVID-19 and RSV data download failed: {e}")
    try:
        weather.update(folder)
    except Exception as e:   # the forecast can go ahead without it; the trees then leave weather out
        print(f"WARNING: weather download failed: {e}")
    try:
        weather.update_forecast(folder)
    except Exception as e:   # the trees then leave out the coming week's humidity
        (folder / "weather-forecast.parquet").unlink(missing_ok=True)
        print(f"WARNING: humidity forecast download failed: {e}")
    return path


@dataclass
class Snapshot:
    """The data known at one deadline. Tables have one row per week and one column per location code."""
    reference_date: pd.Timestamp   # the Saturday after the Wednesday deadline
    admissions: pd.DataFrame
    er: pd.DataFrame               # share of ER visits that are for flu
    er_as_published: bool          # False: no old release exists, so later-corrected ER values were used
    cache: dict = field(default_factory=dict, repr=False, compare=False)   # results that several locales' models share
    revisions: pd.DataFrame | None = None   # if the newest week was corrected: how, per location (see corrections.py)
    weather: dict | None = None   # see weather.py
    other: dict | None = None     # other epidemics, see lessons.py

    @property
    def weeks_to_reference(self) -> int:
        return (self.reference_date - self.admissions.index[-1]).days // 7


class History:
    """All releases of the hub's data, with a lookup by forecast date."""
    hospitals: pd.DataFrame | None = None   # hospitals reporting, see hospitals.py
    other: dict | None = None               # other epidemics, see lessons.py

    def __init__(self, table: pd.DataFrame, daily_weather: pd.DataFrame | None = None, forecast: pd.DataFrame | None = None,
                 hospitals_reporting: pd.DataFrame | None = None):
        self.hospitals = hospitals_reporting
        t = table.assign(week=pd.to_datetime(table["target_end_date"]), as_of=pd.to_datetime(table["as_of"]))
        self.admissions, self.er = self._releases(t, ADMISSIONS), self._releases(t, ER)
        self.weather = (weather.weekly(daily_weather, forecast) | {"normals": weather.normals()}
                        if daily_weather is not None else None)

    @classmethod
    def load(cls, folder: Path = DATA) -> "History":
        path = folder / "time-series.parquet"
        if not path.exists():
            raise SystemExit("No data yet. Run: python -m localeflu update")
        w, f = folder / "weather.parquet", folder / "weather-forecast.parquet"
        history = cls(pd.read_parquet(path), pd.read_parquet(w) if w.exists() else None, pd.read_parquet(f) if f.exists() else None,
                      hospitals.load(folder))
        history.other = lessons.load(folder)
        return history

    @staticmethod
    def _releases(t: pd.DataFrame, target: str) -> dict[pd.Timestamp, pd.DataFrame]:
        t = t[t["target"] == target]
        return {a: g.pivot_table(index="week", columns="location", values="observation").asfreq("7D")
                for a, g in t.groupby("as_of")}

    def truth(self) -> pd.DataFrame:
        """Latest known admissions, used only for scoring."""
        return self.admissions[max(self.admissions)]

    def first_releases(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The first published number for each week and location, and when it was published."""
        if not hasattr(self, "_first"):
            newest = [t.iloc[-6:].stack().rename("value").reset_index().assign(released=a)   # a week first appears among the newest few
                      for a, t in sorted(self.admissions.items())]
            first = pd.concat(newest).drop_duplicates(["week", "location"])   # earliest release, missing values already dropped
            self._first = (first.pivot(index="week", columns="location", values="value"),
                           first.pivot(index="week", columns="location", values="released"))
        return self._first

    def snapshot(self, reference_date, correction=None, deadline=None) -> Snapshot:
        """correction: a corrections.NewestWeek, to replace the newest week's numbers with estimates of their final values.
        deadline: the day forecasts were due, if not the Wednesday before (a holiday extension)."""
        ref = pd.Timestamp(reference_date)
        if ref.weekday() != 5:
            raise ValueError(f"{ref.date()} is not a Saturday")
        deadline = ref - pd.Timedelta(days=3) if deadline is None else pd.Timestamp(deadline)
        last_week = ref - WEEK
        known = [a for a, x in self.admissions.items() if a <= deadline and x.index[-1] <= last_week]
        if not known:
            raise ValueError(f"No admissions data was available for {ref.date()}")
        adm = self.admissions[max(known)]
        recent = [a for a in self.er if a <= deadline and (ref - a).days <= 12]
        if recent:
            er = self.er[max(recent)]
        elif self.er:
            er = self.er[max(self.er)].loc[:last_week]
        else:
            er = adm.iloc[:0]
        # the coming week's humidity runs to the reference date: forecast live, actual weather in backtests
        w = None if self.weather is None else {k: v if k == "normals" else v.loc[:ref if k == "QV2M_ahead" else deadline]
                                               for k, v in self.weather.items()}
        if correction is None:
            return Snapshot(ref, adm, er, bool(recent), weather=w, other=self.other)
        if correction.er_visits and recent:
            er = er_revisions.corrected(self.er, max(recent), deadline, cache=self.__dict__.setdefault("_er_ages", {}))
        first, released = self.first_releases()
        published, before = adm.iloc[-1], adm.iloc[-2]
        reporting = hospitals.factors(self.hospitals, published)
        failed = correction.failures(adm, er, reporting)
        if len(failed):
            adm = adm.copy()
            adm.loc[adm.index[-1], failed.index] = failed
            if "US" in adm:   # the published total holds the failed numbers
                adm.loc[adm.index[-1], "US"] += (failed - published[failed.index]).sum()
            print(f"NOTE: failed report replaced: {', '.join(f'{k}: {published[k]:.0f} -> {v:.0f}' for k, v in failed.items())}")
        adm = correction.raise_second_week(adm, hospitals.factors(self.hospitals, before, weeks_old=1))
        table = correction.table(first, released, adm, deadline)
        table = correction.use_hospitals(adm, table, reporting, skip=failed.index)
        return Snapshot(ref, correction.apply(adm, table), er, bool(recent), revisions=table, weather=w, other=self.other)


def log_counts(x):
    return np.log(np.maximum(x, 0) + 1)
