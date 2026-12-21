"""Daily temperature and humidity from NASA POWER, at each state's center of population (2020 Census).

Dry, cold spells are followed by faster flu growth. The trees can use, for each week: how warm and how humid the past
seven days were compared with normal, how humid they were, and how humid the target week normally is. "Normal" is the
2005-2019 average for that time of year, saved once in weather-normals.csv.

NASA's newest days are quick estimates that it later replaces. Backtests use the values as downloaded, which for past
weeks are the final ones.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NORMALS = Path(__file__).resolve().parents[1] / "weather-normals.csv"
START = "20220101"
POINTS = {"01": (33.016, -86.753), "02": (61.409, -148.962), "04": (33.371, -111.882), "05": (35.199, -92.713),
          "06": (35.491, -119.348), "08": (39.535, -105.185), "09": (41.493, -72.879), "10": (39.334, -75.548),
          "11": (38.910, -77.014), "12": (27.839, -81.636), "13": (33.411, -83.891), "15": (21.112, -157.485),
          "16": (44.220, -115.225), "17": (41.312, -88.373), "18": (40.144, -86.252), "19": (41.937, -93.037),
          "20": (38.481, -96.409), "21": (37.838, -85.261), "22": (30.696, -91.474), "23": (44.267, -69.765),
          "24": (39.137, -76.802), "25": (42.274, -71.350), "26": (42.865, -84.213), "27": (45.190, -93.559),
          "28": (32.575, -89.566), "29": (38.433, -92.235), "30": (46.761, -111.319), "31": (41.168, -97.222),
          "32": (37.016, -116.174), "33": (43.149, -71.456), "34": (40.438, -74.424), "35": (34.608, -106.332),
          "36": (41.472, -74.591), "37": (35.539, -79.675), "38": (47.340, -99.445), "39": (40.439, -82.797),
          "40": (35.607, -96.854), "41": (44.754, -122.588), "42": (40.443, -76.965), "44": (41.756, -71.450),
          "45": (34.022, -80.996), "46": (43.987, -98.922), "47": (35.821, -86.332), "48": (30.910, -97.329),
          "49": (40.386, -111.948), "50": (44.102, -72.824), "51": (37.850, -77.766), "53": (47.330, -121.633),
          "54": (38.823, -80.671), "55": (43.724, -89.031), "56": (42.695, -106.985), "72": (18.283, -66.349)}


def _one(location: str, end: str, tries: int = 4) -> pd.DataFrame:
    lat, lon = POINTS[location]
    query = urllib.parse.urlencode({"parameters": "T2M,QV2M", "community": "AG", "latitude": f"{lat:.3f}",
                                    "longitude": f"{lon:.3f}", "start": START, "end": end, "format": "JSON"})
    for i in range(tries):
        try:
            request = urllib.request.Request(f"{URL}?{query}", headers={"User-Agent": "localeflu"})
            with urllib.request.urlopen(request, timeout=90) as r:
                values = json.load(r)["properties"]["parameter"]
            t = pd.DataFrame(values).replace(-999.0, np.nan)
            t.index = pd.to_datetime(t.index, format="%Y%m%d")
            return t.rename_axis("date").reset_index().assign(location=location)
        except (OSError, ValueError, KeyError):
            if i == tries - 1:
                raise
            time.sleep(5 * 2 ** i)


def update(folder: Path) -> Path:
    """Download daily weather since 2022 for every point (52 small requests)."""
    with ThreadPoolExecutor(4) as pool:
        t = pd.concat(pool.map(lambda loc: _one(loc, f"{date.today():%Y%m%d}"), POINTS))
    path = folder / "weather.parquet"
    t.to_parquet(path)
    return path


def weekly(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Averages of the seven days ending on each day, one table per measure (rows: days, columns: locations)."""
    out = {}
    for k in ("T2M", "QV2M"):
        wide = daily.pivot_table(index="date", columns="location", values=k, dropna=False).asfreq("D")
        out[k] = wide.rolling(7).mean()   # NaN if any of the seven days is missing
    return out


def normals() -> dict[str, pd.DataFrame]:
    t = pd.read_csv(NORMALS, dtype={"location": str})
    return {k: t.pivot(index="day_of_year", columns="location", values=k) for k in ("T2M", "QV2M")}


def clues(weather: dict, location: str, weeks: pd.DatetimeIndex, step: int) -> np.ndarray:
    """One row per week: temperature and humidity compared with normal, humidity, and the target week's normal humidity."""
    n = weather["normals"]
    get = lambda k: weather[k][location].reindex(weeks).to_numpy() if location in weather[k] else np.full(len(weeks), np.nan)
    normal = lambda k, days: n[k][location].reindex(days.day_of_year).to_numpy()
    t, q = get("T2M"), get("QV2M")
    target = weeks + pd.Timedelta(weeks=step)
    out = np.stack([t - normal("T2M", weeks), q - normal("QV2M", weeks), q, normal("QV2M", target)], axis=1)
    return out.round(3)   # far finer than NASA's accuracy; stops tiny rounding noise from changing which way a tree splits
