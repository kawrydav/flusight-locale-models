"""The hub's "rate change" target: the chances that a week's admissions are a large decrease, a decrease, stable, an increase or a large increase
from the newest published week, read off the admissions forecast's quantiles.

A change counts per 100,000 people, with limits that grow with the horizon; one of fewer than 10 admissions is always stable. The newest week's number
is our estimate of its final value (corrections.py), because the hub judges the change on final numbers. It is taken as certain here."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ADMISSIONS, WEEK, Snapshot
from .locales import CODES
from .paths import values

RATE = "wk flu hosp rate change"
CATEGORIES = ("large_decrease", "decrease", "stable", "increase", "large_increase")
STABLE, LARGE = (0.3, 0.5, 0.7, 1.0), (1.7, 3.0, 4.0, 5.0)   # per 100,000, for horizons 0 to 3: stable below, large from
FEWEST = 10   # admissions
# People, as in the hub's auxiliary-data/locations.csv for 2026-27 (US Census Bureau), in the order of CODES
PEOPLE = dict(zip(CODES.values(), (
    5157699, 740133, 7582384, 3088354, 39431263, 5957493, 3675069, 1051917, 702250, 23372215, 11180878, 1446146, 2001619, 12710158, 6924275, 3241488,
    2970606, 4588372, 4597740, 1405012, 6263220, 7136171, 10140459, 5793151, 2943045, 6245466, 1137233, 2005465, 3267467, 1409032, 9500851, 2130256,
    19867248, 11046024, 796568, 11883304, 4095393, 4272371, 13078751, 1112308, 5478831, 924669, 7227750, 31290831, 3503613, 648493, 8811195, 7958180,
    1769979, 5960975, 587618, 3203295, 340110988), strict=True))


def category(change, location: str, horizon: int) -> np.ndarray:
    """0 (large decrease) to 4 (large increase) for a change in the number of admissions."""
    change, unit = np.asarray(change, dtype=float), PEOPLE[location] / 100_000
    size = np.abs(change)
    stable = (size < FEWEST) | (size / unit < STABLE[horizon])
    return np.where(stable, 2, 2 + np.sign(change) * np.where(size / unit >= LARGE[horizon], 2, 1)).astype(int)


def chances(q: np.ndarray, start: float, location: str, horizon: int) -> np.ndarray:
    """(23 quantiles of the week's admissions) -> the probabilities of the five categories, from 2,000 equally likely whole numbers."""
    change = np.round(values(q, ADMISSIONS, 2000)) - round(start)
    return np.bincount(category(change, location, horizon), minlength=5) / 2000


def rows(snap: Snapshot, admissions: pd.DataFrame) -> pd.DataFrame:
    """The submission table's rows for this target. admissions: the admissions forecast in the same format."""
    if snap.weeks_to_reference != 1:
        raise ValueError("the newest week is not the one before the reference date")
    out = []
    for (location, horizon), t in admissions.groupby(["location", "horizon"], sort=False):
        start = snap.admissions[location].iloc[-1]
        if np.isfinite(start):
            out.append(pd.DataFrame({
                "reference_date": snap.reference_date.date(), "target": RATE, "horizon": horizon, "location": location,
                "target_end_date": (snap.reference_date + horizon * WEEK).date(), "output_type": "pmf", "output_type_id": CATEGORIES,
                "value": chances(t.sort_values("output_type_id")["value"].to_numpy(dtype=float), start, location, horizon)}))
    table = pd.concat(out, ignore_index=True)
    if not np.allclose(table.groupby(["location", "horizon"])["value"].sum(), 1):
        raise ValueError("the probabilities do not add up to 1")
    return table
