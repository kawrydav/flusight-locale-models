"""The unattended weekly job: wait for the CDC's Wednesday data, check it, and save one forecast before the deadline.

Meant to be run several times on Wednesday. Runs before the data is out do nothing; once a forecast is saved it is never changed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ADMISSIONS, WEEK, History, Snapshot
from .locales import CODES

CODES_TO_NAME = {v: k for k, v in CODES.items()}
from .submission import EASTERN, ROOT, build, correction, current_round, deadline_day, due, file_name, locale_models

ALARM_HOUR = 20   # from 8 PM Eastern on the deadline day, still having no data counts as a failure (GitHub then sends an email)


def not_ready(snap: Snapshot) -> str | None:
    newest, needed = snap.admissions.index[-1], snap.reference_date - WEEK
    if newest != needed:
        return f"admissions for the week ending {needed.date()} are not out yet (newest: {newest.date()})"
    if not snap.er_as_published or snap.er.index[-1] != needed:
        return f"ER visits for the week ending {needed.date()} are not out yet"
    return None


def problems(config: dict, snap: Snapshot, table: pd.DataFrame) -> list[str]:
    """Things worth a look, which should not stop the other locales' forecasts from being saved."""
    out, adm, er = [], snap.admissions, snap.er
    models = [m for x in locale_models(config).values() for m in getattr(x, "models", [x])]
    lacking = [CODES_TO_NAME[loc] for loc in adm.columns if loc != "US"
               and any(getattr(m, "weather", False) and not m.weather_ready(snap, loc) for m in models)]
    if lacking:
        out.append(f"no weather for the latest week in {len(lacking)} places ({', '.join(lacking[:5])}...); their trees left it out")
    no_forecast = [CODES_TO_NAME[loc] for loc in adm.columns if loc != "US" and CODES_TO_NAME[loc] not in lacking
                   and any(getattr(m, "humidity_ahead", False) and m.weather_level(snap, loc) == 1 for m in models)]
    if "network warning" in snap.cache:
        out.append(f"the neural network was left out of the blend: {snap.cache['network warning']}")
    if "states warning" in snap.cache:
        out.append(f"the US total was made without the sum of the states: {snap.cache['states warning']}")
    if no_forecast:
        out.append(f"no humidity forecast for the coming week in {len(no_forecast)} places ({', '.join(no_forecast[:5])}...); "
                   "their trees left it out")
    for name in locale_models(config):
        loc = CODES[name]
        rows = table[(table["location"] == loc) & (table["output_type_id"] == 0.5) & (table["target"] == ADMISSIONS)]
        if rows.empty:
            out.append(f"{name}: no forecast")
            continue
        if loc in er and np.isnan(er[loc].iloc[-1]) and np.isfinite(er[loc].iloc[-2]):
            out.append(f"{name}: the latest ER visits are missing")
        last, first = adm[loc].iloc[-1], float(rows.sort_values("horizon")["value"].iloc[0])   # newest week, as corrected
        if last >= 30 and not last / 3 <= first <= last * 3:
            out.append(f"{name}: forecast of {first:.0f} is far from the latest count of {last:.0f}")
    return out


def run(config: dict, history: History, now: datetime | None = None, folder: Path = ROOT / "forecasts", practice: bool = False) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = (now or datetime.now(EASTERN)).astimezone(EASTERN)
    saturday = current_round(config, now)
    if practice and not_ready(history.snapshot(saturday)):
        saturday -= timedelta(days=7)
    path = folder / file_name(config, saturday)
    if path.exists():
        print(f"{path.name} is already saved")
        return 0
    if not practice and now >= due(config, saturday):
        print(f"MISSED: the deadline for {saturday} has passed and no forecast was saved")
        return 1
    deadline = None if practice else deadline_day(config, saturday)
    snap = history.snapshot(saturday, correction(config), deadline)
    reason = not_ready(snap)
    if reason:
        late = now.date() == deadline_day(config, saturday) and now.hour >= ALARM_HOUR
        print(f"{'STILL WAITING' if late else 'Waiting'}: {reason}")
        return int(late)
    table = build(config, snap)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {path.name}: {table['location'].nunique()} locales, {len(table)} rows")
    found = problems(config, snap, table)
    for p in found:
        print("CHECK", p)
    return int(bool(found))
