"""Reads locales.toml and combines the locale models into one hub submission."""
from __future__ import annotations

import copy

import tomllib
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import rates
from .corrections import NewestWeek
from .data import ADMISSIONS, ER, WEEK, Snapshot
from .locales import CODES
from .models import MODELS
from .scoring import LEVELS

ROOT = Path(__file__).resolve().parents[1]
EASTERN = ZoneInfo("America/New_York")


def load_config(path: Path = ROOT / "locales.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def hub_models(config: dict) -> list[dict]:
    """The main model's config, then one per [variants.<name>]: the same settings with that model name, default recipe,
    locale choices and ER setting."""
    out = [config]
    for name, v in config.get("variants", {}).items():
        c = copy.deepcopy(config)
        c["submission"] = {**c["submission"], "model": name, "er_visits": v.get("er_visits", False), "rate_change": False}
        c["default"] = {"recipe": v["default"]}
        c["locales"] = dict(v.get("locales", {}))
        c.pop("variants")
        c.pop("er", None)
        c.pop("paths", None)   # sample paths come from the main model only
        out.append(c)
    return out


def deadline_day(config: dict, saturday) -> date:
    """The day forecasts for this reference date are due, at 11 PM Eastern: the Wednesday before, unless the CDC moved it
    (`[deadlines]` in locales.toml)."""
    saturday = pd.Timestamp(saturday).date()
    moved = config.get("deadlines", {}).get(str(saturday))
    if moved is None:
        return saturday - timedelta(days=3)
    return moved if isinstance(moved, date) else date.fromisoformat(moved)


def due(config: dict, saturday) -> datetime:
    d = deadline_day(config, saturday)
    return datetime(d.year, d.month, d.day, 23, tzinfo=EASTERN)


def current_round(config: dict, now: datetime) -> date:
    """The reference date being forecast at `now`: the coming Saturday, or the one just past if its deadline was moved
    later and is still ahead."""
    now = now.astimezone(EASTERN)
    saturday = now.date() + timedelta(days=(5 - now.weekday()) % 7)
    previous = saturday - timedelta(days=7)
    return previous if now < due(config, previous) else saturday


def file_name(config: dict, reference_date) -> str:
    return f"{reference_date}-{config['submission']['team']}-{config['submission']['model']}.csv"


def correction(config: dict) -> NewestWeek | None:
    """How to estimate the final value of the newest week, or None to use the CDC's first number as it is."""
    settings = dict(config.get("correction", {}))
    return NewestWeek(**settings) if settings.pop("newest_week", False) else None


def build_model(config: dict, entry):
    """entry: a recipe name, or {recipe = ..., setting = override, ...}."""
    entry = {"recipe": entry} if isinstance(entry, str) else dict(entry)
    settings = {**config["recipes"][entry.pop("recipe")], **entry}
    if "average_of" in settings:   # a list of other recipes
        settings["models"] = [build_model(config, e) for e in settings.pop("average_of")]
    if "states" in settings:       # the recipe for the states that are added up
        settings["states"] = build_model(config, settings["states"])
    return MODELS[settings.pop("model")](**settings)


def locale_models(config: dict) -> dict:
    unknown = set(config["locales"]) - set(CODES)
    if unknown:
        raise ValueError(f"Unknown locales: {sorted(unknown)}")
    chosen = {k: config["locales"].get(k, config["default"]["recipe"]) for k in CODES}
    return {k: build_model(config, v) for k, v in chosen.items() if v is not False}


def for_target(model, target: str):
    """The same model and settings, forecasting another series ("admissions" or "er")."""
    if hasattr(model, "models"):   # an average: retarget each part
        return replace(model, models=[for_target(m, target) for m in model.models])
    return replace(model, target=target)


def rows(snap: Snapshot, name: str, target: str, q: np.ndarray, horizons) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({
        "reference_date": snap.reference_date.date(), "target": ER if target == "er" else ADMISSIONS, "horizon": h,
        "location": CODES[name], "target_end_date": (snap.reference_date + h * WEEK).date(), "output_type": "quantile",
        "output_type_id": LEVELS, "value": row}) for h, row in zip(horizons, q)], ignore_index=True)


MAX_ER = 0.25   # the hub rejects a whole file if any ER visit share is higher


def er_values(q: np.ndarray) -> np.ndarray:
    return np.round(np.minimum(q, MAX_ER), 6)


def build(config: dict, snap: Snapshot, horizons=(0, 1, 2, 3), er: bool | None = None) -> pd.DataFrame:
    """Every locale's admissions forecast, and (if `er_visits` in [submission], or er=True) its ER-visit share forecast
    from the same models and settings, or from those in [er] if given. A locale whose ER share is not reported is left out of that part only."""
    er = config["submission"].get("er_visits", False) if er is None else er
    adm, share, no_er = [], [], []
    er_models = {}
    if er and "er" in config:   # [er]: other models for the ER share (default recipe and locale choices)
        er_models = locale_models({**config, "default": {"recipe": config["er"]["default"]}, "locales": dict(config["er"].get("locales", {}))})
    for name, model in locale_models(config).items():
        try:
            q = model.forecast(snap, CODES[name], horizons)
        except ValueError as e:  # one state's data problem must not stop the others
            print(f"WARNING: {name} left out of the submission: {e}")
            continue
        adm.append(rows(snap, name, "admissions", np.round(q), horizons))   # the hub requires whole numbers; rounding keeps the order
        if er:
            try:
                share.append(rows(snap, name, "er", er_values(for_target(er_models.get(name, model), "er").forecast(snap, CODES[name], horizons)), horizons))
            except ValueError:
                no_er.append(name)
    if not adm:
        raise ValueError("No locale could be forecast")
    if no_er:
        print(f"No ER visit forecast (ER share not reported lately): {', '.join(no_er)}")
    table = pd.concat(adm, ignore_index=True)
    check(table)
    table = table.astype({"value": "int64"}).astype({"value": object})   # written as 95, not 95.0
    if share:
        s = pd.concat(share, ignore_index=True)
        check(s, whole=False)
        table = pd.concat([table, s.astype({"value": object})], ignore_index=True)
    if config["submission"].get("rate_change", False):
        try:   # a problem with this optional part must not stop the rest
            table = pd.concat([table.astype(object), rates.rows(snap, table[table["target"] == ADMISSIONS]).astype(object)], ignore_index=True)
        except Exception as e:
            print(f"WARNING: no rate change forecast: {e}")
    return table


def check(t: pd.DataFrame, whole: bool = True) -> None:
    v = t["value"].to_numpy(dtype=float).reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Forecast has missing or negative values")
    if (np.diff(v, axis=1) < 0).any():
        raise ValueError("Quantiles are not in increasing order")
    if not whole and (v > 1).any():
        raise ValueError("ER visit shares must be between 0 and 1")
    if whole and (v != np.round(v)).any():
        raise ValueError("The hub requires whole numbers of admissions")
