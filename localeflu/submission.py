"""Reads locales.toml and combines the locale models into one hub submission."""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .corrections import NewestWeek
from .data import ADMISSIONS, WEEK, Snapshot
from .locales import CODES
from .models import MODELS
from .scoring import LEVELS

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path = ROOT / "locales.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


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
    return MODELS[settings.pop("model")](**settings)


def locale_models(config: dict) -> dict:
    unknown = set(config["locales"]) - set(CODES)
    if unknown:
        raise ValueError(f"Unknown locales: {sorted(unknown)}")
    chosen = {k: config["locales"].get(k, config["default"]["recipe"]) for k in CODES}
    return {k: build_model(config, v) for k, v in chosen.items() if v is not False}


def build(config: dict, snap: Snapshot, horizons=(0, 1, 2, 3)) -> pd.DataFrame:
    parts = []
    for name, model in locale_models(config).items():
        try:
            q = model.forecast(snap, CODES[name], horizons)
        except ValueError as e:  # one state's data problem must not stop the others
            print(f"WARNING: {name} left out of the submission: {e}")
            continue
        for h, row in zip(horizons, q):
            parts.append(pd.DataFrame({
                "reference_date": snap.reference_date.date(), "target": ADMISSIONS, "horizon": h, "location": CODES[name],
                "target_end_date": (snap.reference_date + h * WEEK).date(), "output_type": "quantile",
                "output_type_id": LEVELS, "value": np.round(row)}))   # the hub requires whole numbers; rounding keeps the order
    if not parts:
        raise ValueError("No locale could be forecast")
    table = pd.concat(parts, ignore_index=True)
    check(table)
    return table.astype({"value": "int64"})   # written as 95, not 95.0


def check(t: pd.DataFrame) -> None:
    v = t["value"].to_numpy().reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Forecast has missing or negative values")
    if (np.diff(v, axis=1) < 0).any():
        raise ValueError("Quantiles are not in increasing order")
    if (v != np.round(v)).any():
        raise ValueError("The hub requires whole numbers of admissions")
