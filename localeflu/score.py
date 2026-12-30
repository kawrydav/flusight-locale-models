"""A provisional score of one round: our forecasts against every other team's in the CDC hub.

Each forecast is scored against the newest published numbers, and against the same numbers after our own correction for hospitals
that have not reported yet. The second leans in our favor, because our forecasts start from the same correction. Neither is final:
the CDC revises its numbers for weeks, and a round is complete only when all its weeks are known.

Score: weighted interval score (WIS) on the log scale, divided by the hub baseline's over the same places and weeks. Below 1 is better
than the baseline. "states" is the 50 states and DC. Models with fewer than 75% of the places and weeks are left out."""
from __future__ import annotations

import io
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, hospitals, paths
from .data import ADMISSIONS, ER, WEEK, History
from .locales import CODES
from .scoring import LEVELS, wis
from .submission import correction, load_config

REPO = data.HUB.split("githubusercontent.com/")[1].split("/main")[0]
BASELINE, ENSEMBLE = "FluSight-baseline", "FluSight-ensemble"
OURS = "kawrydav-"
VISITS, SHARE = "https://data.cdc.gov/resource/rdmq-nq56.json", "percent_visits_influenza"   # NSSP, share of ER visits by state
NAMES = ("Alabama,Alaska,Arizona,Arkansas,California,Colorado,Connecticut,Delaware,District of Columbia,Florida,Georgia,Hawaii,Idaho,Illinois,"
         "Indiana,Iowa,Kansas,Kentucky,Louisiana,Maine,Maryland,Massachusetts,Michigan,Minnesota,Mississippi,Missouri,Montana,Nebraska,Nevada,"
         "New Hampshire,New Jersey,New Mexico,New York,North Carolina,North Dakota,Ohio,Oklahoma,Oregon,Pennsylvania,Rhode Island,South Carolina,"
         "South Dakota,Tennessee,Texas,Utah,Vermont,Virginia,Washington,West Virginia,Wisconsin,Wyoming,Puerto Rico,United States").split(",")   # as CODES
STATES = [c for c in CODES.values() if c not in ("US", "72")]
SHOWN = ("US", "CA", "TX", "FL", "NY", "PA")
SCALES = {ADMISSIONS: np.log1p, ER: lambda x: np.log(np.asarray(x, dtype=float) + 0.0005)}   # 0.0005 = 0.05% of visits: keeps tiny shares from dominating


def read(content: bytes, parquet: bool) -> dict[str, pd.DataFrame]:
    """One team's file as {target: table with a row per (location, horizon) and a column per quantile}. Incomplete rows are dropped."""
    t = pd.read_parquet(io.BytesIO(content)) if parquet else pd.read_csv(io.BytesIO(content), dtype={"location": str, "output_type_id": str})
    t = t[(t["output_type"] == "quantile") & t["target"].isin(SCALES)]
    t = t.assign(location=t["location"].astype(str).str.zfill(2), horizon=pd.to_numeric(t["horizon"], errors="coerce"),
                 level=pd.to_numeric(t["output_type_id"], errors="coerce").round(3), value=pd.to_numeric(t["value"], errors="coerce"))
    t = t.dropna(subset=["horizon", "level", "value"]).astype({"horizon": int})
    tables = {k: g.pivot_table(index=["location", "horizon"], columns="level", values="value").reindex(columns=LEVELS).dropna()
              for k, g in t.groupby("target")}
    return {k: v for k, v in tables.items() if len(v)}


def read_paths(content: bytes, parquet: bool) -> dict[str, dict[str, np.ndarray]]:
    """One team's sample paths as {target: {location: (paths, 4 weeks)}}."""
    t = pd.read_parquet(io.BytesIO(content)) if parquet else pd.read_csv(io.BytesIO(content), dtype={"location": str, "output_type_id": str}, low_memory=False)
    t = t[(t["output_type"] == "sample") & t["target"].isin(SCALES)]
    t = t.assign(location=t["location"].astype(str).str.zfill(2), horizon=pd.to_numeric(t["horizon"], errors="coerce"), value=pd.to_numeric(t["value"], errors="coerce"))
    out = {}
    for target, g in t[t["horizon"].between(0, 3)].groupby("target"):
        w = g.pivot_table(index=["location", "output_type_id"], columns="horizon", values="value").reindex(columns=range(4))
        out[target] = {k: np.maximum(x.to_numpy(dtype=float), 0) for k, x in w.groupby(level=0)}
    return out


def path_scores(sent: dict[str, dict[str, np.ndarray]], ours: str, truth: pd.DataFrame, saturday: pd.Timestamp, weeks: int, places, target: str) -> pd.DataFrame:
    """Every team's paths over the first `weeks` weeks against ours: its error divided by ours over the places both have, so above 1 is worse than us."""
    real = {p: truth[p].reindex(pd.date_range(saturday, periods=weeks, freq="7D")).to_numpy(dtype=float) for p in places if p in truth}
    real = {p: y for p, y in real.items() if np.isfinite(y).all()}
    mine = {p: paths.scores(sent[ours][p][:, :weeks], y, target) for p, y in real.items() if p in sent[ours]}
    rows = {}
    for model, x in sent.items():
        both = [p for p in mine if p in x and len(x[p]) >= 50 and np.isfinite(x[p][:, :weeks]).all()]
        if both and len(both) >= 0.75 * len(real):
            rows[model] = (pd.DataFrame([paths.scores(x[p][:, :weeks], real[p], target) for p in both]).mean()
                           / pd.DataFrame([mine[p] for p in both]).mean())
    return pd.DataFrame(rows).T.sort_values("whole path")


def forecasts(saturday: pd.Timestamp, folder: Path, read=read) -> dict[str, dict]:
    """{model: read(its file)} for the round. Files are kept in `folder` by content, so only new or changed ones are downloaded."""
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1", timeout=60) as r:
        tree = json.load(r)
    if tree["truncated"]:
        raise SystemExit("GitHub's file list is incomplete")
    found = {m[1]: (x["path"], x["sha"]) for x in tree["tree"]
             if (m := re.fullmatch(rf"model-output/([^/]+)/{saturday.date()}-\1\.(csv|parquet)", x["path"]))}

    def one(item):
        model, (path, sha) = item
        file = folder / sha
        if not file.exists():
            file.write_bytes(data.fetch(path))
        return model, read(file.read_bytes(), path.endswith(".parquet"))

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, found.items()))


def cdc(query_url: str, **query) -> pd.DataFrame:
    with urllib.request.urlopen(f"{query_url}?{urllib.parse.urlencode({'$' + k: v for k, v in query.items()})}", timeout=60) as r:
        return pd.DataFrame(json.load(r))


def straight_from_cdc() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The last eight weeks of admissions and ER visit shares from the CDC's own files, which the hub's file follows, sometimes a day later."""
    since = (pd.Timestamp.now() - 8 * WEEK).date()
    a = cdc(hospitals.URL, select=f"weekendingdate,jurisdiction,{hospitals.ADMISSIONS}", where=f"weekendingdate>='{since}'", limit=5000)
    e = cdc(VISITS, select=f"week_end,geography,{SHARE}", where=f"week_end>='{since}' AND county='All'", limit=5000)
    e["place"] = e["geography"].map(dict(zip(NAMES, CODES.values(), strict=True)))
    a["place"] = a["jurisdiction"].map({**CODES, "USA": "US"})
    tables = [t.assign(week=pd.to_datetime(t[w]), value=pd.to_numeric(t[v]) / unit).dropna(subset=["place", "value"])
              .pivot_table(index="week", columns="place", values="value").asfreq("7D")
              for t, w, v, unit in ((a, "weekendingdate", hospitals.ADMISSIONS, 1), (e, "week_end", SHARE, 100))]
    return tables[0], tables[1]


def add_newest(history: History) -> list[str]:
    """If the CDC already has a newer week than the hub's file, add it to the history as today's release. Returns what was added."""
    added, today = [], pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    for name, releases, t in zip(("admissions", "ER visits"), (history.admissions, history.er), straight_from_cdc()):
        old = releases[max(releases)]
        if t.index[-1] > old.index[-1]:
            releases[today] = t.combine_first(old)[list(old.columns)].asfreq("7D")
            added.append(name)
    return added


def relative(tables: dict[str, pd.DataFrame], truth: pd.DataFrame, saturday: pd.Timestamp, places, scale) -> pd.Series:
    """{model: its mean WIS divided by the baseline's over the same places and weeks}, best first."""
    real = {(p, h): float(truth.at[saturday + h * WEEK, p]) for h in range(4) for p in places
            if saturday + h * WEEK in truth.index and p in truth and np.isfinite(truth.at[saturday + h * WEEK, p])}
    scores = {}
    for model, t in tables.items():
        keys = [k for k in real if k in t.index]
        if keys and len(keys) >= 0.75 * len(real):
            q = scale(np.maximum(t.loc[keys].to_numpy(dtype=float), 0))
            scores[model] = pd.Series(wis(q, scale(np.array([real[k] for k in keys]))), index=pd.MultiIndex.from_tuples(keys))
    base = scores.get(BASELINE)
    if base is None:
        return pd.Series(dtype=float)
    out = {}
    for model, s in scores.items():
        common = s.index.intersection(base.index)
        if len(common) >= 0.75 * len(real):
            out[model] = s[common].mean() / base[common].mean()
    return pd.Series(out, dtype=float).sort_values()


def report(day: str | None = None) -> None:
    history, config = History.load(), load_config()
    added = add_newest(history)
    released = max(history.admissions)
    last = history.admissions[released].index[-1]
    saturday = last if day is None else pd.Timestamp(day)
    fixed = history.snapshot(last + WEEK, correction(config), released)
    er = history.er[max(history.er)] if history.er else pd.DataFrame()
    teams = forecasts(saturday, data.DATA / "rounds")
    print(f"Round {saturday.date()}: {len(teams)} models. Numbers released {released.date()}. PROVISIONAL, the CDC will still revise them.")
    if added:
        print(f"The hub's file is not updated yet: {' and '.join(added)} taken straight from the CDC.")
    for target, published, corrected in ((ADMISSIONS, history.admissions[released], fixed.admissions), (ER, er, fixed.er)):
        weeks = [saturday + h * WEEK for h in range(4) if saturday + h * WEEK in published.index]
        print(f"\n=== {target}: " + (f"{len(weeks)} of 4 weeks known, the newest {weeks[-1].date()}" if weeks else "no real numbers for this round yet"))
        if not weeks:
            continue
        tables = {m: t[target] for m, t in teams.items() if target in t}
        for name, places in (("states", STATES), ("US", ["US"])):
            a, b = (relative(tables, truth, saturday, places, SCALES[target]) for truth in (published, corrected))
            if a.empty:
                print(f"\n{name}: no baseline forecast or no published number to compare with")
                continue
            t = pd.DataFrame({"as published": a, "rank": a.rank(method="min"), "corrected": b, "rank ": b.rank(method="min")}).sort_values("as published")
            keep = (np.arange(len(t)) < 6) | t.index.str.startswith(OURS) | t.index.isin([BASELINE, ENSEMBLE])
            print(f"\n{name}, {len(t)} models: error relative to the baseline\n" + t[keep].astype({"rank": "Int64", "rank ": "Int64"}).round(3).to_string())
        for model in [m for m in tables if m.startswith(OURS)][:1]:
            f = "{:,.0f}".format if target == ADMISSIONS else "{:.2%}".format
            for h, week in enumerate(pd.date_range(saturday, periods=4, freq="7D")):
                if week in weeks:
                    print(f"\n{model}, week to {week.date()}: median (95% range) | as published | corrected")
                    for k in SHOWN:
                        if (CODES[k], h) in tables[model].index:
                            q = tables[model].loc[(CODES[k], h)]
                            print(f"  {k}  {f(q[0.5])} ({f(q[0.025])} - {f(q[0.975])}) | {f(published.at[week, CODES[k]])} | {f(corrected.at[week, CODES[k]])}")
    print_paths(saturday, {ADMISSIONS: (history.admissions[released], fixed.admissions), ER: (er, fixed.er)})


def print_paths(saturday: pd.Timestamp, truths: dict) -> None:
    """The sample paths of all teams that sent them. Needs at least two known weeks, as one week says nothing about how weeks go together."""
    sent = forecasts(saturday, data.DATA / "rounds", read_paths)
    for target, (published, corrected) in truths.items():
        teams = {m: x[target] for m, x in sent.items() if target in x}
        weeks = sum(saturday + h * WEEK in published.index for h in range(4))
        ours = next((m for m in teams if m.startswith(OURS)), None)
        print(f"\n=== Sample paths, {target}: {len(teams)} models, {weeks} of 4 weeks known")
        if ours is None or weeks < 2:
            print("nothing to score: " + ("we sent no paths in this round" if ours is None else "at least two weeks must be known"))
            continue
        for label, truth in (("as published", published), ("corrected", corrected)):
            for name, places in (("states", STATES), ("US", ["US"])):
                t = path_scores(teams, ours, truth, saturday, weeks, places, target)
                print(f"\n{name}, {label}: error relative to ours (above 1: worse than us)\n" + t.round(2).to_string())
