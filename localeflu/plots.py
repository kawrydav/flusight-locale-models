"""Pictures of a season: weekly flu admissions in each locale, with our forecasts on top.

The forecasts come from the files the weekly job saved (forecasts/), or, with replay=True, from re-running today's model on
each past week with only the data known then (cached in plots/, so a second call is quick). Pictures are saved as PNG files
in plots/<season>/, which git ignores: they are for looking at, not for the repo. Needs matplotlib (pip install -e ".[plot]").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ADMISSIONS, WEEK, History
from .locales import CODES
from .scoring import LEVELS
from .submission import ROOT, build, correction

OUT = ROOT / "plots"
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
NAMES = {v: k for k, v in CODES.items()}
Q = {0.05: "q05", 0.25: "q25", 0.5: "q50", 0.75: "q75", 0.95: "q95"}


def season_weeks(season: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(f"{season}-09-01"), pd.Timestamp(f"{season + 1}-06-30")


def _tidy(t: pd.DataFrame, source: str) -> pd.DataFrame:
    """One row per (reference_date, location, horizon) with the 5%, 25%, 50%, 75% and 95% levels."""
    t = t[(t["output_type"] == "quantile") & (t["target"] == ADMISSIONS)].assign(level=lambda x: x["output_type_id"].astype(float).round(3))
    t = t[t["level"].isin(list(Q))]
    w = t.pivot_table(index=["reference_date", "location", "horizon"], columns="level", values="value").rename(columns=Q)
    return w.reset_index().assign(source=source)


def saved(season: int) -> pd.DataFrame:
    """Forecasts the weekly job saved in forecasts/ for this season."""
    first, last = season_weeks(season)
    tables = []
    for p in sorted((ROOT / "forecasts").glob("*.csv")):
        d = pd.Timestamp(p.name[:10])
        if first <= d <= last:
            tables.append(pd.read_csv(p, dtype={"location": str, "output_type_id": str}).assign(reference_date=d))
    return _tidy(pd.concat(tables), "submitted") if tables else pd.DataFrame()


def replay(config: dict, history: History, season: int) -> pd.DataFrame:
    """Today's model on each past week of the season, with only the data known then. Cached per week."""
    first, last = season_weeks(season)
    end = min(last, history.truth().index[-1] + WEEK)
    cache = OUT / "replay"
    cache.mkdir(parents=True, exist_ok=True)
    tables = []
    for d in pd.date_range(first, end, freq="W-SAT"):
        if not (d.month >= 10 or d.month <= 5):
            continue
        path = cache / f"{d.date()}.csv"
        if not path.exists():
            snap = history.snapshot(d, correction(config))
            if snap.weeks_to_reference != 1:
                continue
            print(f"replaying {d.date()}", flush=True)
            build(config, snap, er=False).assign(reference_date=d).to_csv(path, index=False)
        tables.append(pd.read_csv(path, dtype={"location": str, "output_type_id": str}, parse_dates=["reference_date"]))
    return _tidy(pd.concat(tables), "replay") if tables else pd.DataFrame()


def _draw(ax, truth: pd.Series, f: pd.DataFrame, small: bool):
    """Admissions as a dark line; each week's forecast as a thin blue line of its middle guesses (0-3 weeks ahead);
    the newest forecast with its 50% and 90% ranges."""
    for d, g in f.groupby("reference_date"):
        g = g.sort_values("horizon"); x = d + g["horizon"].to_numpy() * WEEK
        ax.plot(x, g["q50"], color=BLUE, lw=0.8 if small else 1.2, alpha=0.55, zorder=2)
    if len(f):
        g = f[f["reference_date"] == f["reference_date"].max()].sort_values("horizon")
        x = g["reference_date"].iloc[0] + g["horizon"].to_numpy() * WEEK
        ax.fill_between(x, g["q05"], g["q95"], color=BLUE, alpha=0.15, lw=0, zorder=1)
        ax.fill_between(x, g["q25"], g["q75"], color=BLUE, alpha=0.3, lw=0, zorder=1)
        ax.plot(x, g["q50"], color=BLUE, lw=1.5 if small else 2, zorder=3)
    ax.plot(truth.index, truth.to_numpy(), color=INK, lw=1.2 if small else 2, zorder=4)
    if not small:
        ax.scatter(truth.index, truth.to_numpy(), s=14, color=INK, zorder=5, edgecolors="white", linewidths=0.8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7 if small else 10, length=0 if small else 3)
    ax.set_ylim(bottom=0)


def pictures(config: dict, history: History, season: int, locales: list[str] | None = None, use_replay: bool = False,
             latest: bool = False) -> Path:
    """latest: only the newest forecast, not the earlier weeks' guesses (saved in plots/<season>/latest/)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    first, last = season_weeks(season)
    truth = history.truth().loc[first:last]
    f = replay(config, history, season) if use_replay else saved(season)
    if latest and len(f):
        f = f[f["reference_date"] == f["reference_date"].max()]
    kind = "replay of today's model, data as known each week" if use_replay else "forecasts as submitted"
    newest = f"made for the week ending {f['reference_date'].max().date()}" if len(f) else "none yet"
    folder = OUT / str(season) / ("latest" if latest else "")
    folder.mkdir(parents=True, exist_ok=True)
    names = locales or list(CODES)
    fmt = mdates.DateFormatter("%b")
    updated = f"latest week {history.truth().index[-1].date()}"

    for name in names:
        loc = CODES[name]
        fig, ax = plt.subplots(figsize=(7, 4.8), dpi=170)
        _draw(ax, truth[loc].dropna() if loc in truth else pd.Series(dtype=float), f[f["location"] == loc] if len(f) else f, small=False)
        ax.xaxis.set_major_formatter(fmt); ax.set_xlim(first, last)
        fig.text(0.02, 0.975, f"{name}: flu hospital admissions per week, {season}-{str(season + 1)[2:]}", fontsize=12, color=INK, va="top")
        note = (f"Black: admissions ({updated}). Blue: our newest forecast, {newest},\n"
                f"0-3 weeks ahead: middle guess, and 50% and 90% ranges shaded.") if latest else (
                f"Black: admissions ({updated}). Blue: our middle guess each week, 0-3 weeks ahead\n"
                f"({kind}). Shaded: the newest forecast's 50% and 90% ranges.")
        fig.text(0.02, 0.925, note, fontsize=7.5, color=MUTED, va="top")
        fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(folder / f"{name}.png"); plt.close(fig)

    if locales is None:   # all locales on one page, each with its own scale
        cols = 6; rows = -(-len(names) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.9), dpi=130)
        for ax, name in zip(axes.flat, names):
            loc = CODES[name]
            _draw(ax, truth[loc].dropna() if loc in truth else pd.Series(dtype=float), f[f["location"] == loc] if len(f) else f, small=True)
            ax.set_title(name, loc="left", fontsize=9, color=INK, pad=2)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[10, 1, 4])); ax.xaxis.set_major_formatter(fmt); ax.set_xlim(first, last)
        for ax in axes.flat[len(names):]:
            ax.axis("off")
        fig.suptitle(f"Flu hospital admissions per week, {season}-{str(season + 1)[2:]}. Black: admissions ({updated}). "
                     + (f"Blue: our newest forecast ({newest}) with 50% and 90% ranges. " if latest else f"Blue: our weekly middle guesses ({kind}). ") + "Each panel has its own scale.", x=0.01, ha="left", fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(folder / "all.png"); plt.close(fig)
    return folder


def steps(config: dict, history: History, season: int, locales: list[str], use_replay: bool = False) -> Path:
    """One picture per locale, one panel per forecast week from left to right: admissions as known at that deadline (black),
    what happened afterwards (light gray), and that week's forecast with its 50% and 90% ranges (blue). Same scale in every
    panel. Saved in plots/<season>/steps/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    first, _ = season_weeks(season)
    f = replay(config, history, season) if use_replay else saved(season)
    if not len(f):
        raise SystemExit("no forecasts for this season yet (use --replay to re-run today's model on past weeks)")
    dates = sorted(f["reference_date"].unique())
    final = history.truth()
    right = pd.Timestamp(dates[-1]) + 4 * WEEK
    kind = "today's model re-run with the data known each week" if use_replay else "forecasts as submitted"
    folder = OUT / str(season) / "steps"
    folder.mkdir(parents=True, exist_ok=True)
    known = {d: history.snapshot(d).admissions for d in dates}   # as published by each deadline
    for name in locales:
        loc = CODES[name]
        g = f[f["location"] == loc]
        top = max(final[loc].loc[first:right].max(), g["q95"].max()) * 1.05
        fig, axes = plt.subplots(1, len(dates), figsize=(2.6 * len(dates), 3.4), dpi=150, sharey=True)
        for ax, d in zip(np.atleast_1d(axes), dates):
            d = pd.Timestamp(d)
            then = known[d][loc].loc[first:] if loc in known[d] else pd.Series(dtype=float)
            after = final[loc].loc[then.index[-1] if len(then) else first:right]
            ax.plot(after.index, after.to_numpy(), color="#b3b3b3", lw=1.5, zorder=2)
            ax.plot(then.index, then.to_numpy(), color=INK, lw=1.8, zorder=4)
            h = g[g["reference_date"] == d].sort_values("horizon")
            x = d + h["horizon"].to_numpy() * WEEK
            ax.fill_between(x, h["q05"], h["q95"], color=BLUE, alpha=0.15, lw=0, zorder=1)
            ax.fill_between(x, h["q25"], h["q75"], color=BLUE, alpha=0.3, lw=0, zorder=1)
            ax.plot(x, h["q50"], color=BLUE, lw=2, zorder=3)
            ax.set_title(f"made {(d - pd.Timedelta(days=3)).strftime('%b %d')}", loc="left", fontsize=9, color=INK, pad=3)
            ax.set_xlim(first, right); ax.set_ylim(0, top)
            ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=7, length=0)
        fig.suptitle(f"{name}, {season}-{str(season + 1)[2:]}: each week's forecast, left to right. Black: admissions as known at that "
                     f"deadline. Gray: what happened next. Blue: that week's forecast ({kind}), middle guess with 50% and 90% ranges.",
                     x=0.005, ha="left", fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(folder / f"{name}.png"); plt.close(fig)
    return folder


def seasons(history: History, locales: list[str]) -> Path:
    """Real weekly admissions of every season with data, one line per season on a shared September-to-June axis
    (no forecasts). The current season is drawn darkest. Saved in plots/seasons/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = history.truth()
    folder = OUT / "seasons"
    folder.mkdir(parents=True, exist_ok=True)
    years = sorted({d.year - (d.month < 8) for d in truth.index})
    colors = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # past seasons, fixed order
    ticks = [(m, pd.Timestamp(2001 if m >= 8 else 2002, m, 1)) for m in (9, 10, 11, 12, 1, 2, 3, 4, 5, 6)]
    for name in locales:
        loc = CODES[name]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=170)
        for i, y in enumerate(years):
            t = truth[loc].loc[f"{y}-08-01":f"{y + 1}-07-31"].dropna() if loc in truth else pd.Series(dtype=float)
            if len(t) < 4:
                continue
            x = [pd.Timestamp(2001 if d.month >= 8 else 2002, d.month, min(d.day, 28)) for d in t.index]   # same axis for all
            current = y == years[-1]
            color = INK if current else colors[i % len(colors)]
            ax.plot(x, t.to_numpy(), color=color, lw=2.4 if current else 1.6, zorder=3 if current else 2)
            k = int(np.argmax(t.to_numpy()))
            ax.annotate(f"{y}-{str(y + 1)[2:]}", (x[k], t.iloc[k]), xytext=(4, 4), textcoords="offset points", fontsize=8,
                        color=INK, fontweight="bold" if current else "normal")
        ax.set_xticks([d for _, d in ticks], [d.strftime("%b") for _, d in ticks])
        ax.set_xlim(pd.Timestamp("2001-09-01"), pd.Timestamp("2002-06-30")); ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, labelsize=9)
        fig.text(0.02, 0.975, f"{name}: flu hospital admissions per week, by season", fontsize=12, color=INK, va="top")
        fig.text(0.02, 0.925, f"Real counts only (latest week {truth.index[-1].date()}). Each line is one season, labelled at its peak; "
                 "black = this season.", fontsize=7.5, color=MUTED, va="top")
        fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(folder / f"{name}.png"); plt.close(fig)
    return folder
