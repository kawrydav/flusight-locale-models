"""python -m localeflu update | forecast [--date YYYY-MM-DD] | backtest [--locales NY,CA] [--recipes NAME,NAME] | weekly | submit | score [YYYY-MM-DD]
                   | plot [--season 2026] [--locales NY,US] [--replay] [--latest] [--steps] [--seasons]"""
import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import backtest, data, hub_pr, record, weekly
from .locales import CODES
from .submission import ROOT, build, build_model, correction, current_round, deadline_day, hub_models, file_name, load_config, locale_models


def main():
    p = argparse.ArgumentParser(prog="localeflu")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the latest data from the CDC hub")
    f = sub.add_parser("forecast", help="write this week's submission file")
    f.add_argument("--date", help="reference date, a Saturday (default: the coming one)")
    f.add_argument("--allow-old-data", action="store_true", help="forecast even if last week's numbers are not out yet")
    b = sub.add_parser("backtest", help="score the models on past seasons against the CDC baseline")
    b.add_argument("--locales", help="comma-separated codes (default: all)")
    b.add_argument("--recipes", help="recipes to compare side by side (default: each locale's own, from locales.toml)")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the latest available week, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the CDC hub as a pull request (needs FLUSIGHT_PR_TOKEN)")
    s.add_argument("--metadata-only", action="store_true", help="send only the model metadata file")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    g = sub.add_parser("plot", help="save pictures of a season's admissions with our forecasts in plots/ (needs matplotlib)")
    g.add_argument("--season", type=int, help="the year the season starts (default: the current one)")
    g.add_argument("--locales", help="comma-separated codes (default: all, plus one page with every locale)")
    g.add_argument("--replay", action="store_true", help="show today's model re-run on each past week instead of the saved forecasts")
    g.add_argument("--latest", action="store_true", help="only the newest forecast, not the earlier weeks' guesses (in plots/SEASON/latest/)")
    g.add_argument("--seasons", action="store_true", help="real curves of every season on one chart, no forecasts (in plots/seasons/; needs --locales)")
    g.add_argument("--steps", action="store_true", help="one panel per forecast week, left to right (in plots/SEASON/steps/; needs --locales)")
    c = sub.add_parser("score", help="provisional score of one round against all other teams (run update first)")
    c.add_argument("round", nargs="?", help="the round's Saturday (default: the newest week with published numbers)")
    a = p.parse_args()
    if a.cmd == "score":
        from . import score
        score.report(a.round)
        return
    if a.cmd == "submit":
        config, gh = load_config(), hub_pr.from_env()
        if gh is None:
            raise SystemExit("FLUSIGHT_PR_TOKEN is not set")
        if a.check:
            raise SystemExit(hub_pr.check_access(config, gh))
        now = datetime.now(weekly.EASTERN)   # every hub model: the main one, then each [variants.<name>]
        raise SystemExit(max(hub_pr.submit(c, gh, now, metadata_only=a.metadata_only) for c in hub_models(config)))
    if a.cmd == "update":
        print("saved", data.update())
        return
    if a.cmd == "weekly":
        data.update()
    config, history = load_config(), data.History.load()
    if a.cmd == "weekly":
        folder = {"folder": Path(a.practice), "practice": True} if a.practice else {}
        codes = []
        for c in hub_models(config):   # the main model, then each [variants.<name>]
            print(f"== {c['submission']['team']}-{c['submission']['model']}")
            place = folder.get("folder", ROOT / "forecasts")
            with record.keep(place, place / "records", ROOT / "data", c):
                codes.append(weekly.run(c, history, **folder))
        raise SystemExit(max(codes))
    if a.cmd == "plot":
        from . import plots
        today = date.today(); season = a.season or (today.year if today.month >= 8 else today.year - 1)
        names = a.locales.split(",") if a.locales else None
        if names and set(names) - set(CODES):
            raise SystemExit(f"Unknown locales: {sorted(set(names) - set(CODES))}")
        if a.seasons:
            if not names:
                raise SystemExit("--seasons needs --locales, e.g. --locales US")
            print("saved in", plots.seasons(history, names))
            return
        if a.steps:
            if not names:
                raise SystemExit("--steps makes one wide picture per locale: choose them with --locales, e.g. --locales NY,CA")
            print("saved in", plots.steps(config, history, season, names, a.replay))
            return
        print("saved in", plots.pictures(config, history, season, names, a.replay, a.latest))
        return
    if a.cmd == "forecast":
        saturday = a.date or current_round(config, datetime.now(weekly.EASTERN))
        snap = history.snapshot(saturday, correction(config), deadline_day(config, saturday))
        if snap.weeks_to_reference > 1 and not a.allow_old_data:
            raise SystemExit(f"Newest data is for the week ending {snap.admissions.index[-1].date()}, but last week's is "
                             "needed. It normally appears on Wednesday: run 'update' again, or use --allow-old-data.")
        if len(snap.er) == 0 or snap.er.index[-1] != snap.admissions.index[-1]:
            print("WARNING: ER visit data does not cover the latest admissions week")
        path = ROOT / "forecasts" / file_name(config, snap.reference_date.date())
        path.parent.mkdir(exist_ok=True)
        with record.keep(path.parent, path.parent / "records", ROOT / "data", config):
            build(config, snap).to_csv(path, index=False)
        print("wrote", path)
        return
    names = a.locales.split(",") if a.locales else list(CODES)
    if set(names) - set(CODES):
        raise SystemExit(f"Unknown locales: {sorted(set(names) - set(CODES))}")
    if a.recipes:
        if set(a.recipes.split(",")) - set(config["recipes"]):
            raise SystemExit(f"Unknown recipe. Available: {sorted(config['recipes'])}")
        runs = {r: {n: build_model(config, r) for n in names} for r in a.recipes.split(",")}
    else:
        chosen = locale_models(config)
        runs = {"locales.toml": {n: chosen[n] for n in names if n in chosen}}
    tables = {}
    for label, models in runs.items():
        t = backtest.summary(backtest.run({CODES[n]: m for n, m in models.items()}, history, correction=correction(config)))
        tables[label] = t.rename(index={v: k for k, v in CODES.items()}).loc[list(models)]
    result = pd.concat(tables, names=["recipe"]).swaplevel() if len(tables) > 1 else tables[label]
    result = result.sort_index(level=0, sort_remaining=False) if len(tables) > 1 else result
    print("Error relative to the CDC baseline (below 1 is better), by season start year\n" + result.round(3).to_string())


if __name__ == "__main__":
    main()
