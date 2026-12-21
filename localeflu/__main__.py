"""python -m localeflu update | forecast [--date YYYY-MM-DD] | backtest [--locales NY,CA --recipe NAME]"""
import argparse
from datetime import date, timedelta

from . import backtest, data
from .locales import CODES
from .submission import ROOT, build, load_config, locale_models


def main():
    p = argparse.ArgumentParser(prog="localeflu")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the latest data from the CDC hub")
    f = sub.add_parser("forecast", help="write this week's submission file")
    f.add_argument("--date", help="reference date, a Saturday (default: the coming one)")
    f.add_argument("--allow-old-data", action="store_true", help="forecast even if last week's numbers are not out yet")
    b = sub.add_parser("backtest", help="score the models on past seasons against the CDC baseline")
    b.add_argument("--locales", help="comma-separated codes, or 'all' (default: those in locales.toml)")
    b.add_argument("--recipe", help="use this recipe for every locale")
    a = p.parse_args()
    if a.cmd == "update":
        print("saved", data.update())
        return
    config, history = load_config(), data.History.load()
    if a.cmd == "forecast":
        today = date.today()
        snap = history.snapshot(a.date or today + timedelta(days=(5 - today.weekday()) % 7))
        if snap.weeks_to_reference > 1 and not a.allow_old_data:
            raise SystemExit(f"Newest data is for the week ending {snap.admissions.index[-1].date()}, but last week's is "
                             "needed. It normally appears on Wednesday: run 'update' again, or use --allow-old-data.")
        if len(snap.er) == 0 or snap.er.index[-1] != snap.admissions.index[-1]:
            print("WARNING: ER visit data does not cover the latest admissions week")
        table, s = build(config, snap), config["submission"]
        path = ROOT / "forecasts" / f"{snap.reference_date.date()}-{s['team']}-{s['model']}.csv"
        path.parent.mkdir(exist_ok=True)
        table.to_csv(path, index=False)
        print("wrote", path)
        return
    if a.locales or a.recipe:
        names = list(CODES) if a.locales == "all" else a.locales.split(",") if a.locales else list(config["locales"])
        config["locales"] = {n: a.recipe or config["locales"].get(n, "admissions_er") for n in names}
    r = backtest.run({CODES[k]: m for k, m in locale_models(config).items()}, history)
    t = backtest.summary(r).rename(index={v: k for k, v in CODES.items()})
    print("Error relative to the CDC baseline (below 1 is better), by season start year\n" + t.round(3).to_string())


if __name__ == "__main__":
    main()
