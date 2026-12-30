import io
import urllib.error
from datetime import datetime
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from localeflu import data, er_revisions, hospitals, hub_pr, weekly
from localeflu.clues import CLUES, Context
from localeflu.data import ADMISSIONS, ER, History, Snapshot
from localeflu import weather
from localeflu.corrections import NewestWeek
from localeflu.locales import CODES
from localeflu.models import MODELS, trees
from localeflu.models.average import Average
from localeflu.models.state_sum import StateSum
from localeflu.models.ridge_growth import ridge, weighted_quantiles
from localeflu.scoring import LEVELS, QUICK_LEVELS, fill_levels, wis
from localeflu.submission import build, build_model, for_target, hub_models, load_config, locale_models

REF = pd.Timestamp("2026-01-10")


def fake_history(after=1.0):
    """Two years of made-up data, released weekly. `after` scales everything released past the test deadline."""
    weeks, rows = pd.date_range("2023-10-07", periods=130, freq="7D"), []
    wave = 200 + 180 * np.cos(2 * np.pi * (np.arange(130) - 14) / 52) + np.random.default_rng(0).normal(0, 8, 130)
    for i in range(110, 130):
        as_of = weeks[i] + pd.Timedelta(days=4)
        k = after if as_of > REF - pd.Timedelta(days=3) else 1.0
        for loc, size in (("36", 1), ("US", 20)):
            rows.append(pd.DataFrame({"as_of": as_of, "target": ADMISSIONS, "target_end_date": weeks[:i + 1], "location": loc, "observation": wave[:i + 1] * size * k}))
            rows.append(pd.DataFrame({"as_of": as_of, "target": ER, "target_end_date": weeks[:i + 1], "location": loc, "observation": wave[:i + 1] / 1e4 * k}))
    return History(pd.concat(rows))


def test_one_clue_ridge_matches_hand_calculation():
    x, y = np.array([10., 20, -10]), np.array([6., 9, -4])
    X = np.c_[np.zeros(3), x]
    assert ridge(X, y, np.ones(3), 0.0)[1] == pytest.approx(280 / 600)
    assert ridge(X, y, np.ones(3), 100.0)[1] == pytest.approx(280 / 700)


def test_wis_of_exact_forecast_is_zero_and_of_single_number_is_the_error():
    assert wis(np.full(23, 900.), 900.) == 0
    assert wis(np.full(23, 900.), 1000.) == pytest.approx(100)


def test_quantiles_of_even_weights():
    assert weighted_quantiles(np.arange(101.), np.ones(101), np.array([.5]))[0] == pytest.approx(50)


def test_snapshot_uses_only_what_was_known():
    s = fake_history().snapshot(REF)
    assert s.admissions.index[-1] == REF - pd.Timedelta(days=7) and s.weeks_to_reference == 1 and s.er_as_published
    with pytest.raises(ValueError):
        fake_history().snapshot("2026-01-09")


@pytest.mark.parametrize("recipe", load_config()["recipes"])
def test_later_data_cannot_change_a_forecast(recipe):
    m = build_model(load_config(), recipe)
    if recipe in ("network", "er_network"):
        pytest.importorskip("torch")
    for x in [m, *getattr(m, "models", [])]:
        if isinstance(x, StateSum):
            x.min_states = 1   # the made-up data has one state
    location = "US" if recipe in ("us_blend", "states_added_up") else "36"   # these are for the US total only
    def forecast(after):
        h = fake_history(after)
        h.other = other_epidemics()
        return m.forecast(h.snapshot(REF), location)
    a, b = forecast(1.0), forecast(5.0)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", CLUES)
def test_clue_growth_values_do_not_look_ahead(name):
    """Dropping the newest week must not change earlier rows, apart from a constant shift in 'level' clues."""
    c = Context.build(fake_history().snapshot(REF), "36")
    d = Context(c.weeks[:-1], c.admissions[:-1], c.national[:-1], c.er[:-1])
    for full, short in zip(CLUES[name](c), CLUES[name](d), strict=True):
        diff = (full[:-1] - short)[2:]
        assert np.ptp(diff) < 1e-9


def many_states():
    """The made-up data, plus two states with their own ups and downs."""
    s, rng = fake_history().snapshot(REF), np.random.default_rng(1)
    for loc in ("50", "05"):
        s.admissions[loc] = s.admissions["36"] * np.exp(rng.normal(0, .2, len(s.admissions)))
        s.er[loc] = s.er["36"] * np.exp(rng.normal(0, .2, len(s.er)))
    return s


def test_pull_moves_a_state_between_its_own_and_the_shared_weights():
    s, c = many_states(), load_config()
    model = lambda pull: build_model(c, {"recipe": "shared_start", "pull": pull})
    own, shared = build_model(c, "admissions_er"), model(300.0).shared_weights(s, 1)
    weights = lambda m: m.fit(*m.past_weeks(*m.inputs(s, "50"), 1), s, 1)[1:]
    distance = [np.linalg.norm(weights(model(p)) - shared) for p in (1.0, 30.0, 1000.0, 1e9)]
    assert distance == sorted(distance, reverse=True) and distance[-1] < 1e-6
    assert np.allclose(weights(model(1e-9)), weights(build_model(c, {"recipe": "admissions_er", "penalty": 1e-9})), atol=1e-4)
    assert own.forecast(s, "50").shape == (4, 23)


def test_shared_weights_use_every_state_but_not_the_us_total():
    s, t, u = many_states(), many_states(), many_states()
    t.admissions["05"] = t.admissions["05"].to_numpy()[::-1]
    u.er["US"] = u.er["US"].to_numpy()[::-1]   # the US total's own ER visits
    m = build_model(load_config(), "shared_start")
    a, b, c = (m.shared_weights(x, 1) for x in (s, t, u))
    assert not np.allclose(a, b) and np.array_equal(a, c)


def test_average_is_halfway_between_its_two_recipes():
    s, c = many_states(), load_config()
    a, b, both = (build_model(c, r).forecast(s, "50") for r in ("shared_start", "trees", "half_and_half"))
    assert np.allclose(both, (a + b) / 2) and not np.allclose(a, b)


def test_trees_measure_past_misses_on_weeks_they_did_not_see(monkeypatch):
    s, checked = fake_history().snapshot(REF), []
    for i in range(8):   # enough weeks in total for the trees to be used
        s.admissions[f"{20 + i}"] = s.admissions["36"] * np.exp(np.random.default_rng(i).normal(0, .2, len(s.admissions)))

    class FakeTrees:
        def __init__(self, seen):
            self.seen = seen

        def predict(self, X):
            checked.append(len(X))
            assert not self.seen & {x.tobytes() for x in X}
            return np.zeros(len(X))

    monkeypatch.setattr(trees.lgb, "Dataset", lambda X, y, weight: {x.tobytes() for x in X})
    monkeypatch.setattr(trees.lgb, "train", lambda settings, seen, rounds: FakeTrees(seen))
    past = build_model(load_config(), "trees").train(s, 1)[1]
    assert len(checked) == 3 and sum(checked) == sum(len(p) for p in past.values())


def revision_data(states, noise=.02):
    """Six months of made-up first releases. 'own' maps a location to its typical revision; others revise by 5%."""
    weeks = pd.date_range("2025-01-04", periods=30, freq="7D")
    rng = np.random.default_rng(0)
    final = pd.DataFrame(np.exp(rng.normal(5, .3, (30, len(states)))), index=weeks, columns=list(states))
    first = np.expm1(np.log1p(final) - pd.Series(states) - rng.normal(0, noise, final.shape))
    return first, pd.DataFrame(weeks.values[:, None].repeat(len(states), 1), index=weeks, columns=list(states)), final


def test_correction_uses_a_state_s_own_revision_only_when_it_is_clear():
    states = {**{f"{i:02d}": .05 for i in range(10, 22)}, "05": .30, "US": .05}
    first, released, now = revision_data(states, noise=.1)
    t = NewestWeek(cutoff=3.0).table(first, released, now, now.index[-1])
    assert t.loc["05", "source"] == "own" and t.loc["05", "revision"] == pytest.approx(.30, abs=.06)
    assert (t.drop(["05", "US"])["source"] == "all states").all()
    assert t.loc["10", "revision"] == pytest.approx(t.loc["11", "revision"])
    few = NewestWeek(cutoff=3.0, min_weeks=100).table(first, released, now, now.index[-1])
    assert (few["source"] == "all states").all()


def test_correction_ignores_releases_after_the_deadline_and_raises_only_the_newest_week():
    first, released, now = revision_data({"01": .1, "02": .1})
    late = released.copy()
    late.iloc[:-8] = now.index[-1] + pd.Timedelta(days=1)
    m = NewestWeek()
    assert m.table(first, late, now, now.index[-1])["weeks"].max() < m.table(first, released, now, now.index[-1])["weeks"].max()
    out = m.apply(now, m.table(first, released, now, now.index[-1]))
    assert out.iloc[:-1].equals(now.iloc[:-1]) and (out.iloc[-1] > now.iloc[-1]).all()


def test_history_finds_each_week_s_first_release():
    h = fake_history(1.0)
    first, released = h.first_releases()
    week = pd.Timestamp("2025-12-06")
    assert released.loc[week, "36"] == week + pd.Timedelta(days=4)
    assert first.loc[week, "36"] == h.admissions[week + pd.Timedelta(days=4)].loc[week, "36"]
    s = h.snapshot(REF, NewestWeek())
    assert s.revisions is not None and h.snapshot(REF).revisions is None


def test_submission_format():
    only_ny = {**load_config(), "locales": {k: False for k in CODES if k != "NY"}}
    t = build(only_ny, fake_history().snapshot(REF))
    assert len(t) == 2 * 4 * 23 + 4 * 5 and set(t["location"]) == {"36"} and set(t["horizon"]) == {0, 1, 2, 3}
    assert (pd.to_datetime(t["target_end_date"]) - REF).dt.days.eq(7 * t["horizon"]).all()
    a, e = t[t["target"] == ADMISSIONS], t[t["target"] == ER]
    assert len(a) == len(e) == 4 * 23
    assert all(isinstance(v, (int, np.integer)) for v in a["value"])                 # whole numbers for admissions
    v = e["value"].to_numpy(dtype=float).reshape(4, 23)
    assert ((v >= 0) & (v <= 1)).all() and (np.diff(v, axis=1) >= 0).all()           # shares, in increasing order
    assert build({**only_ny, "submission": {**only_ny["submission"], "er_visits": False, "rate_change": False}}, fake_history().snapshot(REF))["target"].eq(ADMISSIONS).all()


def test_er_forecast_does_not_change_admissions_and_skips_places_without_er():
    c = load_config()
    only_ny = {**c, "locales": {k: False for k in CODES if k != "NY"}, "submission": {**c["submission"], "rate_change": False}}
    with_er, without = build(only_ny, fake_history().snapshot(REF), er=True), build(only_ny, fake_history().snapshot(REF), er=False)
    assert with_er[with_er["target"] == ADMISSIONS].reset_index(drop=True).equals(without)
    snap = fake_history().snapshot(REF)
    snap.er.loc[snap.er.index[-1], "36"] = np.nan                                     # no ER share for the latest week
    t = build(only_ny, snap, er=True)
    assert set(t["target"]) == {ADMISSIONS}


def test_er_target_forecasts_the_er_share_near_its_latest_value():
    snap = fake_history().snapshot(REF)
    m = build_model(load_config(), "admissions_er")
    from localeflu.submission import for_target
    q = for_target(m, "er").forecast(snap, "36")
    assert 0.3 < q[0, 11] / snap.er["36"].iloc[-1] < 3


def test_config_is_valid_and_errors_are_clear():
    assert len(CODES) == 53 and len(LEVELS) == 23
    c = load_config()
    assert set(locale_models({**c, "locales": {}})) == set(CODES)
    c["locales"] = {"PA": "admissions_only", "PR": False}
    m = locale_models(c)
    assert "PR" not in m and len(m) == 52 and "er_growth" not in m["PA"].clues
    assert [type(x).__name__ for x in m["NY"].models] == ["RidgeGrowth", "SharedStart", "TreeGrowth", "QuantileTrees", "Flat", "Network"]
    assert abs(sum(m["NY"].weights) - 1) < 1e-9
    hm = hub_models(load_config())   # main model, then the variants, each with its own name and recipes
    assert [x["submission"]["model"] for x in hm] == ["halfhalf", "qhalf", "hh_orig"]
    assert [type(x).__name__ for x in locale_models(hm[2])["TX"].models] == ["SharedStart", "TreeGrowth"]
    assert not any(x["submission"]["er_visits"] for x in hm[1:]) and "er" not in hm[1]
    for r in c["recipes"].values():
        assert r["model"] in MODELS and set(r.get("clues", [])) <= set(CLUES) and set(r.get("average_of", [])) <= set(c["recipes"])
    assert build_model(c, {"recipe": "admissions_er", "penalty": 2.0}).penalty == 2.0
    with pytest.raises(ValueError, match="Unknown clues"):
        build_model(c, {"recipe": "admissions_er", "clues": ["typo"]})


def test_download_retries_temporary_errors_but_not_missing_files(monkeypatch):
    replies = [503, 503, b"ok", 404]

    def fake(url, timeout):
        x = replies.pop(0)
        if isinstance(x, int):
            raise urllib.error.HTTPError(url, x, "", {}, None)
        return io.BytesIO(x)

    monkeypatch.setattr(data.urllib.request, "urlopen", fake)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    assert data.fetch("x") == b"ok"
    assert data.fetch("x") is None and not replies


def test_weekly_job_waits_saves_once_and_raises_alarms(tmp_path):
    config = {**load_config(), "locales": {k: False for k in CODES if k != "NY"}, "er": {"default": "trees"}}
    config["recipes"] = {**config["recipes"], "trees": {**config["recipes"]["trees"], "weather": False},
                         "qtrees": {**config["recipes"]["qtrees"], "weather": False},
                         "blend": {"model": "average", "average_of": ["trees", "qtrees", "flat"]}}   # made-up data has none
    full = fake_history()
    # what the hub looked like before Wednesday January 7's release
    before = History.__new__(History)
    before.admissions = {a: x for a, x in full.admissions.items() if a < pd.Timestamp("2026-01-07")}
    before.er = {a: x for a, x in full.er.items() if a < pd.Timestamp("2026-01-07")}
    before.weather = None
    at = lambda day, hour: datetime(2026, 1, day, hour, 30, tzinfo=weekly.EASTERN)
    go = lambda h, now: weekly.run(config, h, now, tmp_path)
    assert go(before, at(7, 14)) == 0 and not list(tmp_path.iterdir())   # afternoon: keep waiting
    assert go(before, at(7, 21)) == 1 and not list(tmp_path.iterdir())   # evening: raise the alarm
    assert go(full, at(7, 23)) == 1 and not list(tmp_path.iterdir())     # after the deadline: never save
    assert go(full, at(7, 22)) == 0
    saved, = tmp_path.iterdir()
    assert saved.name.startswith("2026-01-10-")
    text = saved.read_bytes()
    assert go(fake_history(5.0), at(7, 22)) == 0 and saved.read_bytes() == text   # never changed afterwards


def test_moved_deadline_waits_for_monday_s_er_visits_and_still_forecasts_that_week(tmp_path):
    from datetime import date
    from localeflu import hub_pr
    from localeflu.submission import current_round
    config = {**load_config(), "locales": {k: False for k in CODES if k != "NY"}, "deadlines": {"2026-01-10": date(2026, 1, 12)}, "er": {"default": "trees"}}
    config["recipes"] = {**config["recipes"], "trees": {**config["recipes"]["trees"], "weather": False},
                         "qtrees": {**config["recipes"]["qtrees"], "weather": False},
                         "blend": {"model": "average", "average_of": ["trees", "qtrees", "flat"]}}
    h = fake_history()
    late_er = h.er.pop(pd.Timestamp("2026-01-07"))   # admissions out Wednesday, ER visits only on Monday
    at = lambda day, hour: datetime(2026, 1, day, hour, 30, tzinfo=weekly.EASTERN)
    assert current_round(config, at(11, 12)) == date(2026, 1, 10) and current_round(config, at(13, 9)) == date(2026, 1, 17)
    assert current_round({}, at(11, 12)) == date(2026, 1, 17)   # without the move, Sunday already belongs to the next week
    go = lambda now: weekly.run(config, h, now, tmp_path)
    assert go(at(7, 21)) == 0 and not list(tmp_path.iterdir())   # Wednesday evening: no alarm, the deadline is Monday
    h.er[pd.Timestamp("2026-01-12")] = late_er
    assert go(at(12, 15)) == 0
    saved, = tmp_path.iterdir()
    assert saved.name.startswith("2026-01-10-")
    gh = FakeGitHub()
    hub_pr.submit(config, gh, at(12, 16), folder=tmp_path)
    assert [p["title"] for p in gh.prs] == ["kawrydav-halfhalf 2026-01-10"]
    assert hub_pr.submit(config, FakeGitHub(), at(12, 23), folder=tmp_path) == 0   # 11:30 PM Monday: too late


def fake_weather(snap, missing_last=False):
    days = pd.date_range(snap.admissions.index[0] - pd.Timedelta(days=7), snap.admissions.index[-1], freq="D")
    rng = np.random.default_rng(2)
    daily = pd.concat(pd.DataFrame({"date": days, "location": loc, "T2M": rng.normal(10, 8, len(days)), "QV2M": rng.gamma(4, 1.5, len(days))})
                      for loc in snap.admissions.columns if loc != "US")
    if missing_last:
        daily.loc[daily["date"] == days[-1], ["T2M", "QV2M"]] = np.nan
    t = weather.normals()
    return weather.weekly(daily) | {"normals": {k: pd.concat([v] + [v[["50"]].rename(columns={"50": c}) for c in ("36", "05") if c not in v], axis=1) for k, v in t.items()}}


def test_trees_use_weather_when_present_and_fall_back_without_it():
    s, c = many_states(), load_config()
    with_w, without = build_model(c, "trees"), build_model(c, {"recipe": "trees", "weather": False})
    assert np.allclose(with_w.forecast(s, "50"), without.forecast(s, "50"))   # no weather at all
    s.weather = fake_weather(s)
    assert with_w.weather_ready(s, "50") and not np.allclose(with_w.forecast(s, "50"), without.forecast(s, "50"))
    s2 = many_states()
    s2.weather = fake_weather(s2, missing_last=True)
    assert not with_w.weather_ready(s2, "50") and np.allclose(with_w.forecast(s2, "50"), without.forecast(s2, "50"))


def test_coming_week_humidity_comes_from_the_forecast_and_is_left_out_without_it():
    s, c = many_states(), load_config()
    ahead = build_model(c, "trees")
    plain = build_model(c, {"recipe": "trees", "humidity_ahead": False})
    s.weather = fake_weather(s)   # weather only to the newest week: nothing for the coming one
    assert ahead.weather_level(s, "50") == 1 and np.allclose(ahead.forecast(s, "50"), plain.forecast(s, "50"))
    s2 = many_states()
    last = s2.admissions.index[-1]
    days = pd.date_range(s2.admissions.index[0] - pd.Timedelta(days=7), last, freq="D")
    rng = np.random.default_rng(2)
    daily = pd.concat(pd.DataFrame({"date": days, "location": loc, "T2M": rng.normal(10, 8, len(days)), "QV2M": rng.gamma(4, 1.5, len(days))})
                      for loc in s2.admissions.columns if loc != "US")
    coming = pd.date_range(last + pd.Timedelta(days=1), periods=7, freq="D")
    forecast = pd.concat(pd.DataFrame({"date": days[-3:].append(coming), "location": loc, "QV2M": 99.0})
                         for loc in s2.admissions.columns if loc != "US")
    w = weather.weekly(daily, forecast)
    assert w["QV2M_ahead"]["50"].loc[last] == w["QV2M"]["50"].loc[last]   # NASA's days are kept
    assert w["QV2M_ahead"]["50"].loc[coming[-1]] == 99.0                  # the forecast fills the days after
    s2.weather = w | {"normals": fake_weather(s2)["normals"]}
    assert ahead.weather_level(s2, "50") == 2 and plain.weather_level(s2, "50") == 1
    assert not np.allclose(ahead.forecast(s2, "50"), plain.forecast(s2, "50"))


def test_weather_clues_use_only_the_past_week_and_normals():
    s = many_states()
    s.weather = fake_weather(s)
    weeks = s.admissions.index[-10:]
    a = weather.clues(s.weather, "50", weeks, 2)
    later = {k: (v.copy() if k == "normals" else v.copy()) for k, v in s.weather.items()}
    for k in ("T2M", "QV2M"):
        later[k].loc[weeks[-3] + pd.Timedelta(days=1):, "50"] += 5
    b = weather.clues(later, "50", weeks, 2)
    assert np.allclose(a[:-2], b[:-2]) and not np.allclose(a[-1, :3], b[-1, :3]) and np.allclose(a[:, 3], b[:, 3])


def test_weekly_job_waits_for_er_visits_too():
    h = fake_history()
    h.er = {a: x.iloc[:-1] for a, x in h.er.items()}
    assert "ER visits" in weekly.not_ready(h.snapshot(REF))


class FakeGitHub:
    """Just enough of the GitHub API for hub_pr: refs, file contents and pull requests."""
    def __init__(self, upstream_meta=None):
        import base64
        self.b64 = base64
        self.files = {}   # (repo, branch, path) -> bytes
        self.refs = {("kawrydav/FluSight-forecast-hub", "main")}
        self.prs = []
        if upstream_meta is not None:
            self.files[("cdcepi/FluSight-forecast-hub", "main", "model-metadata/kawrydav-halfhalf.yml")] = upstream_meta
        self.calls = []

    restarted = ()

    def call(self, method, path, body=None):
        if method == "PATCH":
            name = path.split("/git/refs/heads/")[1]
            self.files, self.restarted = {k: v for k, v in self.files.items() if k[1] != name}, [*self.restarted, name]
            return 200, {}
        import re
        self.calls.append((method, path))
        if path.endswith("/merge-upstream"):
            return 200, {}
        m = re.match(r"/repos/([^/]+/[^/]+)/git/ref/heads/(.+)", path)
        if m:
            return (200, {"object": {"sha": "abc"}}) if (m[1], m[2]) in self.refs else (404, None)
        if path.endswith("/git/refs"):
            self.refs.add(("kawrydav/FluSight-forecast-hub", body["ref"].split("/", 2)[2]))
            return 201, {}
        m = re.match(r"/repos/([^/]+/[^/]+)/contents/([^?]+)(?:\?ref=(.+))?", path)
        if m and method == "GET":
            got = self.files.get((m[1], m[3], m[2]))
            return (200, {"content": self.b64.b64encode(got).decode(), "sha": hub_pr.version(got)}) if got is not None else (404, None)
        if m and method == "PUT":
            assert ("sha" in body) == ((m[1], body["branch"], m[2]) in self.files)
            self.files[(m[1], body["branch"], m[2])] = self.b64.b64decode(body["content"])
            return 201, {}
        if "/pulls?" in path:
            head = path.split("head=")[1].split("&")[0]
            return 200, [p for p in self.prs if p["head"] == head]
        if path.endswith("/pulls"):
            self.prs.append({"head": body["head"], "state": "open", "html_url": f"pr{len(self.prs)}", "title": body["title"]})
            return 201, self.prs[-1]
        raise AssertionError(path)


def test_hub_pull_request_is_opened_once_and_only_before_the_deadline(tmp_path):
    from datetime import datetime
    from localeflu import hub_pr
    from localeflu.weekly import EASTERN
    config = {"submission": {"team": "kawrydav", "model": "halfhalf", "fork": "kawrydav/FluSight-forecast-hub"}}
    gh = FakeGitHub()
    wednesday = datetime(2026, 12, 23, 15, tzinfo=EASTERN)
    assert hub_pr.submit(config, gh, wednesday, folder=tmp_path) == 0 and not gh.prs   # nothing saved yet
    (tmp_path / "2026-12-26-kawrydav-halfhalf.csv").write_bytes(b"a,b\n1,2\n")
    hub_pr.submit(config, gh, wednesday, folder=tmp_path)
    hub_pr.submit(config, gh, wednesday.replace(hour=16), folder=tmp_path)   # a later try changes nothing
    assert [p["title"] for p in gh.prs] == ["kawrydav-halfhalf 2026-12-26"]
    branch = ("kawrydav/FluSight-forecast-hub", "kawrydav-halfhalf-2026-12-26")
    assert gh.files[branch + ("model-output/kawrydav-halfhalf/2026-12-26-kawrydav-halfhalf.csv",)] == b"a,b\n1,2\n"
    assert branch + ("model-metadata/kawrydav-halfhalf.yml",) in gh.files   # sent along until the hub has it
    assert sum(m == "PUT" for m, _ in gh.calls) == 2
    late = FakeGitHub()
    hub_pr.submit(config, late, datetime(2026, 12, 23, 23, 5, tzinfo=EASTERN), folder=tmp_path)
    assert not late.prs


def test_hub_metadata_is_left_out_once_merged(tmp_path):
    from datetime import datetime
    from localeflu import hub_pr
    from localeflu.submission import ROOT
    from localeflu.weekly import EASTERN
    config = {"submission": {"team": "kawrydav", "model": "halfhalf", "fork": "kawrydav/FluSight-forecast-hub"}}
    gh = FakeGitHub(upstream_meta=(ROOT / "hub" / "kawrydav-halfhalf.yml").read_bytes())
    (tmp_path / "2026-12-26-kawrydav-halfhalf.csv").write_bytes(b"x")
    hub_pr.submit(config, gh, datetime(2026, 12, 23, 15, tzinfo=EASTERN), folder=tmp_path)
    assert [p for (r, b, p) in gh.files if r.startswith("kawrydav")] == ["model-output/kawrydav-halfhalf/2026-12-26-kawrydav-halfhalf.csv"]


def test_er_burden_adds_up_the_season_and_restarts_in_august():
    weeks = pd.date_range("2025-06-07", periods=20, freq="7D")
    share = np.full(20, 0.02); share[3] = np.nan                                     # 2% every week, one week missing
    c = Context(weeks, np.zeros(20), np.zeros(20), np.log(share + 1e-4))
    total = np.expm1(CLUES["er_burden"](c)[0])
    aug = int(np.argmax(weeks.month == 8))
    assert np.allclose(total[:aug], np.cumsum(np.nan_to_num(share[:aug] * 100)))     # running total of %, missing week counts 0
    assert np.isclose(total[aug], 2.0)                                               # restarts with the first August week


def test_filling_in_levels_keeps_the_trained_ones_and_the_order():
    q = np.array([[0., 1, 5, 6, 9, 30, 31], [2.] * 7])
    full = fill_levels(q)
    assert full.shape == (2, 23) and np.allclose(full[:, np.isin(LEVELS, QUICK_LEVELS)], q) and (np.diff(full, axis=1) >= -1e-12).all()
    z = np.array([NormalDist().inv_cdf(float(a)) for a in LEVELS])
    assert np.allclose(fill_levels(z[np.isin(LEVELS, QUICK_LEVELS)]), z)   # a normal distribution comes back exactly


def test_quick_quantile_trees_agree_with_the_full_ones_on_the_shared_middle(monkeypatch):
    monkeypatch.setattr(np, "sort", np.asarray)   # unsorted, the levels trained in both modes are the same models
    s = many_states()
    full, quick = (build_model(load_config(), {"recipe": "qtrees", "quick": k}).forecast(s, "36", (1,))[0] for k in (False, True))
    assert np.allclose(full[LEVELS == .5], quick[LEVELS == .5])


def test_nothing_submitted_uses_quick_mode():
    def parts(m):
        return [m] + [p for x in getattr(m, "models", []) for p in parts(x)]
    models = [p for m in [m for c in hub_models(load_config()) for m in locale_models(c).values()] for p in parts(m)]
    assert any(hasattr(p, "quick") for p in models) and not any(getattr(p, "quick", False) for p in models)


def test_newest_week_is_raised_by_the_share_of_hospitals_missing():
    weeks = pd.date_range("2025-10-04", periods=8, freq="7D")
    now = pd.DataFrame({"36": [100.] * 8, "06": [200.] * 8, "42": [50.] * 8, "39": [50.] * 8, "17": [100.] * 8, "US": [500.] * 8}, index=weeks)
    counts = pd.DataFrame({"week": weeks[-1], "location": ["36", "06", "42", "39", "17"], "admissions": [100, 200, 50, 50, 99],
                           "hospitals": [40, 110, 20, 0, 10], "usual": [80, 100, 20, 20, 20], "weeks_old": 0})
    f = hospitals.factors(counts, now.iloc[-1])
    assert f.to_dict() == {"36": 2., "06": 1., "42": 1.}      # never lowered; none reporting, or counts of another release: left out
    table = pd.DataFrame({"revision": np.log1p(110) - np.log1p(100), "source": "all states"}, index=now.columns)
    up = lambda c, t: c.apply(now, c.use_hospitals(now, t, f)).iloc[-1]
    on, off = NewestWeek(by_hospitals=True), NewestWeek()
    assert up(on, table)["36"] == pytest.approx(200) and up(on, table)["17"] == pytest.approx(110) and up(off, table)["36"] == pytest.approx(110)
    assert up(on, table)["US"] == up(off, table)["US"]        # counts for only 3 of 5 states: too few for the US total
    f["39"] = 1.
    final = up(on, table)
    assert final["US"] == pytest.approx(500 * final.drop("US").sum() / 500)
    assert (on.apply(now, table).iloc[:-1] == now.iloc[:-1]).all().all()
    assert on.use_hospitals(now, table, f, skip=["36"]).loc["36", "source"] == "all states"


def test_hospital_counts_come_from_the_newest_week_and_the_usual_ones_before():
    weeks = pd.date_range("2026-11-14", periods=6, freq="7D")
    raw = pd.DataFrame({"weekendingdate": weeks.strftime("%Y-%m-%dT00:00:00.000"), "jurisdiction": "NY", hospitals.ADMISSIONS: "7.0",
                        hospitals.HOSPITALS: ["80", "82", "84", "86", "10", "40"]})
    before, row = hospitals.summary(raw).to_dict("records")
    assert before["week"] == weeks[-2] and before["hospitals"] == 10 and before["usual"] == 83 and (before["weeks_old"], row["weeks_old"]) == (1, 0)
    assert {k: row[k] for k in ("week", "location", "admissions", "hospitals", "usual")} == {
        "week": weeks[-1], "location": "36", "admissions": 7.0, "hospitals": 40, "usual": 83.0}
    assert hospitals.factors(hospitals.summary(raw), pd.Series({"36": 7.}, name=weeks[-1])).to_dict() == {"36": 83 / 40}   # no beds known
    raw[hospitals.BEDS] = ["800", "820", "840", "860", "100", "750"]                                # the missing hospitals are small
    before, row = hospitals.summary(raw).to_dict("records")
    assert row["beds"] == 750 and row["usual_beds"] == 830
    assert hospitals.factors(hospitals.summary(raw), pd.Series({"36": 7.}, name=weeks[-1])).to_dict() == {"36": 830 / 750}


def test_second_week_is_raised_by_its_own_counts_and_nothing_else_changes():
    weeks = pd.date_range("2025-10-04", periods=8, freq="7D")
    now = pd.DataFrame({"36": [100.] * 8, "06": [300.] * 8, "US": [400.] * 8}, index=weeks)
    counts = pd.DataFrame({"week": weeks[-2], "location": ["36", "06"] * 2, "admissions": [100, 300] * 2, "hospitals": [40, 100, 80, 100],
                           "usual": [80, 100, 100, 100], "weeks_old": [0, 0, 1, 1]})
    f = hospitals.factors(counts, now.iloc[-2], weeks_old=1)
    out = NewestWeek(by_hospitals=True, second_week=True).raise_second_week(now, f)
    assert out.iloc[-2].to_dict() == {"36": 125., "06": 300., "US": 425.}     # its counts one week later, not those of its first release
    assert (out.drop(weeks[-2]) == now.drop(weeks[-2])).all().all() and NewestWeek(by_hospitals=True).raise_second_week(now, f) is now


def test_an_update_after_the_first_pull_request_was_merged_restarts_the_branch():
    gh = FakeGitHub()
    send = lambda content: hub_pr.send(gh, "kawrydav/FluSight-forecast-hub", "b", {"f.csv": content}, "t", "")
    assert send(b"1").startswith("opened")
    gh.prs[0]["state"] = "closed"                             # merged by the hub
    assert send(b"1").startswith("already sent") and not gh.restarted
    assert send(b"2").startswith("opened") and gh.restarted == ["b"] and len(gh.prs) == 2
    assert send(b"2").startswith("unchanged") and gh.restarted == ["b"]


def test_newest_er_shares_are_raised_by_their_past_revisions_known_at_the_deadline():
    weeks = pd.date_range("2025-06-07", periods=30, freq="7D")
    releases = {}
    for i in range(3, 30):   # each week is first published 20% (state 36) or 10% (the others) too low, a week later exactly right
        t = pd.DataFrame(0.01, index=weeks[:i + 1], columns=["36", "06", "42", "39", "US"])
        t.iloc[-1] = [0.01 / 1.2] + [0.01 / 1.1] * 4
        releases[weeks[i] + pd.Timedelta(days=4)] = t
    last = max(releases)
    out = er_revisions.corrected(releases, last, last)
    assert 0.0095 < out["36"].iloc[-1] < 0.0101 and out["US"].iloc[-1] == pytest.approx(0.01)
    assert np.allclose(out.iloc[:-1], releases[last].iloc[:-1])          # settled weeks are left alone
    early = weeks[7] + pd.Timedelta(days=4)                              # only 1 settled week known by then: no correction
    assert er_revisions.corrected(releases, early, early).equals(releases[early])
    assert er_revisions.releases_by_age(releases, 1)[weeks[5]][0] == weeks[6] + pd.Timedelta(days=4)


def test_the_er_correction_is_switched_on_and_uses_nothing_later():
    config = load_config()
    assert config["correction"]["er_visits"]
    a, b = (fake_history(k).snapshot(REF, NewestWeek(er_visits=True)).er for k in (1.0, 3.0))
    assert a.equals(b)


def test_er_shares_stay_within_the_hubs_limit():
    from localeflu.submission import er_values
    assert er_values(np.array([[0.1, 0.24, 0.2758]])).tolist() == [[0.1, 0.24, 0.25]]


def other_epidemics():
    weeks = pd.date_range("2024-11-09", periods=100, freq="7D")
    x = pd.DataFrame({k: 100 * s * (1.5 + np.sin(np.arange(100) / 8 + s)) for k, s in (("36", 1), ("06", 2), ("US", 10))}, index=weeks)
    old = pd.DataFrame({str(10 + i): 1.5 + np.sin(np.arange(120) / 8 + i) for i in range(25)}, index=pd.date_range("2015-10-10", periods=120, freq="7D"))
    return {("covid", "admissions"): x, ("covid", "er"): x / 1e5, ("rsv", "admissions"): x, ("rsv", "er"): x / 1e5, ("flu", "history"): old}


def test_network_forecasts_and_ignores_later_weeks_of_other_epidemics():
    pytest.importorskip("torch")
    network = MODELS["network"](["admissions_growth", "admissions_level", "season"], seeds=1, passes_all=1, passes_flu=1)
    def forecast(other):
        h = fake_history()
        h.other = other
        return network.forecast(h.snapshot(REF.date()), "36")
    a, b = other_epidemics(), other_epidemics()
    late = b["covid", "admissions"].index >= REF - pd.Timedelta(weeks=1)
    assert late.any()
    b["covid", "admissions"].loc[late] *= 50
    first = forecast(a)
    assert first.shape == (4, 23) and (np.diff(first, axis=1) >= 0).all() and (first >= 0).all()
    assert np.array_equal(first, forecast(a))
    assert first[:, 11] == pytest.approx(forecast(b)[:, 11], rel=0.02)


def test_average_goes_on_without_the_network():
    flat, network = MODELS["flat"](), MODELS["network"](["season"])
    snap = fake_history().snapshot(REF.date())   # no data on other epidemics
    assert np.allclose(MODELS["average"]([flat, network], [0.65, 0.35]).forecast(snap, "36"), flat.forecast(snap, "36"))
    assert "network warning" in snap.cache
    config = {**load_config(), "locales": {k: False for k in CODES if k != "NY"}}
    table = build(config, snap)
    assert len(table[table["target"] == ADMISSIONS]) == 92
    assert any("neural network was left out" in p for p in weekly.problems(config, snap, table))


def test_er_network_forecasts_shares_and_ignores_later_weeks_of_other_epidemics():
    pytest.importorskip("torch")
    network = MODELS["er_network"](["admissions_growth", "season", "er_growth"], seeds=1, passes_all=1, passes_flu=1)
    def forecast(other, location="36"):
        h = fake_history()
        h.other = other
        return network.forecast(h.snapshot(REF.date()), location)
    a, b = other_epidemics(), other_epidemics()
    b["covid", "er"].loc[b["covid", "er"].index >= REF - pd.Timedelta(weeks=1)] *= 50
    for location in ("36", "US"):
        q = forecast(a, location)
        assert q.shape == (4, 23) and (np.diff(q, axis=1) >= 0).all() and (q >= 0).all() and (q <= 1).all()
        assert 0.001 < q[0, 11] < 0.2
        assert q[:, 11] == pytest.approx(forecast(b, location)[:, 11], rel=0.05)
    with pytest.raises(ValueError):
        forecast(a, "06")   # no ER share


def test_er_forecasts_are_half_network_and_go_on_without_it(monkeypatch):
    config, snap = load_config(), fake_history().snapshot(REF.date())
    model = for_target(build_model(config, "er_blend_us"), "er")
    without = for_target(build_model(config, "admissions_er"), "er").forecast(snap, "US")
    assert np.allclose(model.forecast(snap, "US"), without) and "network warning" in snap.cache   # no data on other epidemics
    monkeypatch.setattr(MODELS["er_network"], "predict", lambda self, s: {"US": np.full((4, 23), np.log(0.1 + 1e-4))})
    assert np.allclose(model.forecast(snap, "US"), (without + 0.1) / 2)
    assert set(config["er"]["locales"]) == {"NY", "CA", "US"}


def test_a_record_of_how_a_forecast_was_made_is_kept(tmp_path, capsys):
    import json
    from localeflu import record
    made, old = tmp_path / "out" / "a" / "new.csv", tmp_path / "out" / "old.csv"
    made.parent.mkdir(parents=True)
    old.write_text("1")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "in.csv").write_text("x")
    try:
        with record.keep(tmp_path / "out", tmp_path / "records", tmp_path / "data", {"share": 0.5}):
            made.write_text("2")
            print(f"CHECK something in {record.ROOT}")
            raise SystemExit(1)   # the record is kept even then, and the job still ends this way
    except SystemExit as e:
        assert e.code == 1
    assert "CHECK something" in capsys.readouterr().out
    assert [f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*.json")] == ["records/a/new.json"]
    kept = json.loads((tmp_path / "records" / "a" / "new.json").read_text(encoding="utf-8"))
    assert kept["settings"] == {"share": 0.5} and kept["printed"] == ["CHECK something in ..."] and set(kept["inputs"]) == {"in.csv"}
    assert kept["forecast_fingerprint"] == record.fingerprint(made) and kept["software"]["numpy"] and kept["code"]["fingerprint"]


def test_trouble_with_the_record_does_not_stop_the_forecast(tmp_path, monkeypatch, capsys):
    from localeflu import record
    monkeypatch.setattr(record, "software", lambda: 1 / 0)
    with record.keep(tmp_path, tmp_path / "records", tmp_path / "none", {}):
        (tmp_path / "new.csv").write_text("2")
    assert (tmp_path / "new.csv").exists() and "CHECK: no record" in capsys.readouterr().out


def test_the_us_total_is_half_the_states_added_up(capsys):
    config = load_config()
    model = locale_models(config)["US"]
    own, added = model.models
    assert isinstance(added, StateSum) and model.weights is None and added.states == build_model(config, "blend")
    assert all(not hasattr(locale_models(c)["US"], "models") for c in hub_models(config)[1:])   # the other hub models keep the regression alone
    weeks = pd.date_range("2025-10-04", periods=5, freq="7D")
    codes = [c for c in CODES.values() if c != "US"]
    adm = pd.DataFrame({c: 10.0 for c in codes}, index=weeks).assign(US=1040.0)   # twice the states' sum of 520

    class Doubling:
        def __init__(self, fails=0):
            self.fails = codes[:fails]

        def forecast(self, snap, location, horizons):
            if location in self.fails:
                raise ValueError("no data")
            return snap.admissions[location].iloc[-1] * 2 * np.ones((len(horizons), 23))

    snap = Snapshot(weeks[-1] + pd.Timedelta(weeks=1), adm, adm * 0, True)
    assert len(codes) == 52
    for fails in (0, 3):   # a few missing states do not lower the total
        assert np.allclose(StateSum(Doubling(fails)).forecast(snap, "US", (0, 1)), 2080)
    with pytest.raises(ValueError):
        StateSum(Doubling()).forecast(snap, "36")

    class Own:
        def forecast(self, *a):
            return np.full((4, 23), 80.0)
    half = Average([Own(), StateSum(Doubling())])
    assert np.allclose(half.forecast(snap, "US"), 1080)
    without = Average([Own(), StateSum(Doubling(20))])   # too few states: the regression alone
    assert np.allclose(without.forecast(snap, "US"), 80) and "without the sum of the states" in capsys.readouterr().out and "states warning" in snap.cache


def test_a_failed_report_is_replaced_only_if_most_beds_are_missing():
    weeks = pd.date_range("2026-01-03", periods=6, freq="7D")
    now = pd.DataFrame({k: [100.0] * 6 for k in ("01", "36", "48", "06")}, weeks)
    now.loc[weeks[-1], ["01", "36", "48"]] = 6   # 48 stands for a state whose reporting is unknown
    now["06"] = 1000.0
    for k in ("12", "13", "17", "42"):
        now[k] = 200.0
    er = pd.DataFrame(0.05, weeks, now.columns)
    factor = pd.Series({"01": 20.0, "36": 1.2, "06": 20.0})
    rule = lambda **k: NewestWeek(**({"bad_below": .25} | k)).failures(now, er, factor).round(6).to_dict()
    assert rule() == {"01": 100.0}
    assert rule(bad_below=0) == {}
    er.loc[weeks[-1], "01"] = 0.02
    assert rule() == {}   # ER visits fell as well: the drop is real


def test_round_score():
    """A forecast that is right scores better than the baseline, one with too few places is left out, and unknown weeks are not scored."""
    from localeflu import score
    day, places = pd.Timestamp("2026-12-26"), ["01", "02", "04", "05"]
    truth = pd.DataFrame(100.0, index=[day - pd.Timedelta(weeks=1), day], columns=places)
    index = pd.MultiIndex.from_product([places, range(4)])
    table = lambda center: pd.DataFrame(center + np.linspace(-20, 20, len(score.LEVELS)) * np.ones((len(index), 1)), index=index, columns=score.LEVELS)
    got = score.relative({score.BASELINE: table(150), "good": table(100), "few": table(100).loc[["01"]]}, truth, day, places, np.log1p)
    assert list(got.index) == ["good", score.BASELINE] and got["good"] < 0.5 and got[score.BASELINE] == 1


def quantile_table():
    """A made-up forecast for one state and the US, both targets, as it is read from a saved file."""
    from localeflu import paths
    rows = []
    for target, center in ((paths.ADMISSIONS, 500.0), (paths.ER, 0.02)):
        for place in ("06", "US"):
            for h in range(4):
                q = paths.unlog(paths.log(center, target) + (0.1 + 0.05 * h) * paths.Z, target)
                rows += [("2027-01-02", target, h, place, str((pd.Timestamp("2027-01-02") + pd.Timedelta(weeks=h)).date()), "quantile", a, x)
                         for a, x in zip(paths.LEVELS, q)]
    return pd.DataFrame(rows, columns=["reference_date", "target", "horizon", "location", "target_end_date", "output_type", "output_type_id", "value"]).astype(str)


def test_paths_hold_the_forecast_and_the_links():
    """The 100 paths give back the forecast's quantiles, are linked as asked, can be drawn again exactly, and leave the forecast itself alone."""
    from localeflu import paths
    table = quantile_table()
    config = {"paths": {k: [0.9, 0.8, 0.7, 0.9, 0.8, 0.9] for k in ("adm_states", "adm_us", "er_states", "er_us")}}
    full = paths.add(config, table)
    paths.check(full)
    assert full.equals(paths.add(config, table)) and full.iloc[:len(table)].equals(table.astype(object))
    s = full[full["output_type"] == "sample"]
    assert len(s) == 2 * 2 * 4 * 100 and s["output_type_id"].nunique() == 2 * 2 * 100
    x = s[(s["target"] == paths.ADMISSIONS) & (s["location"] == "06")].pivot(index="output_type_id", columns="horizon", values="value").to_numpy(float)
    assert abs(np.quantile(x[:, 0], 0.025) - np.expm1(np.log1p(500) + 0.1 * paths.Z[1])) < 12
    r = np.corrcoef(np.log(x).T)
    assert r[0, 1] > 0.8 and r[0, 1] > r[0, 3] > 0.5
    assert len(paths.add({}, table)) == len(table)   # no [paths] section: nothing is added


def test_path_scores_prefer_the_right_paths():
    from localeflu import paths, score
    rng = np.random.default_rng(0)
    q = paths.unlog(paths.log(500.0, paths.ADMISSIONS) + 0.2 * np.tile(paths.Z, (4, 1)), paths.ADMISSIONS)
    linked, loose = (np.mean([list(paths.scores(paths.draw(q, paths.table(six), paths.ADMISSIONS, rng), y, paths.ADMISSIONS).values())
                              for y in paths.draw(q, paths.table([0.9] * 6), paths.ADMISSIONS, np.random.default_rng(1))[::4]], axis=0) for six in ([0.9] * 6, [0.0] * 6))
    assert (linked < loose).all()
    assert abs(paths.crps(np.array([1.0, 3.0]), 2.0) - 0.5) < 1e-12 and abs(paths.energy(np.array([[1.0], [3.0]]), np.array([2.0])) - 0.5) < 1e-12
    day = pd.Timestamp("2027-01-02")
    truth = pd.DataFrame(500.0, index=pd.date_range(day, periods=4, freq="7D"), columns=["06"])
    good = paths.draw(q, paths.table([0.9] * 6), paths.ADMISSIONS, rng)
    got = score.path_scores({"us": {"06": good}, "far": {"06": good * 3}}, "us", truth, day, 4, ["06"], paths.ADMISSIONS)
    assert (got.loc["us"] == 1).all() and got.loc["far", "whole path"] > 3


def test_forecast_is_sent_without_paths_if_they_fail(capsys):
    content = quantile_table().to_csv(index=False).encode()
    config = {"paths": {"adm_states": [0.5] * 6}}
    assert b",sample," in hub_pr.with_paths(config, content) and hub_pr.with_paths({}, content) == content
    assert hub_pr.with_paths({"paths": {"adm_states": [2.0] * 6}}, content) == content and "WARNING" in capsys.readouterr().out
    assert hub_pr.version(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"   # as git names it


def test_only_the_main_model_sends_paths():
    main, *others = hub_models({**load_config(), "paths": {"adm_states": [0.5] * 6}})
    assert "paths" in main and others and not any("paths" in c for c in others)


def test_er_paths_stay_below_the_hub_limit():
    from localeflu import paths
    assert paths.values(np.linspace(0.1, 0.25, 23), ER).max() == 0.25


def test_rate_change_categories_follow_the_hub_limits():
    from localeflu.rates import PEOPLE, category, chances
    assert len(PEOPLE) == len(CODES) and PEOPLE["12"] == 23372215 and PEOPLE["US"] == 340110988
    # Florida, first week: stable below 0.3 per 100,000 (70.1 people), large from 1.7 (397.3)
    assert category([-398, -397, -71, -70, 0, 70, 71, 397, 398], "12", 0).tolist() == [0, 1, 1, 2, 2, 2, 3, 3, 4]
    assert category([9, 10, -9, -10, 30], "56", 0).tolist() == [2, 4, 2, 0, 4]   # Wyoming: fewer than 10 admissions is always stable
    assert category([163, 164, 934, 935], "12", 2).tolist() == [2, 3, 3, 4]
    p = chances(np.linspace(1000, 3000, 23), 1000, "12", 0)
    assert abs(p.sum() - 1) < 1e-9 and p[:2].sum() < 0.02 and p[4] > 0.7
    assert chances(np.full(23, 500.0), 500, "12", 3).tolist() == [0, 0, 1, 0, 0]


def test_rate_change_is_added_for_the_main_model_only(monkeypatch):
    from localeflu import rates, submission
    day = pd.Timestamp("2027-01-02")
    weeks = pd.date_range(end=day - pd.Timedelta(weeks=1), periods=3, freq="7D")
    snap = Snapshot(day, pd.DataFrame(500.0, index=weeks, columns=["12"]), pd.DataFrame(), True)

    class Fixed:
        def forecast(self, snap, location, horizons):
            return np.tile(np.linspace(400, 900, 23), (len(horizons), 1))
    monkeypatch.setattr(submission, "locale_models", lambda config: {"FL": Fixed()})
    plain, full = (build({"submission": {"rate_change": on}}, snap) for on in (False, True))
    extra = full[full["target"] == rates.RATE]
    assert len(full) == len(plain) + 4 * 5 and full.iloc[:len(plain)].astype(str).equals(plain.astype(str))
    assert set(extra["output_type"]) == {"pmf"} and (extra.groupby("horizon")["value"].sum().astype(float) - 1).abs().max() < 1e-9
    monkeypatch.setattr(rates, "rows", lambda *a: 1 / 0)   # a failure leaves the rest as it is
    assert len(build({"submission": {"rate_change": True}}, snap)) == len(plain)
    main, *others = hub_models(load_config())
    assert main["submission"]["rate_change"] and not any(c["submission"]["rate_change"] for c in others)
