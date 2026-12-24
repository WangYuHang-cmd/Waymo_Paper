"""womdcut.streets: segments with coordinates of their own, cut from one made-up town whose lanes keep their shape."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_like_for_like import run, world

from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut import streets, synth
from womdcut.proto_io import parse_scenario


@pytest.fixture(scope="module")
def town() -> np.ndarray:
    """[lanes, 3] of a strip of 3 km x 200 m: one lane every 10 m, each with a shape of its own but for every tenth, which looks like many others."""
    rng = np.random.default_rng(5)
    n = 300
    code = np.arange(1, n + 1) * 7919
    code[::10] = 1
    return np.column_stack([code, np.arange(n) * 1000 + rng.integers(-200, 200, n), rng.integers(0, 20_000, n)]).astype(np.int64)


def view(town: np.ndarray, at_m: float, move: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """The lanes within 100 m of a place, in coordinates of the segment's own; starts are known to about a centimetre."""
    seen = town[np.abs(town[:, 1] - at_m * 100) <= 10_000].copy()
    seen[:, 1:] -= np.array(move)
    seen[:, 1:] += rng.integers(-1, 2, (len(seen), 2))
    return seen


def test_segments_of_one_town_come_into_one_frame_and_lie_where_they_were(town):
    rng = np.random.default_rng(1)
    at = {u: float(x) for u, x in enumerate(np.arange(100, 2900, 60))}                    # neighbours show 14 lanes both do, the others none
    move = {u: tuple(int(v) for v in rng.integers(-500_000, 500_000, 2)) for u in at}
    other = town.copy()
    other[:, 0] += 10 ** 9                                                                # a town of other shapes, one of them the common one
    other[::10, 0] = 1
    lanes = {u: view(town, x, move[u], rng) for u, x in at.items()} | {100 + u: view(other, x, (5, 7), rng) for u, x in at.items() if u < 5} | {999: np.zeros((0, 3), np.int64)}
    for seed in (1, 2, 3):                                                                # the order in which they come does not matter
        found = streets.common_frames(lanes, seed)
        assert set(found) == set(lanes)
        assert len({found[u][0] for u in at}) == 1 and len({found[100 + u][0] for u in range(5)}) == 1
        assert len({found[0][0], found[100][0], found[999][0]}) == 3
        # the shift found less the true one is the same for all: they lie as they did in the town
        off = np.array([[found[u][1] - move[u][0], found[u][2] - move[u][1]] for u in at])
        assert np.abs(off - np.median(off, axis=0)).max() <= 5


def test_too_few_shapes_in_common_are_no_street(town):
    rng = np.random.default_rng(2)
    few = town[(town[:, 0] != 1)][:streets.LEAST - 1]                                     # one shape less than it takes
    lanes = {1: few, 2: few - np.array([0, 300, 400]), 3: np.repeat(few[:1], 9, axis=0) - np.array([0, 5, 5])}
    assert len({f for f, _, _ in streets.common_frames(lanes).values()}) == 3
    lanes = {1: view(town, 500, (0, 0), rng), 2: view(town, 500, (40, -90), rng)}
    assert len({f for f, _, _ in streets.common_frames(lanes).values()}) == 1


def test_a_stretch_is_a_square_of_one_frame_in_one_direction():
    d = pd.DataFrame({"uid": [1, 2, 3, 4, 5], "frame": [0, 0, 0, 0, 1], "x_m": [10.0, 240.0, 260.0, 20.0, 10.0], "y_m": 5.0, "heading": [0.1, -0.2, 0.0, 3.1, 0.1]})
    s = streets.stretches(d, 250.0)
    assert s[1] == s[2] and len({s[1], s[3], s[4], s[5]}) == 4


def test_lanes_keep_their_shape_when_the_coordinates_move():
    s = parse_scenario(synth.scene_cutin_curve()[0].SerializeToString(), "synthetic", 0, 0)
    here, there = streets.lanes_of(s), streets.lanes_of(dataclasses.replace(s, origin=s.origin + np.array([1234.0, -567.0, 0.0])))
    assert len(here) >= 3 and np.array_equal(here[:, 0], there[:, 0]) and len(np.unique(here[:, 0])) > 1
    assert np.array_equal(there[:, 1:] - here[:, 1:], np.tile([123_400, -56_700], (len(here), 1)))
    x, y, heading = streets.place_of(s)
    middle = np.flatnonzero(s.valid[s.sdc_track_index])
    assert np.allclose([x, y], s.global_xy(s.sdc_track_index)[middle[len(middle) // 2]] * 100, atol=1) and abs(heading) <= np.pi


# ---- scripts/s65_street_errors.py: the same estimates with errors over streets ---------------------------------

def s65():
    spec = importlib.util.spec_from_file_location("s65", Path(__file__).resolve().parents[1] / "scripts" / "s65_street_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one_result(se: float = 0.1) -> dict:
    odds = {"log_odds_ratio": 0.3, "se": se}
    return {"registered": {h: {"estimate": 0.2, "se": se} for h in ("H1", "H2", "H3", "H4", "H5")},
            "alike": {o: {k: dict(odds) for k in ("added", "by_place", "lane", "beyond_the_lane", "sdc_vs_beside")} for o in ("completed", "attempts")}}


def on_file(se: float = 0.1) -> tuple[dict, dict]:
    odds = {"log_odds_ratio": 0.3, "se": se}
    lane = {"main": {o: odds for o in ("completed", "attempts")}, "lanes_to_the_kerb": {o: {"along_the_road": odds} for o in ("completed", "attempts")},
            "together": {"ahead": {"map": {o: {k: odds for k in ("lane", "beyond_the_lane", "sdc_vs_beside")} for o in ("completed", "attempts")}}}}
    return {h: {"estimate": 0.2, "se": se} for h in ("H1", "H2", "H3", "H4", "H5")}, lane


def test_errors_over_segments_must_be_those_on_file():
    s = s65()
    assert s.differs(one_result(), *on_file()) == []
    assert set(s.differs(one_result(0.1001), *on_file())) == {"H1", "H2", "H3", "H4", "H5"} | {f"{k} ({o})" for k in ("added", "by_place", *s.LANE) for o in s.OUTCOMES}
    none = one_result()
    none["alike"]["completed"]["lane"] = {"log_odds_ratio": None}
    assert s.differs(none, *on_file()) == ["lane (completed)"]


def test_the_growth_of_an_error_is_its_ratio_to_the_one_over_segments():
    g = s65().growth({"segment": one_result(0.1), "street_250_m": one_result(0.12)})
    assert set(g) == {"street_250_m"} and len(g["street_250_m"]) == 15 and set(g["street_250_m"].values()) == {1.2}


def test_h1_over_streets_is_the_bootstrap_over_streets_and_over_segments_that_of_the_plan():
    s = s65()
    s50 = s._script("s50_confirmatory")
    rng, rows = np.random.default_rng(4), []
    for uid in range(300):
        street = uid % 30
        for sdc in (0, 1):
            n = 60
            liked = 0.25 * (street % 5 == 0) * sdc                                        # on some streets drivers cut in ahead of the SDC more often, every time
            rows.append(pd.DataFrame({"uid": uid, "sdc": sdc, "y": (rng.random(n) < 0.1 + liked).astype(int), "lag_gap": 12.0, "v_c": 10.0, "weight": 1.0}))
    d = pd.concat(rows, ignore_index=True)
    parts = [(np.unique(x["uid"]).astype(np.int64), s50.s46.mh_segments(x)) for _, x in d.groupby(d["uid"] // 100)]
    s50.s44 = s50.s48 = None
    ols, decide = [], []
    s50.ols, s50.decide = (lambda *a, **k: ols.append(a) or {}), (lambda r: decide.append(r) or r)
    ev = pd.DataFrame({"uid": [0, 1]})
    events = {"human_cutter": ev, "hc": ev, "human_follower": ev}
    uid = np.arange(300)
    segment, street = pd.Series(uid, index=uid), pd.Series(uid % 30, index=uid)
    a, b = (s.registered(s50, parts, events, u)["H1"] for u in (segment, street))
    plan = s50._mh(d)
    assert a["estimate"] == pytest.approx(plan["estimate"], abs=1e-12) and b["estimate"] == pytest.approx(plan["estimate"], abs=1e-12)
    assert a["se"] == pytest.approx(plan["se"], rel=1e-9)
    assert b["se"] > 1.3 * a["se"] and len(ols) == 8 and list(ols[0][0]["uid"]) == [0, 1]
    with pytest.raises(ValueError, match="no unit"):
        s.registered(s50, parts, events, segment.iloc[1:])


def test_a_segment_that_was_not_linked_is_an_error(tmp_path, monkeypatch):
    s = s65()
    monkeypatch.setattr(s.paths, "DERIVED", tmp_path)
    (tmp_path / "streets").mkdir()
    d = pd.DataFrame({"uid": [1, 2, 3], "frame": [0, 0, 1], "x_m": [10.0, 700.0, 10.0], "y_m": 5.0, "heading": 0.1})
    d.to_parquet(s.link_file("x"))
    u = s.units("x", np.array([1, 2, 3]))
    assert list(u) == ["segment", "street_100_m", "street_250_m", "street_500_m", "street_1000_m"]
    assert [v.nunique() for v in u.values()] == [3, 3, 3, 3, 2] and s.of_the_streets(u["street_1000_m"], np.array([1, 2, 3])) == {"units": 2, "others_on_the_unit_of_a_segment": 0.67, "largest": 2}
    with pytest.raises(SystemExit, match="1 segments are not"):
        s.units("x", np.array([1, 2, 4]))


# ---- the same script: the excess ahead of the SDC at equal speeds ----------------------------------------------

def slower_sdc(n_seg: int, seed: int) -> pd.DataFrame:
    """Rows of test_like_for_like.world outside junctions without an effect of the SDC, but it is slower than the others, and drivers move in more readily ahead of
    a slower vehicle, whoever drives it."""
    x = world(1.0, n_seg, seed)
    rng, n = np.random.default_rng(seed + 1), len(x)
    closing = rng.uniform(-4.0, 4.0, n) - 2.0 * (x["sdc"] == 1).to_numpy()
    odds = np.exp(-0.25 * closing)
    stays = rng.random(n) < odds / odds.max()
    x = x.assign(junction=0, y=np.where(stays, x["y"], 0), **{k: np.where(stays, x[k], np.nan) for k in ("need", "line", "touch", "reach")})
    return x.assign(closing_lag=closing, a_f=rng.normal(size=n), a_c_f=rng.normal(size=n))


def as_lane_match_has_them(x: pd.DataFrame, unit: np.ndarray) -> pd.DataFrame:
    x = x[(x["group"] <= 1).to_numpy()]
    return x.assign(segment=x["uid"], unit=unit[x["uid"].to_numpy()], step=np.rint(x["t"] * 10).astype(np.int64), band=x["gb"] * lfl.SPEEDS + x["vb"])


def test_the_registered_covariates_with_and_without_the_speeds():
    s, x = s65(), slower_sdc(4000, 3)
    acc: dict = {}
    rl.collect(acc, x)
    weigh, drive = rl.curves(acc), np.arange(4000) % 50
    main = as_lane_match_has_them(x, np.arange(4000))
    old = run(x, n_boot=2)["designs"]
    for o in s.OUTCOMES:                                                                   # the total model is the one that D4 has on file
        r = s.with_covariates(main, weigh, o)
        want = old["outside_junctions"]["beside_sdc"][o]["conditional_logit_adjusted"]
        assert r["total"]["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"], abs=1e-9) and r["total"]["se"] == pytest.approx(want["se"], abs=1e-9)
        assert s.total_differs({o: r}, {"post_hoc_h1_like_for_like": {"designs": old}}) == [] and s.total_differs({o: {"total": {"log_odds_ratio": None}}}, {"post_hoc_h1_like_for_like": {"designs": old}})
        assert r["total"]["log_odds_ratio"] > 0.3 and abs(r["direct"]["log_odds_ratio"]) < 3 * r["direct"]["se"] < 0.4
        assert r["above_the_total"]["log"] == pytest.approx(r["direct"]["log_odds_ratio"] - r["total"]["log_odds_ratio"]) and r["above_the_total"]["log"] < -4 * r["above_the_total"]["se"]
    by_drive = as_lane_match_has_them(x, drive)
    r, off = s.with_covariates(by_drive, weigh, "attempts"), []
    for k in range(50):
        q = s.with_covariates(by_drive[by_drive["unit"] != k], weigh, "attempts")
        off.append(q["above_the_total"]["log"] - r["above_the_total"]["log"])
    assert r["above_the_total"]["se"] == pytest.approx(np.sqrt(49 / 50 * np.square(off).sum()), rel=0.1)
    nobody = main.assign(y=0, touch=np.nan)
    assert s.with_covariates(nobody, weigh, "completed")["above_the_total"] is None


def test_the_speeds_of_the_sdc_and_of_those_beside_it():
    s = s65()
    x = pd.DataFrame({"uid": 7, "t": [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0], "junction": [0, 0, 0, 0, 0, 1, 1], "near": [1, 1, 1, 1, 1, 1, 1], "sdc": [1, 0, 0, 0, 1, 1, 0],
                      "group": [0, 1, 1, 2, 0, 0, 1], "lon": [0.0, 5.0, -5.0, 30.0, 0.0, 0.0, 5.0], "lat": [0.0, 3.6, -3.6, 0.0, 0.0, 0.0, 3.6]})
    rows = pd.DataFrame({"follower_id": [1, 2, 3, 4, 1, 1, 2], "v_f": [10.0, 12.0, 13.0, 40.0, 10.0, 10.0, 12.0]})      # the fourth is not beside it, the fifth alone, the last in a junction
    d = s.both_speeds(s._script("s55_lane_yardstick"), rows, x)
    assert d[["uid", "a", "b"]].to_numpy().tolist() == [[7.0, 10.0, 12.5]]


def test_the_case_goes_by_the_larger_of_two_errors():
    s = s65()

    def r(log: float, se: float, change: float, of: float) -> dict:
        return {"log_odds_ratio": log, "se": se, "above_the_one_without": {"log": change, "se": of}}

    assert s.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.12, -0.1, 0.03)]) == "a"                # above 1 at equal speeds, whatever the change
    assert s.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.16, -0.1, 0.03)]) == "b" and s.case([r(0.1, 0.1, -0.1, 0.02), r(0.1, 0.1, -0.1, 0.06)]) == "c"
    assert s.case([r(0.1, 0.1, 0.1, 0.02)] * 2) == "c" and s.case([{"log_odds_ratio": None, "above_the_one_without": None}] * 2) == "c"


# ---- the lanes themselves -------------------------------------------------------------------------------------

def test_a_lane_has_one_number_in_every_segment_that_shows_it():
    rng = np.random.default_rng(3)
    town = np.column_stack([rng.integers(0, 10 ** 6, (200, 2)), rng.integers(0, 10 ** 6, (200, 2))])                    # starts and ends anywhere in 10 km
    town = np.concatenate([town, town[:20] + np.array([0, 0, 0, 350]), town[20:40] + np.array([0, 350, 0, 350])])      # forks from one start; lanes side by side
    seen = [np.flatnonzero(rng.random(len(town)) < 0.5) for _ in range(40)]
    ends = np.concatenate([town[i] + rng.integers(-12, 13, (len(i), 4)) for i in seen])
    frame, lane = np.repeat(np.arange(40) % 2, [len(i) for i in seen]), np.concatenate(seen)
    code = streets.same_lanes(frame, ends)
    d = pd.DataFrame({"code": code, "lane": frame * 1000 + lane})
    assert (d.groupby("code")["lane"].nunique() == 1).all() and (d.groupby("lane")["code"].nunique() == 1).all()
    assert streets.same_lanes(np.zeros(0, int), np.zeros((0, 4), int)).size == 0


def test_the_lanes_near_the_path_of_the_sdc():
    s = parse_scenario(synth.scene_cutin_curve()[0].SerializeToString(), "synthetic", 0, 0)
    q = streets.lanes_near(s)
    m, path = s.map, s.global_xy(s.sdc_track_index)[s.valid[s.sdc_track_index]]
    want = set()
    for f in np.flatnonzero((m.kind == streets.KIND_LANE) & ~m.interpolating):
        p = m.points[m.pt_start[f]:m.pt_start[f] + m.n_pts[f], :2] + s.origin[:2]
        if min(np.hypot(*(path - x).T).min() for x in p) <= streets.REACH - 2:
            want.add(int(m.feat_id[f]))
            row = q[q[:, 0] == m.feat_id[f]][0]
            assert np.allclose(row[1:], np.concatenate([p[0], p[-1]]) * 100, atol=1)
    assert want and want <= set(q[:, 0].tolist())
