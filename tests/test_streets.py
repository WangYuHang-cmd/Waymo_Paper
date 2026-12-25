"""womdcut.streets: segments with coordinates of their own, cut from one made-up town whose lanes keep their shape."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_like_for_like import run, world
from test_other_trips import in_d5, trips
from test_other_trips import world as of_trips

from womdcut import like_for_like as lfl
from womdcut import paths, streets, synth
from womdcut import record_loss as rl
from womdcut.attempts import vehicle_records
from womdcut.kinematics import smooth
from womdcut.opportunity import STEP_EVERY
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


def on_file(se: float = 0.1, before: float = 0.1) -> tuple[dict, dict, dict]:
    """The two files, and what womdcut.other_trips gives before anything is held."""
    odds = {"log_odds_ratio": 0.3, "se": se}
    lane = {"main": {o: odds for o in ("completed", "attempts")}, "lanes_to_the_kerb": {o: {"along_the_road": odds} for o in ("completed", "attempts")},
            "together": {"ahead": {"map": {o: {k: odds for k in ("lane", "beyond_the_lane", "sdc_vs_beside")} for o in ("completed", "attempts")}}}}
    again = {**odds, "se": before}
    first = {o: {**{k: {"nothing": {"sdc": again}} for k in ("added", "by_place")}, "lane": {"nothing": {k: again for k in ("lane", "beyond_the_lane", "sdc_vs_beside")}}} for o in ("completed", "attempts")}
    return {h: {"estimate": 0.2, "se": se} for h in ("H1", "H2", "H3", "H4", "H5")}, lane, first


def test_errors_over_segments_must_be_those_on_file():
    s = s65()
    assert s.differs(one_result(), *on_file()) == []
    assert set(s.differs(one_result(0.1001), *on_file())) == {"H1", "H2", "H3", "H4", "H5"} | {f"{k} ({o})" for k in ("added", "by_place", *s.LANE) for o in s.OUTCOMES}
    assert s.differs(one_result(), *on_file(before=0.1001)) == [f"{k} ({o})" for o in s.OUTCOMES for k in ("added", "by_place", *s.LANE)]
    none = one_result()
    none["alike"]["completed"]["lane"] = {"log_odds_ratio": None}
    none["alike"]["attempts"]["added"]["se"] = none["registered"]["H4"]["estimate"] = float("nan")
    assert s.differs(none, *on_file()) == ["H4", "lane (completed)", "added (attempts)"]


def test_the_tables_of_the_streets_are_the_pinned_ones_and_a_file_is_written_as_a_whole(tmp_path, monkeypatch):
    s = s65()
    monkeypatch.setattr(s, "link_file", lambda split: tmp_path / f"{split}.parquet")
    monkeypatch.setattr(s, "PINNED", tmp_path / "pins.json")
    for name in ("a", "a_path"):
        (tmp_path / f"{name}.parquet").write_bytes(name.encode())
    pins = {f"{name}.parquet": hashlib.sha256(name.encode()).hexdigest() for name in ("a", "a_path")}
    s.PINNED.write_text(json.dumps({"note": "", **pins}))
    assert s.pinned("a") == pins
    (tmp_path / "a_path.parquet").write_bytes(b"other")
    with pytest.raises(SystemExit, match="are not the tables"):
        s.pinned("a")
    with pytest.raises(SystemExit, match="exists"):
        s.main(["--link", "a"])
    assert set(json.loads((paths.CODE / "prereg" / "street_tables.json").read_text())) == {"note", *(f"{k}{p}.parquet" for k in ("training_20s", "validation_seg") for p in ("", "_path"))}
    monkeypatch.setattr(s.sample, "stamp", lambda res: {**res, "bad": object()})
    with pytest.raises(TypeError):
        s.write(tmp_path / "out.json", {"a": 1})
    assert not (tmp_path / "out.json").exists()
    monkeypatch.setattr(s.sample, "stamp", lambda res: res)
    s.write(tmp_path / "out.json", {"a": 1})
    assert json.loads((tmp_path / "out.json").read_text()) == {"a": 1} and not list(tmp_path.glob("*.part"))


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
    assert all(r["se_linear"] == pytest.approx(r["se"], rel=0.12) for r in (a, b)) and s.growth({"segment": {"registered": {"H1": a}, "alike": {o: {} for o in s.OUTCOMES}},
                                                                                                "x": {"registered": {"H1": b}, "alike": {o: {} for o in s.OUTCOMES}}}) == {"x": {"H1": round(b["se_linear"] / a["se_linear"], 3)}}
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
    assert s.SPLIT == "training_20s"                                                   # segments 1 and 3 of the confirmation part, 2 of the development subset
    d.to_parquet(s.link_file(s.SPLIT))
    shared = s.shared_streets(pd.DataFrame({"uid": [3, 2, 1], "dev": [False, True, False]}))
    assert shared == {**{f"street_{c}_m": {"share": 0.0, "median": 0.0} for c in (100, 250, 500)}, "street_1000_m": {"share": 0.5, "median": 0.5}}
    monkeypatch.setattr(s, "SPLIT", "validation_seg")
    assert s.shared_streets(None) is None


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


def test_the_speeds_and_the_room_of_the_sdc_and_of_those_beside_it():
    s = s65()
    x = pd.DataFrame({"uid": 7, "t": [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0], "junction": [0, 0, 0, 0, 0, 1, 1], "near": [1, 1, 1, 1, 1, 1, 1], "sdc": [1, 0, 0, 0, 1, 1, 0],
                      "group": [0, 1, 1, 2, 0, 0, 1], "lon": [0.0, 5.0, -5.0, 30.0, 0.0, 0.0, 5.0], "lat": [0.0, 3.6, -3.6, 0.0, 0.0, 0.0, 3.6]})
    x = x.assign(follower_id=[1, 2, 3, 4, 1, 1, 2], speed=[10.0, 12.0, 13.0, 40.0, 10.0, 10.0, 12.0], gap=[30.0, 20.0, 60.0, 5.0, 30.0, 30.0, 20.0])
    for k, want in (("speed", [7.0, 10.0, 12.5]), ("gap", [7.0, 30.0, 40.0])):                # the fourth is not beside it, the fifth alone, the last in a junction
        assert s.with_both(s._script("s55_lane_yardstick"), x, k)[["uid", "a", "b"]].to_numpy().tolist() == [want]


def test_what_is_left_at_equal_habit_speeds_and_room_over_both_units(monkeypatch):
    s, w = s65(), of_trips(1.0, 1200, seed=8, liked=0.6, slower=0.1)
    c, uid = trips(w), np.arange(1200)
    unit = {"segment": pd.Series(uid, index=uid), "street_250_m": pd.Series(uid // 5, index=uid)}
    lane, weigh = in_d5(w, c)
    r = s.explained(c, unit, {"segment": lane, "street_250_m": lane.assign(unit=lane["uid"] // 5)}, weigh)
    assert set(r["over"]) == set(unit) and set(r["over"]["segment"]) == set(s.OUTCOMES) and set(r["over"]["segment"]["completed"]) == {"added", "by_place", "lane"}
    assert set(r["case"]) == {"added", "by_place", "lane"}
    for name, rows, of in (("added", "added", "sdc"), ("by_place", "by_place", "sdc"), ("lane", "lane", "lane")):
        read = [r["over"][k]["completed"][rows] for k in unit]
        assert r["case"][name] == s.other_trips.case(read, of) and set(r["case"][name]["by_model"]) == {"habit_and_speeds", "all"} and read[0]["habit"][of]["se"] != read[1]["habit"][of]["se"]
        assert read[0]["habit"][of]["log_odds_ratio"] == read[1]["habit"][of]["log_odds_ratio"] < read[0]["nothing"][of]["log_odds_ratio"]
    assert r["habits"]["sdc"]["share_in_the_lane"] > r["habits"]["human_beside_sdc"]["share_in_the_lane"] + 0.1
    monkeypatch.setattr(s.sample, "name", lambda: "validation")
    assert "case" not in s.explained(c, {"segment": unit["segment"]}, {"segment": lane}, weigh)


# ---- the path of the SDC ---------------------------------------------------------------------------------------

def test_the_path_of_the_sdc_in_common_coordinates(monkeypatch):
    s = parse_scenario(synth.scene_cutin_curve()[0].SerializeToString(), "synthetic", 0, 0)
    i, late = s.sdc_track_index, s.timestamps.copy()
    late[12:] += 0.13                                                                            # a frame is missing from the log: 1.1 s, then 1.33 s
    gone = s.valid.copy()
    gone[i, 20] = False
    monkeypatch.setattr(streets.store, "list_parts", lambda split: [0])
    for q in (s, dataclasses.replace(s, timestamps=late), dataclasses.replace(s, valid=gone)):
        monkeypatch.setattr(streets.store, "read_part", lambda split, part, with_map=True, q=q: iter([q]))
        x, y, heading = streets.place_of(q)
        d = pd.DataFrame({"uid": [q.uid], "frame": [3], "x_m": [x / 100 + 1000.0], "y_m": [y / 100 - 500.0], "heading": [heading]})
        p, grid = streets.path_table("synthetic", d), np.arange(0, len(q.timestamps), STEP_EVERY)
        on = grid[q.valid[i, grid]]
        assert (p["uid"] == q.uid).all() and p["step"].tolist() == np.rint(q.timestamps[on].astype(float) * 10).astype(int).tolist() and p["step"].is_unique
        assert np.allclose(p[["x_cm", "y_cm"]], q.global_xy(i)[on] * 100 + [100_000, -50_000], atol=1.01) and np.allclose(p["heading"], q.heading[i, on])
        times = next(r["grid_t"] for r in vehicle_records(q, smooth(q)) if r["is_sdc"])       # the instants of the rows and of their followers' places
        assert set(np.rint(np.array(times)[q.valid[i, grid]] * 10).astype(int)) == set(p["step"])
