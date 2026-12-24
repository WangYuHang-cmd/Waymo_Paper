"""womdcut.lane_match: the lane control matched to the main comparison of D4 (deviations D5, V3)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import lane_match as lm
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut import synth
from womdcut.proto_io import parse_scenario

SDC, BESIDE = 100, 101                         # object ids of the worlds below


# ---- which lane a follower is in ---------------------------------------------------------------------

def scene(road: synth.Road, ahead: float, lanes: tuple[int, ...], neighbour: int | None = 2) -> tuple:
    """A scenario with the SDC in lane 1, a vehicle beside it in lane `neighbour` and one follower in each of `lanes`, `ahead` m ahead."""
    cars = [synth.VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=80.0, speed=10.0, object_id=SDC)]
    if neighbour is not None:
        cars.append(synth.VehicleSpec(4.6, 1.9, 1.5, lane=neighbour, s0=84.0, speed=10.0, object_id=BESIDE))
    cars += [synth.VehicleSpec(4.6, 1.9, 1.5, lane=k, s0=80.0 + ahead, speed=10.0, object_id=200 + i) for i, k in enumerate(lanes)]
    s = parse_scenario(synth.build_scenario(road, cars, T=60)[0].SerializeToString(), "synthetic", 0, 0)
    rows = pd.DataFrame({"step": 20, "follower_id": 200 + np.arange(len(lanes)), "lon": ahead})
    beside = pd.DataFrame({"step": [20], "object_id": [BESIDE]}) if neighbour is not None else pd.DataFrame({"step": [], "object_id": []}, dtype=np.int64)
    return s, rows, beside


ROADS = {"straight": lambda: synth.straight_road(n_lanes=4, length=300.0), "joints": lambda: synth.straight_road(n_lanes=4, length=300.0, n_segments=8),
         "left": lambda: synth.curved_road(turn="left", n_lanes=4, n_segments=5), "right": lambda: synth.curved_road(turn="right", n_lanes=4, n_segments=5)}


@pytest.mark.parametrize("road", ROADS)
@pytest.mark.parametrize("ahead", [35.0, -35.0])
def test_the_map_tells_the_lanes_also_on_a_curve(road: str, ahead: float) -> None:
    assert lm.tell_by_map(*scene(ROADS[road](), ahead, (0, 1, 2, 3))).tolist() == [2, 0, 1, 2]


def test_the_place_across_the_heading_does_not_on_a_curve() -> None:
    """35 m ahead on a radius of 150 m the lane has moved 4 m aside: the SDC's own lane is taken for the next one."""
    at = pd.DataFrame({"uid": 1, "step": 0, "lat": [4.1, 0.4]})
    beside = pd.DataFrame({"uid": [1], "step": [0], "lat": [3.7]})
    assert lm.tell_by_place(at, beside).tolist() == [1, 0]


def test_without_a_vehicle_beside_the_sdc_there_is_no_neighbours_lane() -> None:
    assert lm.tell_by_map(*scene(ROADS["straight"](), 30.0, (0, 1, 2), neighbour=None)).tolist() == [2, 0, 2]
    at = pd.DataFrame({"uid": 1, "step": 0, "lat": [-3.7, 0.4, 3.7]})
    assert lm.tell_by_place(at, pd.DataFrame({"uid": [1], "step": [5], "lat": [3.7]})).tolist() == [2, 0, 2]


class _Graph:
    """0 -> 2 <- 1 (two lanes that merge), 3 apart from them; 0 -> 4 as well (the lane parts)."""
    succ = [np.array([2, 4]), np.array([2]), np.array([], int), np.array([], int), np.array([], int)]
    length = np.full(5, 50.0)


def test_a_lane_that_both_go_on_to_is_left_out() -> None:
    g = _Graph()
    assert lm.lane_code(g, 0, [1], 2, True) == lm.UNTOLD and lm.lane_code(g, 0, [], 2, True) == 0
    assert lm.lane_code(g, 0, [1], 4, True) == 0 and lm.lane_code(g, 0, [1], 3, True) == 2 and lm.lane_code(g, 0, [3], 3, True) == 1
    assert lm.lane_code(g, 2, [3], 0, False) == 0 and lm.lane_code(g, 3, [2], 1, False) == 1 and lm.lane_code(g, -1, [1], 2, True) == lm.UNTOLD
    assert lm.lane_code(g, 0, [2], 2, True) == 0                              # a vehicle farther on in the SDC's own lane is not beside it
    assert lm.lane_code(g, 0, [-1], 3, True) == 2


def test_a_lane_is_followed_no_farther_than_told() -> None:
    class Long:
        succ = [np.array([i + 1]) for i in range(8)] + [np.array([], int)]
        length = np.full(9, 30.0)
    assert lm.onward(Long(), 0) == {0, 1, 2, 3, 4}
    Long.length = np.full(9, 80.0)
    assert lm.onward(Long(), 0) == {0, 1, 2}                                  # the next ones begin 0, 80 and 160 m beyond its end


# ---- a world with a known truth ------------------------------------------------------------------------

LOSS = {0: 0.01, 1: 0.03, 2: 0.06}              # 1/s, by group: the SDC, beside it, elsewhere
SECONDS = np.arange(10) * 0.5


def world(lane: float, sdc: float, n_seg: int, seed: int, near_own: bool = False, farther: float | None = None, passed: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows as record_loss.columns() gives them and vehicle records: 10 instants per segment, each with the SDC, a human beside it, and
    30 m ahead one in each of their lanes and one in a third lane. The odds of a cut-in are `lane` times as high in the SDC's lane, and
    `sdc` times as high again in front of the SDC; in the third lane they are halved. Records end early at the rates LOSS.
    near_own: one more human in the SDC's lane, 10 m ahead of it. farther: in half of the segments those 30 m ahead are 45 m ahead, and
    the factor of the lane is this one. passed: half of the cutters ahead start behind the SDC, and once they are past it the odds in
    its lane are this many times as high again."""
    rng = np.random.default_rng(seed)
    m = 6 if near_own else 5
    n = 10 * m * n_seg
    who = np.tile(np.arange(m), 10 * n_seg)
    uid, t = np.repeat(np.arange(n_seg), 10 * m), np.tile(np.repeat(SECONDS, m), n_seg)
    group = np.array([0, 1, 2, 2, 2, 2])[who]
    gb, vb = rng.integers(0, 3, n), np.repeat(rng.integers(0, 2, n_seg), 10 * m)
    odds = np.repeat(rng.uniform(0.01, 0.05, n_seg), 10 * m) * np.array([0.7, 1.0, 1.4])[gb] * np.array([lane * sdc, 1.0, lane, 1.0, 0.5, lane])[who]
    far = (uid % 2 == 1) & np.isin(who, (2, 3, 4)) & (farther is not None)
    late = (rng.random((n_seg, m)) < 0.5)[uid, who] & np.isin(who, (2, 3, 4)) & (passed is not None)              # the cutters that pass the SDC
    odds = np.where(far & (who == 2), odds * (farther or 1.0) / lane, odds) * np.where(late & (who == 2) & (t > 0), passed or 1.0, 1.0)
    move = rng.random(n) < odds / (1 + odds)
    line, need, seg_left = rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    left = np.minimum(rng.exponential(1 / np.array([LOSS[g] for g in group])), seg_left)
    y, tried = move & (left >= need), move & (left >= line)
    lat = np.array([0.0, 3.6, 0.3, 3.7, -3.6, 0.2])[who]
    x = pd.DataFrame({"uid": uid, "t": t, "cutter_id": 1000 + who, "follower_id": np.array([SDC, BESIDE, 200, 201, 202, 203])[who], "gb": gb, "vb": vb, "junction": 0,
                      "sdc": (who == 0).astype(int), "y": y.astype(int), "group": group, "lon": np.where(far, 45.0, np.array([0.0, 5.0, 30.0, 30.0, 30.0, 10.0])[who]), "lat": lat,
                      "near": True, "cell": group * len(rl.DISTANCES) + rng.integers(0, 4, n), "left": left, "seg_left": seg_left, "need": np.where(y, need, np.nan),
                      "line": np.where(y, line, np.nan), "touch": np.where(tried, line, np.nan), "reach": np.where(tried, 0.5, np.nan), "inside": False,
                      **{k: rng.normal(size=n) for k in lfl.COVARIATES}})
    records = pd.DataFrame({"uid": np.repeat(np.arange(n_seg), 2), "object_id": np.tile([SDC, BESIDE], n_seg), "is_sdc": np.tile([True, False], n_seg),
                            "place_lon": [np.full(10, 5.0 * (i % 2)) for i in range(2 * n_seg)], "place_lat": [np.full(10, 3.6 * (i % 2)) for i in range(2 * n_seg)]})
    if passed is not None:                                                                   # the records of the cutters: 20 m behind at first, or not
        c = pd.DataFrame({"uid": uid, "object_id": 1000 + who, "late": late}).drop_duplicates(["uid", "object_id"])
        records = pd.concat([records, c.assign(is_sdc=False, place_lon=[np.where((SECONDS == 0) & v, -20.0, 20.0) for v in c["late"]],
                                               place_lat=[np.zeros(10)] * len(c)).drop(columns="late")], ignore_index=True)
    return x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S), records.assign(grid_t=[SECONDS] * len(records), with_sdc=[np.ones(10, int)] * len(records))


def known(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
    """The lanes of world() by the follower's id; the vehicle beside the SDC must have been found."""
    assert set(beside["object_id"]) == {BESIDE} and set(beside["lat"]) == {3.6}
    return rows["follower_id"].map({200: 0, 201: 1, 202: 2}).to_numpy()          # not 203: such followers need no map


def run(parts: list[tuple[pd.DataFrame, pd.DataFrame]], drive=None) -> dict:
    acc: dict = {}
    for x, records in parts:
        lm.collect(acc, x, records, known)
    uids = np.concatenate(acc["uids"])
    drives = pd.DataFrame({"uid": uids, "drive": uids if drive is None else drive(uids), "independent": True})
    return {**lm.estimates(acc, None if drive is None else drives.set_index("uid")["drive"]), "main_checks": lm.main_checks(acc, drives)}


@pytest.mark.parametrize(("lane", "sdc"), [(1.0, 1.5), (1.5, 1.0)])
def test_the_lane_and_what_is_left_for_the_sdc(lane: float, sdc: float) -> None:
    r = run([world(lane, sdc, 6000, seed=4)])
    for outcome in ("completed", "attempts"):
        main, at = r["main"][outcome], r["lane"]["ahead_15_40_m"]["map"]["sdc_vs_neighbour"][outcome]
        for got, want in ((main, lane * sdc), (at, lane), (at["beyond_the_lane"], sdc)):
            assert abs(got["log_odds_ratio"] - math.log(want)) < 3 * got["se"] and got["se"] < 0.1, (outcome, want, got)
    wide = r["lane"]["ahead_15_40_m"]["map"]["sdc_vs_others"]["completed"]                          # against the third lane too, where few cut in
    assert wide["log_odds_ratio"] > math.log(lane) + 0.15
    assert r["lane"]["ahead_15_40_m"]["place"] == r["lane"]["ahead_15_40_m"]["map"]                  # a straight road
    assert r["lane"]["behind_15_45_m"]["map"]["sdc_vs_neighbour"]["completed"]["log_odds_ratio"] is None
    for outcome in ("completed", "attempts"):                                                      # the one model of all these followers
        both, pairs = r["together"]["ahead"]["map"][outcome], r["lane"]["ahead_15_60_m"]["map"]["sdc_vs_neighbour"][outcome]
        for name, want in (("lane", lane), ("beyond_the_lane", sdc), ("sdc_vs_beside", lane * sdc)):
            assert abs(both[name]["log_odds_ratio"] - math.log(want)) < 3 * both[name]["se"], (outcome, name, want, both[name])
        assert both["beyond_the_lane"]["se"] < pairs["beyond_the_lane"]["se"] and both == r["together"]["ahead_and_behind"]["map"][outcome]
        assert both["events_in_those_strata"].keys() == {"sdc", "own", "neighbour", "other"}


def near_truth(got: dict, want: float) -> bool:
    return abs(got["log_odds_ratio"] - math.log(want)) < 3 * got["se"] < 0.45


def test_human_followers_right_ahead_of_the_sdc_tell_more_of_the_lane() -> None:
    r = run([world(1.5, 1.2, 4000, seed=11, near_own=True)])
    for outcome in ("completed", "attempts"):
        more, first = r["variants"]["own_lane_within_15_m"][outcome], r["together"]["ahead"]["map"][outcome]
        assert near_truth(more["lane"], 1.5) and near_truth(more["beyond_the_lane"], 1.2) and near_truth(more["sdc_vs_beside"], 1.8)
        assert more["events_in_those_strata"]["own"] > 1.5 * first["events_in_those_strata"]["own"] and more["lane"]["se"] < 0.95 * first["lane"]["se"]
    r = run([world(1.5, 1.2, 1500, seed=12)])
    assert r["variants"]["own_lane_within_15_m"]["completed"] == r["together"]["ahead"]["map"]["completed"]                   # there are none: the same


def test_the_lane_by_distance() -> None:
    r = run([world(1.0, 1.3, 6000, seed=13, farther=2.0)])
    apart, one = r["variants"]["lane_by_distance"]["completed"], r["together"]["ahead"]["map"]["completed"]
    assert near_truth(apart["lane"], 1.0) and near_truth(apart["lane_30_60_m"], 2.0) and near_truth(apart["beyond_the_lane"], 1.3)
    assert 0.2 < one["lane"]["log_odds_ratio"] < 0.6 and one["beyond_the_lane"]["log_odds_ratio"] < apart["beyond_the_lane"]["log_odds_ratio"] - 0.1
    assert run([world(1.0, 1.3, 300, seed=14)])["variants"]["lane_by_distance"]["completed"]["lane_30_60_m"]["log_odds_ratio"] is None


def test_without_the_cutters_that_were_behind_the_sdc() -> None:
    """Here only drivers who have passed the SDC prefer its lane."""
    r = run([world(1.0, 1.0, 6000, seed=15, passed=3.0)])
    for outcome in ("completed", "attempts"):
        without, every = r["variants"]["never_behind_the_sdc"][outcome], r["together"]["ahead"]["map"][outcome]
        assert near_truth(without["lane"], 1.0) and near_truth(without["beyond_the_lane"], 1.0)
        assert every["lane"]["log_odds_ratio"] > 0.35 and every["beyond_the_lane"]["log_odds_ratio"] < -0.2
        assert without["events_in_those_strata"]["sdc"] == every["events_in_those_strata"]["sdc"]


def test_a_neighbours_lane_that_only_a_possible_cutter_tells() -> None:
    """Without the vehicles that may cut in themselves nobody is beside the SDC here: no neighbour's lane is left farther ahead."""
    x, records = world(1.5, 1.0, 900, seed=17)
    told: list[int] = []

    def tell(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
        told.append(len(beside))
        lane = rows["follower_id"].map({200: 0, 201: 1, 202: 2}).to_numpy()
        return lane if len(beside) else np.where(lane == 1, 2, lane)

    acc: dict = {}
    lm.collect(acc, x.assign(cutter_id=np.where(x["follower_id"] == SDC, BESIDE, x["cutter_id"])), records, tell)       # the vehicle beside it is the SDC's possible cutter
    r = lm.estimates(acc)
    every, without = r["together"]["ahead"]["map"]["completed"], r["variants"]["neighbours_without_possible_cutters"]["completed"]
    assert told[0] > 0 and told[1] == 0 and every["events_in_those_strata"]["other"] < without["events_in_those_strata"]["other"]
    assert every["events_in_those_strata"]["own"] == without["events_in_those_strata"]["own"]
    acc = {}
    lm.collect(acc, x, records, tell)                                                       # here it is no possible cutter: nothing changes
    r = lm.estimates(acc)
    assert r["variants"]["neighbours_without_possible_cutters"]["completed"] == r["together"]["ahead"]["map"]["completed"]


def test_the_control_alone_has_the_standard_error_of_d4() -> None:
    x, records = world(1.3, 1.1, 1500, seed=18)
    acc: dict = {}
    lfl.collect(acc, x)
    want = lfl.result(acc, 20)["lane_control"]["outside_junctions"]
    got = run([(x, records)])["lane"]["ahead_15_40_m"]["place"]["sdc_vs_others"]
    for outcome in lm.OUTCOMES:
        assert got[outcome]["log_odds_ratio"] == pytest.approx(want[outcome]["conditional_logit"]["log_odds_ratio"], abs=1e-7)
        assert got[outcome]["se"] == pytest.approx(want[outcome]["conditional_logit"]["se"], rel=1e-6)


def test_d4s_control_is_repeated_where_a_follower_is_near_both_lanes() -> None:
    """In every fourth segment the vehicle beside the SDC is 2.4 m aside and the follower ahead 1.2 m: near both lanes. D4 counts it in the SDC's lane, the
    lanes told by place leave it out. The first start of D5 ended at this difference."""
    spec = importlib.util.spec_from_file_location("s54", Path(__file__).resolve().parents[1] / "scripts" / "s54_lane_match.py")
    s54 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s54)
    x, records = world(1.5, 1.0, 1200, seed=31)
    x = x.assign(lat=np.where((x["uid"] % 4 == 0) & (x["follower_id"] == 200), 1.2, x["lat"]))
    records = records.assign(place_lat=[v * 2 / 3 if u % 4 == 0 else v for u, v in zip(records["uid"], records["place_lat"], strict=True)])
    acc, same = {}, {}
    lm.collect(acc, x, records, lambda rows, beside: rows["follower_id"].map({200: 0, 201: 1, 202: 2}).to_numpy())
    lfl.collect(same, x)
    r, again, d4 = lm.estimates(acc), s54.d4s_control(acc), lfl.result(same, 20)
    assert again["near_both"] > 50 and s54.differs({"main": r["main"], "d4s_control": again}, d4) == []
    without = r["lane"]["ahead_15_40_m"]["place"]["sdc_vs_others"]
    assert len(s54.differs({"main": r["main"], "d4s_control": without}, d4)) == 3                     # what the first start compared
    x, records = world(1.5, 1.0, 1200, seed=31)                                                       # without such followers the two are one
    acc = {}
    lm.collect(acc, x, records, known)
    again, r = s54.d4s_control(acc), lm.estimates(acc)["lane"]["ahead_15_40_m"]["place"]["sdc_vs_others"]
    assert again["near_both"] == 0 and all(again[o]["log_odds_ratio"] == r[o]["log_odds_ratio"] and again[o]["se"] == r[o]["se"] for o in lm.OUTCOMES)


def test_covariates_that_do_nothing_change_little() -> None:
    r = run([world(1.4, 1.2, 4000, seed=16)])
    with_, one = r["variants"]["covariates"]["completed"], r["together"]["ahead"]["map"]["completed"]
    for k in ("lane", "beyond_the_lane", "sdc_vs_beside"):
        assert abs(with_[k]["log_odds_ratio"] - one[k]["log_odds_ratio"]) < 0.4 * one[k]["se"] and with_[k]["se"] == pytest.approx(one[k]["se"], rel=0.05)
    assert with_["events_in_those_strata"] == one["events_in_those_strata"]


def test_when_a_vehicle_was_first_behind_the_sdc() -> None:
    grid = np.arange(4) * 0.5
    rec = pd.DataFrame({"uid": [1, 1, 1, 2], "object_id": [1, 7, 8, 7], "is_sdc": [True, False, False, False], "grid_t": [grid] * 4,
                        "with_sdc": [np.ones(4), np.array([0, 1, 1, 1]), np.ones(4), np.ones(4)],
                        "place_lon": [np.zeros(4), np.array([-9.0, -4.0, -1.0, 3.0]), np.array([1.0, np.nan, 2.0, 3.0]), np.full(4, -5.0)]})
    assert lm.first_behind(rec, np.array([1])).to_dict() == {(1, 7): 5} and lm.first_behind(rec, np.array([1, 2])).to_dict() == {(1, 7): 5, (2, 7): 0}
    assert len(lm.first_behind(rec, np.array([3]))) == 0


def test_the_main_comparison_is_that_of_d4() -> None:
    x, records = world(1.2, 1.3, 1500, seed=6)
    acc: dict = {}
    lfl.collect(acc, x)
    want = lfl.result(acc, 20)["designs"]["outside_junctions"]["beside_sdc"]
    half = x["uid"].to_numpy() < 700
    r = run([(x[half], records[records["uid"] < 700]), (x[~half], records[records["uid"] >= 700])])
    for outcome in lm.OUTCOMES:
        w = want[outcome]["conditional_logit"]
        assert r["main"][outcome]["log_odds_ratio"] == pytest.approx(w["log_odds_ratio"], abs=1e-7)
        assert r["main"][outcome]["se"] == pytest.approx(w["se"], rel=1e-7)
        assert r["main"][outcome]["events_in_those_strata"] == {"sdc": w["events_in_those_strata"]["sdc"], "human_beside_sdc": w["events_in_those_strata"]["hdv"]}


def test_units_and_jackknife() -> None:
    """Segments drawn twice are no new evidence: over drives the standard error is that of the single sample."""
    x, records = world(1.0, 1.4, 1500, seed=8)
    twice = [(x, records), (x.assign(uid=x["uid"] + 10_000), records.assign(uid=records["uid"] + 10_000))]
    first, second = run([twice[0]]), run(twice, drive=lambda u: u % 10_000)
    one, two = first["main_checks"], second["main_checks"]
    for name in ("lane", "beyond_the_lane", "sdc_vs_beside"):
        a, b = (r["together"]["ahead"]["map"]["completed"][name] for r in (first, second))
        assert b["log_odds_ratio"] == pytest.approx(a["log_odds_ratio"], abs=1e-6) and b["se"] == pytest.approx(a["se"], rel=1e-5)
    a, b = (r["lane"]["ahead_15_40_m"]["map"]["sdc_vs_neighbour"]["completed"]["beyond_the_lane"] for r in (first, second))
    assert b["se"] == pytest.approx(a["se"], rel=1e-5)
    assert two["by_drive"]["completed"]["se"] == pytest.approx(one["by_drive"]["completed"]["se"], rel=1e-6)
    j = one["jackknife"]
    assert j["parts"] == lm.PARTS and 0.7 < j["completed"]["se"] / one["by_drive"]["completed"]["se"] < 1.4
    assert j["completed"]["log_odds_ratio"] == pytest.approx(one["by_drive"]["completed"]["log_odds_ratio"])
    assert one["one_by_one"]["completed"]["se"] == pytest.approx(one["by_drive"]["completed"]["se"], rel=0.03)


def test_a_segment_without_a_drive_is_an_error() -> None:
    x, records = world(1.0, 1.0, 300, seed=9)
    acc: dict = {}
    lm.collect(acc, x, records, known)
    with pytest.raises(ValueError, match="no unit"):
        lm.main_checks(acc, pd.DataFrame({"uid": [1], "drive": [1], "independent": [True]}))
    with pytest.raises(ValueError, match="no unit"):
        lm.estimates(acc, pd.Series([1], index=[1]))
