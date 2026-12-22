"""womdcut.record_loss: records that end before a cut-in is complete, and the weights that make up for it (deviations D4, V2)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import kinematics as km
from womdcut import record_loss as rl
from womdcut import synth
from womdcut.proto_io import parse_scenario

_spec = importlib.util.spec_from_file_location("s46", Path(__file__).resolve().parents[1] / "scripts" / "s46_dev_cutin_checks.py")
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)


# ---- the curves ------------------------------------------------------------------------------------

def slow_kaplan_meier(left: np.ndarray, lost: np.ndarray, tau: float) -> float:
    """Product over the intervals before tau of 1 - (lost in it) / (still there at its start)."""
    s = 1.0
    for k in range(int(round(tau / rl.STEP))):
        lo, hi = k * rl.STEP - 1e-6, (k + 1) * rl.STEP - 1e-6
        there = left >= lo
        if there.any():
            s *= 1.0 - (lost & there & (left < hi)).sum() / there.sum()
    return s


def test_the_curve_is_kaplan_meier_with_the_segments_end_as_censoring() -> None:
    rng = np.random.default_rng(0)
    left, lost = np.round(rng.exponential(5.0, 400), 1), rng.random(400) < 0.6
    s = rl.curve(rl.counts(left, lost))
    for tau in (0.0, 0.1, 0.5, 2.0, 5.0, 9.9):
        assert rl.at(s, tau) == pytest.approx(slow_kaplan_meier(left, lost, tau), abs=1e-12)
    assert s[0] == 1.0 and (np.diff(s) <= 0).all()


def test_counts_of_parts_add_up_and_a_record_that_has_ended_is_refused() -> None:
    left, lost = np.array([0.0, 0.1, 3.0, 40.0]), np.array([True, False, True, True])
    assert (rl.counts(left, lost, np.array([2.0, 1.0, 3.0, 1.0])) == rl.counts(np.repeat(left, [2, 1, 3, 1]), np.repeat(lost, [2, 1, 3, 1]))).all()
    assert (rl.counts(left, lost) == rl.counts(left[:2], lost[:2]) + rl.counts(left[2:], lost[2:])).all()
    assert rl.counts(left, lost)[0, -1] == 1 and rl.curve(rl.counts(left[3:], lost[3:]))[-1] == 1.0     # lost after LONGEST
    with pytest.raises(ValueError, match="not on record"):
        rl.counts(np.array([-0.2]), np.array([False]))
    with pytest.raises(ValueError, match="not on record"):
        rl.counts(np.array([np.nan]), np.array([False]))


def test_the_curve_finds_the_rate_of_a_constant_loss() -> None:
    rng = np.random.default_rng(1)
    ends, segment = rng.exponential(1 / 0.12, 200_000), rng.uniform(0.0, 20.0, 200_000)
    s = rl.curve(rl.counts(np.minimum(ends, segment), ends < segment))
    assert np.abs(rl.at(s, np.arange(1.0, 7.0)) - np.exp(-0.12 * np.arange(1.0, 7.0))).max() < 0.006


# ---- near rows and weights undo what the loss does --------------------------------------------------

RANGE = 78.0                                           # m, where a record ends in world()


def cells(sdc: np.ndarray, with_sdc: np.ndarray, expected: np.ndarray) -> np.ndarray:
    band = np.where(expected <= rl.NEAR, np.digitize(expected, rl.BANDS), 4)
    return np.where(sdc == 1, 0, np.where(with_sdc, 1, 2)) * 5 + band


def world(true_or: float, n_seg: int, seed: int, hidden: tuple[float, float, float] = (0.01, 0.02, 0.06), while_moving: float = 1.0) -> pd.DataFrame:
    """Rows of `n_seg` segments (one stratum each) as columns() gives them. Every cutter keeps its velocity relative to the SDC,
    which is small ahead of the SDC and of followers that drive with it; its record ends where it leaves RANGE, or before that
    at the rate `hidden` (1/s; by kind of follower), times `while_moving` for a cutter that changes lanes. Cut-ins start at
    random and are seen only if the record lasts long enough; an attempt touches the line halfway."""
    rng = np.random.default_rng(seed)
    n = 60 * n_seg
    uid, sdc = np.repeat(np.arange(n_seg), 60), (np.tile(np.arange(60), n_seg) < 12).astype(int)
    with_sdc = (sdc == 1) | (rng.random(n) < 0.45)
    group = np.where(sdc == 1, 0, np.where(with_sdc, 1, 2))
    r, a = np.where(sdc == 1, rng.uniform(5, 40, n), rng.uniform(5, 60, n)), rng.uniform(-np.pi, np.pi, n)
    pos, vel = r[:, None] * np.stack([np.cos(a), np.sin(a)], 1), rng.normal(size=(n, 2)) * np.array([2.5, 2.5, 9.0])[group][:, None]
    b, c, v2 = (pos * vel).sum(1), (pos ** 2).sum(1) - RANGE ** 2, (vel ** 2).sum(1)
    leaves = (-b + np.sqrt(b ** 2 - v2 * c)) / v2                             # when |pos + vel t| = RANGE
    p0 = np.repeat(rng.uniform(0.01, 0.05, n_seg), 60)
    odds = p0 / (1 - p0) * np.where(sdc == 1, true_or, 1.0)
    cut_in, need = rng.random(n) < odds / (1 + odds), rng.uniform(2.3, 5.0, n)
    end = np.minimum(leaves, rng.exponential(1 / (np.array(hidden)[group] * np.where(cut_in, while_moving, 1.0))))
    seg_left = rng.uniform(6.0, 20.0, n)
    left = np.minimum(end, seg_left)
    y, touch = (cut_in & (left >= need)).astype(int), need / 2
    expected = np.linalg.norm(pos + 3.5 * vel, axis=1)
    x = pd.DataFrame({"uid": uid, "gb": 1, "vb": 1, "db": np.digitize(r, s46.DIST_BANDS), "sdc": sdc, "y": y, "with_sdc": with_sdc,
                      "near": expected <= rl.NEAR, "left": left, "seg_left": seg_left, "need": np.where(y == 1, need, np.nan),
                      "touch": np.where(cut_in & (left >= touch), touch, np.nan)})
    return x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S, cell=cells(sdc, with_sdc, expected))


def block(x: pd.DataFrame, n_boot: int = 400) -> dict:
    acc: dict = {}
    rl.collect(acc, x)
    return rl.result(acc, n_boot)


@pytest.mark.parametrize("true_or", [1.0, 1.5])
def test_near_rows_and_weights_give_the_true_odds_ratio(true_or: float) -> None:
    r = block(world(true_or, 7000, seed=3))
    for who, bias in (("all_followers", 1.2), ("followers_with_sdc", 1.0)):
        o = r["odds_ratio"][who]
        assert o["registered"]["odds_ratio"] > bias * true_or                     # what the loss alone creates
        for name in ("near_weighted", "near_weighted_and_sdc_distance"):
            assert abs(math.log(o[name]["odds_ratio"] / true_or)) < 2.5 * o[name]["se"] < 0.16, (who, name)
    assert r["weight"]["hdv"]["mean"] > r["weight"]["sdc"]["mean"] > 1.0
    assert r["still_on_record"]["human_other_direction"]["beyond_60_m"][3] < 0.4 < 0.7 < r["still_on_record"]["human_other_direction"]["near"][3]
    for part in r["checks"].values():
        for c in part.values():                                                    # the loss has nothing to do with the lane change
            assert c["n"] > 100 and abs(c["still_on_record"] - c["expected"]) < 4 * math.sqrt(0.25 / c["n"])


def test_the_check_shows_a_loss_that_goes_with_the_lane_change() -> None:
    c = block(world(1.0, 4000, seed=4, hidden=(0.03, 0.06, 0.10), while_moving=3.0), 10)["checks"]["after_touching_the_line"]
    assert c["human_other_direction"]["still_on_record"] < c["human_other_direction"]["expected"] - 0.1
    assert c["human_with_sdc"]["still_on_record"] < c["human_with_sdc"]["expected"] - 0.05


def test_no_loss_no_change() -> None:
    x = world(1.4, 300, seed=4)
    y = (np.random.default_rng(0).random(len(x)) < 0.03).astype(int)
    x = x.assign(near=True, y=y, need=np.where(y == 1, 3.0, np.nan), left=x["seg_left"], lost=False, cell=x["cell"] // 5 * 5)
    r = block(x, 200)
    o = r["odds_ratio"]["all_followers"]
    assert o["near_weighted"] == o["near"] == o["registered"] and r["weight"]["hdv"] == {"mean": 1.0, "max": 1.0}
    assert r["still_on_record"]["human_other_direction"]["near"] == [1.0] * 6
    assert r["still_on_record"]["sdc"]["beyond_60_m"] is None


def test_a_weight_turns_rows_without_a_cut_in_into_cut_ins() -> None:
    rng = np.random.default_rng(5)
    x = world(1.2, 80, seed=5).assign(db=rng.integers(0, 3, 80 * 60))
    for keys in ((), ("db",)):
        w, more = np.ones(len(x)), x["y"].to_numpy().copy()
        for _, g in x.groupby([*rl.STRATA, "sdc", *keys]):
            seen, free = g.index[g["y"] == 1], list(g.index[g["y"] == 0])
            for i in seen:
                extra = min(int(rng.integers(0, 3)), len(free))
                w[i] += extra
                more[[free.pop() for _ in range(extra)]] = 1
        assert w.max() == 3.0 and more.sum() > 1.5 * x["y"].sum()
        a, b = rl.segment_sums(x, w, keys), rl.segment_sums(x.assign(y=more), np.ones(len(x)), keys)
        assert (a["uid"] == b["uid"]).all() and np.allclose(a["num"], b["num"]) and np.allclose(a["den"], b["den"])
        assert a["cut_ins"]["sdc"] <= x.loc[x["sdc"] == 1, "y"].sum()                  # recorded ones, each once
    for bad in (np.where(x["y"] == 1, 0.5, 1.0), np.full(len(x), 2.0)):
        with pytest.raises(ValueError, match="standing for one or more"):
            rl.segment_sums(x, bad)


@pytest.mark.parametrize("size", [4, 12])
def test_weights_do_not_bias_the_odds_ratio_of_small_strata(size: int) -> None:
    """Half of the cut-ins ahead of humans are lost, the odds ratio is 1, a stratum holds `size` rows."""
    rng = np.random.default_rng(6)
    n = 60_000 * size
    x = pd.DataFrame({"uid": np.repeat(np.arange(n // size), size), "gb": 0, "vb": 0, "sdc": (np.arange(n) % size == 0).astype(int)})
    y = (rng.random(n) < 0.05) & ((x["sdc"] == 1) | (rng.random(n) < 0.5))
    p = rl.segment_sums(x.assign(y=y.astype(int)), np.where(y & (x["sdc"] == 0), 2.0, 1.0))
    r = rl.odds_ratio(p, n // size, 200, 0)
    assert abs(r["log_odds_ratio"]) < 3 * r["se"] < 0.12


def test_a_cut_in_that_no_record_could_hold_or_without_a_need_is_refused() -> None:
    curves = np.tile(rl.curve(rl.counts(np.array([1.0, 1.0]), np.array([True, True]))), (rl.CELLS, 1))
    one, cell = np.array([1]), np.array([0])
    assert rl.cut_in_weights(one, np.array([0.8]), cell, curves).tolist() == [1.0]
    for need in (3.0, np.nan):
        with pytest.raises(ValueError, match="cell 0"):
            rl.cut_in_weights(one, np.array([need]), cell, curves)


# ---- one pass over the parts equals H1 on all rows -------------------------------------------------

def many(seed: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 9000
    sdc = (rng.random(n) < 0.15).astype(int)
    seg_left = rng.uniform(0.0, 19.0, n)
    left = np.where(rng.random(n) < 0.5, seg_left, seg_left * rng.random(n))
    y = (rng.random(n) < 0.04) & (left > 5.5)
    x = pd.DataFrame({"uid": rng.integers(0, 150, n), "sdc": sdc, "y": y.astype(int), "weight": 1.0, "lag_gap": rng.uniform(0, 55, n),
                      "v_c": rng.uniform(3, 25, n), "sdc_dist": rng.uniform(0, 60, n), "with_sdc": (sdc == 1) | (rng.random(n) < 0.5),
                      "left": left, "seg_left": seg_left, "need": np.where(y, 5.0, np.nan), "touch": np.nan,
                      "expected": rng.uniform(0, 90, n)}).sort_values("uid", ignore_index=True)
    x = x.assign(db=np.digitize(x["sdc_dist"], s46.DIST_BANDS), gb=np.digitize(x["lag_gap"], s46.GAP_CUTS),
                 vb=np.digitize(x["v_c"], s46.SPEED_CUTS), lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S)
    return x.assign(near=x["expected"] <= rl.NEAR, cell=cells(x["sdc"].to_numpy(), x["with_sdc"].to_numpy(), x["expected"].to_numpy()))


def test_registered_is_h1_as_s46_computes_it() -> None:
    x = many()
    acc: dict = {}
    for u in (x["uid"] < 70, x["uid"] >= 70):
        rl.collect(acc, x[u])
    whole: dict = {}
    rl.collect(whole, x)
    r = rl.result(acc, n_boot=2000)
    assert r == rl.result(whole, n_boot=2000) and acc["segments"] == x["uid"].nunique()
    for who, name, d in (("all_followers", "registered", x), ("followers_with_sdc", "registered", x[x["with_sdc"]]),
                         ("all_followers", "near", x[x["near"]]), ("followers_with_sdc", "near", x[x["near"] & x["with_sdc"]])):
        for tail, keys in (("", ()), ("_and_sdc_distance", ("db",))):
            got, want = r["odds_ratio"][who][name + tail], s46.odds([s46.mh_segments(d, keys)], keys)
            assert got["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"], abs=1e-12)
            assert got["cut_ins_in_those_strata"] == want["cut_ins_in_those_strata"]
            assert got["se"] == pytest.approx(want["se"], rel=0.1)             # other draws, the same bootstrap
    assert len(pd.concat(acc["rows"])) < 0.8 * len(x)
    assert sum(v["all"] for v in r["rows"].values()) == len(x) and sum(v["near"] for v in r["rows"].values()) == int(x["near"].sum())
    assert r["rows"]["sdc"]["all"] == int(x["sdc"].sum())


def test_clusters_of_segments_change_the_interval_only() -> None:
    x = many()
    acc: dict = {}
    rl.collect(acc, x)
    u = np.unique(x["uid"])
    alone, pairs = pd.Series(u, index=u), pd.Series(u // 2, index=u)
    plain, same, wide = (rl.result(acc, 2000, cluster=c)["odds_ratio"]["all_followers"] for c in (None, alone, pairs))
    assert same == plain and wide != plain
    for name, r in wide.items():
        assert r["log_odds_ratio"] == pytest.approx(plain[name]["log_odds_ratio"], abs=1e-12)
        assert r["se"] == pytest.approx(plain[name]["se"], rel=0.25)          # these segments are independent
    p = rl.segment_sums(x, np.ones(len(x)))
    assert np.allclose(rl.by_cluster(p, pairs)["num"], pd.Series(p["num"]).groupby(p["uid"] // 2, sort=False).sum())
    with pytest.raises(ValueError, match="no cluster"):
        rl.by_cluster(p, alone.iloc[1:])


def test_an_empty_stratum_gives_no_number() -> None:
    x = many().assign(y=0)
    x.loc[0, ["y", "need", "left", "seg_left"]] = [1, 5.0, 8.0, 9.0]
    acc: dict = {}
    rl.collect(acc, x)
    assert rl.result(acc, n_boot=50)["odds_ratio"]["all_followers"]["registered"]["log_odds_ratio"] is None


# ---- need, direction, columns ----------------------------------------------------------------------

def test_need_is_from_the_row_to_a_second_after_the_crossing() -> None:
    rows = pd.DataFrame({"uid": 7, "cutter_id": [3, 3, 3, 4], "t": [2.0, 2.5, 3.0, 2.5], "side": "left", "y": [0, 1, 0, 0]})
    ev = pd.DataFrame({"uid": [7, 7, 7, 8], "object_id": [3, 3, 4, 3], "side": "right", "t_on": [2.5, 9.0, 2.6, 2.6],
                       "t_x": [4.7, 11.0, 5.0, 5.0], "valid": True})
    assert rl.needed(rows, ev)[1] == pytest.approx(4.7 + 1.0 - 2.5) and np.isnan(rl.needed(rows, ev)[[0, 2, 3]]).all()
    for bad in (ev.assign(valid=False), ev.assign(t_on=3.0), ev.assign(t_on=2.49), ev.assign(uid=9), ev.assign(t_on=np.nan)):
        with pytest.raises(ValueError, match="1 cut-ins without"):
            rl.needed(rows, bad)


def test_direction_and_expected_distance_at_the_instants() -> None:
    """The SDC, a vehicle ahead in the same direction and 4 m/s faster, one in the opposite direction and one that turns off by 60
    degrees half way."""
    car = lambda lane, s0, v: synth.VehicleSpec(4.8, 1.9, 1.5, lane=lane, s0=s0, speed=v)          # noqa: E731
    proto, _ = synth.build_scenario(synth.straight_road(length=400.0, n_lanes=2, lane_width=3.5),
                                    [car(0, 20.0, 8.0), car(1, 60.0, 12.0), car(1, 100.0, 8.0), car(0, 150.0, 8.0)], T=101)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    s.heading[2] += np.pi
    s.heading[3, 50:] += np.radians(60.0)
    s.valid[1, 40:46] = False
    rec = pd.DataFrame(at.vehicle_records(s, km.smooth(s))).assign(uid=5)
    assert rec["grid_t"].map(len).eq(21).all() and np.allclose(rec["grid_t"][0], s.timestamps[::5])
    want = np.array([[1] * 21, [1] * 8 + [-1, -1] + [1] * 11, [0] * 21, [1] * 10 + [0] * 11])
    assert (np.stack(rec["with_sdc"]) == want).all()
    e = np.stack(rec["expected_dist"])
    assert np.allclose(e[0], 0.0) and np.allclose(e[2], np.hypot(80.0, 3.5), atol=0.05) and np.isnan(e[1, 8:10]).all()
    assert np.allclose(np.delete(e[1], [8, 9]), np.hypot(np.delete(40.0 + 4.0 * (s.timestamps[::5] + 3.5), [8, 9]), 3.5), atol=0.1)
    ids = s.object_id
    rows = pd.DataFrame({"uid": 5, "t": s.timestamps[[0, 25, 45, 50, 100]], "follower_id": ids[[0, 1, 3, 3, 2]], "cutter_id": ids[[1, 2, 1, 1, 0]]})
    assert ar.with_sdc(rows, rec).tolist() == [True, True, True, False, False]
    got = ar.at_instant(rows, rec, "expected_dist", "cutter")
    assert np.array_equal(got, np.array([e[1, 0], e[2, 5], e[1, 9], e[1, 10], e[0, 20]], dtype=float), equal_nan=True) and np.isnan(got[2])
    for bad in (rows.assign(uid=6), rows.assign(t=rows["t"] + 0.1)):
        with pytest.raises(ValueError, match="no record at their instant"):
            ar.with_sdc(bad, rec)
    with pytest.raises(ValueError, match="no state at their instant"):
        ar.with_sdc(rows.iloc[[2]].assign(follower_id=ids[1], t=s.timestamps[40]), rec)


def test_touch_is_the_time_of_the_attempt_credited_to_the_row() -> None:
    raw = pd.DataFrame({"uid": 1, "t": [1.0, 1.0, 1.5, 1.0], "cutter_id": 7, "side": ["left", "left", "left", "right"], "follower_id": [3, 4, 3, 5],
                        "lane_b": 20, "lag_dist": [12.0, 30.0, 12.0, 9.0]})
    att = pd.DataFrame({"uid": 1, "cutter_id": 7, "side": ["left"], "t_on": 1.2, "corridor_b": [[20, 21]], "t_reach": 2.7, "t_end": 4.0})
    got = ar.touch(raw, raw, att)
    assert got[0] == pytest.approx(1.7) and np.isnan(got[1:]).all()               # the nearest follower, that side, that instant
    assert np.isnan(ar.touch(raw, raw, att.assign(t_on=9.0))).all()


def test_columns_from_the_tables() -> None:
    grid = np.arange(0.0, 20.0, 0.5)
    rec = pd.DataFrame({"uid": 1, "object_id": [1, 2, 3, 10], "length": 4.5, "t_last": 19.9, "run_start": [[0.0]] * 4,
                        "run_end": [[19.9], [19.9], [19.9], [7.2]], "grid_t": [grid] * 4,
                        "with_sdc": [np.ones(40, int), np.ones(40, int), np.zeros(40, int), np.ones(40, int)],
                        "expected_dist": [np.zeros(40)] * 3 + [np.where(grid < 5, 31.0, 60.1)]})
    rows = pd.DataFrame({"uid": 1, "t": [2.0, 2.0, 5.0], "cutter_id": 10, "side": "left", "follower_id": [1, 2, 3], "sdc": [1, 0, 0],
                         "y": [0, 1, 0], "gb": 0, "vb": 1, "db": [0, 2, 3]})
    ev = pd.DataFrame({"uid": [1], "object_id": [10], "t_on": [2.2], "t_x": [4.0], "valid": [True]})
    x = rl.columns(rows, rec, ev)
    assert x["cell"].tolist() == [2, 7, 14] and x["near"].tolist() == [True, True, False] and x["lost"].all()
    assert np.allclose(x["left"], [5.2, 5.2, 2.2]) and np.allclose(x["seg_left"], [17.9, 17.9, 14.9]) and x["touch"].isna().all()
    assert x["need"][1] == pytest.approx(3.0) and x["need"].isna().tolist() == [True, False, True] and x["with_sdc"].tolist() == [True, True, False]
    late = rec.assign(run_end=[[19.9], [19.9], [19.9], [19.0]])
    assert not rl.columns(rows, late, ev)["lost"].any()                       # ends 0.9 s before the segment: with it
    unknown = rec.assign(expected_dist=[np.full(40, np.nan)] * 4)
    assert not rl.columns(rows, unknown, ev, np.ones(3))["near"].any() and (rl.columns(rows, unknown, ev, np.ones(3))["touch"] == 1.0).all()
    with pytest.raises(ValueError, match="does not drive with itself"):
        rl.columns(rows, rec.assign(with_sdc=[np.zeros(40, int)] * 4), ev)
