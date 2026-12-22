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


# ---- the weights undo what the loss does -----------------------------------------------------------

def world(true_or: float, loss: dict[tuple[int, bool], float], n_seg: int, seed: int) -> pd.DataFrame:
    """Rows of `n_seg` segments (one stratum each) as columns() gives them. Row by row: the cutter is lost at a constant rate
    that depends on the follower's kind and direction, cut-ins start at random, and one is seen only if the record lasts long enough."""
    rng = np.random.default_rng(seed)
    n = 60 * n_seg
    uid = np.repeat(np.arange(n_seg), 60)
    sdc = (np.tile(np.arange(60), n_seg) < 12).astype(int)
    with_sdc = (sdc == 1) | (rng.random(n) < 0.45)
    p0 = np.repeat(rng.uniform(0.01, 0.05, n_seg), 60)
    odds = p0 / (1 - p0) * np.where(sdc == 1, true_or, 1.0)
    cut_in, need = rng.random(n) < odds / (1 + odds), rng.uniform(2.3, 5.5, n)
    rate = np.select([sdc == 1, with_sdc], [loss[1, True], loss[0, True]], loss[0, False])
    end, seg_left = rng.exponential(1 / rate), rng.uniform(6.0, 20.0, n)
    left = np.minimum(end, seg_left)
    y = (cut_in & (left >= need)).astype(int)
    x = pd.DataFrame({"uid": uid, "gb": 1, "vb": 1, "db": 0, "sdc": sdc, "y": y, "with_sdc": with_sdc,
                      "left": left, "seg_left": seg_left, "need": np.where(y == 1, need, np.nan)})
    return x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S, cell=np.where(sdc == 1, 0, np.where(with_sdc, 1, 2)) * rl.N_DB)


@pytest.mark.parametrize("true_or", [1.0, 1.5])
def test_the_weights_undo_a_loss_that_differs_between_the_followers(true_or: float) -> None:
    x = world(true_or, {(1, True): 0.03, (0, True): 0.04, (0, False): 0.18}, 6000, seed=3)
    acc: dict = {}
    rl.collect(acc, x)
    r = rl.result(acc, n_boot=400)
    o = {who: {k: v["odds_ratio"] for k, v in d.items()} for who, d in r["odds_ratio"].items()}
    se = r["odds_ratio"]["all_followers"]["weighted"]["se"]
    assert o["all_followers"]["registered"] > 1.2 * true_or                       # what the loss alone creates
    assert abs(math.log(o["all_followers"]["weighted"] / true_or)) < 2.5 * se < 0.12
    assert abs(math.log(o["followers_with_sdc"]["weighted"] / true_or)) < 0.15
    assert r["weight"]["hdv"]["mean"] > 1.25 > r["weight"]["sdc"]["mean"] > 1.05
    a = r["after_cut_in"]["hdv"]                                                   # the loss has nothing to do with the cut-in
    assert abs(a["still_on_record"] - a["expected"]) < 3 * math.sqrt(0.25 / a["cut_ins"])


def test_no_loss_no_change() -> None:
    x = world(1.4, {(1, True): 1e-9, (0, True): 1e-9, (0, False): 1e-9}, 300, seed=4)
    acc: dict = {}
    rl.collect(acc, x)
    r = rl.result(acc, n_boot=200)
    o = r["odds_ratio"]["all_followers"]
    assert o["weighted"] == o["registered"] and r["weight"]["hdv"] == {"mean": 1.0, "max": 1.0}
    assert r["still_on_record"]["human_other_direction"] == [1.0] * 6


def test_a_weight_of_two_is_two_rows() -> None:
    rng = np.random.default_rng(5)
    x = world(1.2, {(1, True): 0.05, (0, True): 0.05, (0, False): 0.05}, 80, seed=5).assign(db=rng.integers(0, 3, 80 * 60))
    w = rng.integers(1, 4, len(x))
    twice = x.loc[x.index.repeat(w)]
    left, lost = x["left"].to_numpy(), x["lost"].to_numpy()
    assert (rl.counts(left, lost, w.astype(float)) == rl.counts(np.repeat(left, w), np.repeat(lost, w))).all()
    for keys in ((), ("db",)):
        a, b = rl.segment_sums(x, w.astype(float), keys), rl.segment_sums(twice, np.ones(len(twice)), keys)
        assert (a["uid"] == b["uid"]).all() and np.allclose(a["num"], b["num"]) and np.allclose(a["den"], b["den"])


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
                      "left": left, "seg_left": seg_left, "need": np.where(y, 5.0, np.nan)}).sort_values("uid", ignore_index=True)
    x = x.assign(db=np.digitize(x["sdc_dist"], s46.DIST_BANDS), gb=np.digitize(x["lag_gap"], s46.GAP_CUTS),
                 vb=np.digitize(x["v_c"], s46.SPEED_CUTS), lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S)
    return x.assign(cell=np.where(x["sdc"] == 1, 0, np.where(x["with_sdc"], 1, 2)) * rl.N_DB + x["db"])


def test_registered_is_h1_as_s46_computes_it() -> None:
    x = many()
    acc: dict = {}
    for u in (x["uid"] < 70, x["uid"] >= 70):
        rl.collect(acc, x[u])
    whole: dict = {}
    rl.collect(whole, x)
    r = rl.result(acc, n_boot=2000)
    assert r == rl.result(whole, n_boot=2000) and acc["segments"] == x["uid"].nunique()
    for who, d in (("all_followers", x), ("followers_with_sdc", x[x["with_sdc"]])):
        for name, keys in (("registered", ()), ("registered_and_sdc_distance", ("db",))):
            got, want = r["odds_ratio"][who][name], s46.odds([s46.mh_segments(d, keys)], keys)
            assert got["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"], abs=1e-12)
            assert got["cut_ins_in_those_strata"] == want["cut_ins_in_those_strata"]
            assert got["se"] == pytest.approx(want["se"], rel=0.08)            # other draws, the same bootstrap
    assert len(pd.concat(acc["rows"])) < 0.8 * len(x)
    assert sum(r["rows"].values()) == len(x) and r["rows"]["sdc"] == int(x["sdc"].sum())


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


def test_who_drives_with_the_sdc() -> None:
    """A vehicle ahead in the same direction, one in the opposite direction and one that turns off by 60 degrees half way."""
    car = lambda lane, s0: synth.VehicleSpec(4.8, 1.9, 1.5, lane=lane, s0=s0, speed=8.0)          # noqa: E731
    proto, _ = synth.build_scenario(synth.straight_road(length=400.0, n_lanes=2), [car(0, 20.0), car(1, 60.0), car(1, 100.0), car(0, 150.0)], T=101)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    s.heading[2] += np.pi
    s.heading[3, 50:] += np.radians(60.0)
    s.valid[1, 40:46] = False
    rec = pd.DataFrame(at.vehicle_records(s, km.smooth(s))).assign(uid=5)
    assert rec["grid_t"].map(len).eq(21).all() and np.allclose(rec["grid_t"][0], s.timestamps[::5])
    want = np.array([[1] * 21, [1] * 8 + [-1, -1] + [1] * 11, [0] * 21, [1] * 10 + [0] * 11])
    assert (np.stack(rec["with_sdc"]) == want).all()
    ids = s.object_id
    rows = pd.DataFrame({"uid": 5, "t": s.timestamps[[0, 25, 45, 50, 100]], "follower_id": ids[[0, 1, 3, 3, 2]], "cutter_id": ids[[1, 2, 1, 1, 0]]})
    assert ar.with_sdc(rows.drop(index=2), rec).tolist() == [True, True, False, False]
    assert ar.with_sdc(rows.iloc[[0, 1, 3]], rec, "cutter").tolist() == [True, False, True]
    for bad in (rows.assign(uid=6), rows.assign(t=rows["t"] + 0.1), rows.iloc[[2]].assign(follower_id=ids[1], t=s.timestamps[40])):
        with pytest.raises(ValueError, match="no state"):
            ar.with_sdc(bad, rec)


def test_columns_from_the_tables() -> None:
    grid = np.arange(0.0, 20.0, 0.5)
    rec = pd.DataFrame({"uid": 1, "object_id": [1, 2, 3, 10], "length": 4.5, "t_last": 19.9, "run_start": [[0.0]] * 4,
                        "run_end": [[19.9], [19.9], [19.9], [7.2]], "grid_t": [grid] * 4,
                        "with_sdc": [np.ones(40, int), np.ones(40, int), np.zeros(40, int), np.ones(40, int)]})
    rows = pd.DataFrame({"uid": 1, "t": [2.0, 2.0, 5.0], "cutter_id": 10, "side": "left", "follower_id": [1, 2, 3], "sdc": [1, 0, 0],
                         "y": [0, 1, 0], "gb": 0, "vb": 1, "db": [0, 2, 3]})
    ev = pd.DataFrame({"uid": [1], "object_id": [10], "t_on": [2.2], "t_x": [4.0], "valid": [True]})
    x = rl.columns(rows, rec, ev)
    assert x["cell"].tolist() == [0, 6, 11] and x["lost"].all() and np.allclose(x["left"], [5.2, 5.2, 2.2])
    assert np.allclose(x["seg_left"], [17.9, 17.9, 14.9]) and x["need"][1] == pytest.approx(3.0) and x["with_sdc"].tolist() == [True, True, False]
    late = rec.assign(run_end=[[19.9], [19.9], [19.9], [19.0]])
    assert not rl.columns(rows, late, ev)["lost"].any()                       # ends 0.9 s before the segment: with it
    with pytest.raises(ValueError, match="does not drive with itself"):
        rl.columns(rows, rec.assign(with_sdc=[np.zeros(40, int)] * 4), ev)
