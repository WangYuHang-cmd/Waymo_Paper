"""womdcut.record_loss: records that end before a cut-in is complete, and the weights that make up for it (deviations D4, V2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import kinematics as km
from womdcut import record_loss as rl
from womdcut import synth
from womdcut.proto_io import parse_scenario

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
    w = np.array([2, 1, 3, 1])
    assert (rl.counts(left, lost, w.astype(float)) == rl.counts(np.repeat(left, w), np.repeat(lost, w))).all()
    for bad in (-0.2, np.nan):
        with pytest.raises(ValueError, match="not on record"):
            rl.counts(np.array([bad]), np.array([False]))


def test_the_curve_finds_the_rate_of_a_constant_loss() -> None:
    rng = np.random.default_rng(1)
    ends, segment = rng.exponential(1 / 0.12, 200_000), rng.uniform(0.0, 20.0, 200_000)
    s = rl.curve(rl.counts(np.minimum(ends, segment), ends < segment))
    assert np.abs(rl.at(s, np.arange(1.0, 7.0)) - np.exp(-0.12 * np.arange(1.0, 7.0))).max() < 0.006


# ---- weights ---------------------------------------------------------------------------------------

def exponential(rates: list[float]) -> np.ndarray:
    return np.exp(-np.outer(rates, np.arange(rl.N + 1) * rl.STEP))


def test_a_cut_in_needs_the_cell_curve_to_the_line_and_the_group_curve_from_there() -> None:
    cells, after = exponential([0.01 * (c + 1) for c in range(rl.CELLS)]), exponential([0.0, 0.1, 0.2, 0.3])
    x = pd.DataFrame({"y": [1, 1, 1, 0, 0, 0], "cell": [0, 7, 17, 17, 6, 0], "group": [0, 1, 3, 3, 1, 0], "need": [4.0, 4.0, 5.0] + [np.nan] * 3,
                      "line": [1.5, 1.5] + [np.nan] * 4, "touch": [1.5, 1.6, np.nan, 2.0, np.nan, -0.01]})
    cut_in, attempt = rl.weights(x, cells, after)
    assert np.allclose(cut_in, [np.exp(0.01 * 1.5), np.exp(0.08 * 1.5 + 0.1 * 2.5), np.exp(0.18 * 5.0), 1, 1, 1], rtol=1e-3)
    assert np.allclose(attempt, [np.exp(0.01 * 1.5), np.exp(0.08 * 1.6), 1, np.exp(0.18 * 2.0), 1, 1.0], rtol=1e-3)
    late = rl.weights(x.assign(line=9.0), cells, after)[0]                      # a line after the need: the need
    assert np.allclose(late[:2], [np.exp(0.04), np.exp(0.32)], rtol=1e-3)


def test_an_event_that_no_record_could_hold_or_without_its_times_is_refused() -> None:
    gone = np.tile(rl.curve(rl.counts(np.array([1.0, 1.0]), np.array([True, True]))), (rl.CELLS, 1))
    x = pd.DataFrame({"y": [1], "cell": 0, "group": 0, "need": 0.8, "line": np.nan, "touch": np.nan})
    assert rl.weights(x, gone, gone[:4])[0].tolist() == [1.0]
    for bad in ({"need": 3.0}, {"need": np.nan}, {"touch": 3.0}):
        with pytest.raises(ValueError, match="without its times"):
            rl.weights(x.assign(**bad), gone, gone[:4])


def test_collect_counts_cells_and_what_follows_the_line() -> None:
    x = pd.DataFrame({"cell": [0, 0, 6, 9, 11], "group": [0, 0, 1, 1, 2], "near": [True, True, True, False, True], "left": [5.0, 2.0, 4.0, 3.0, 1.0],
                      "lost": [False, True, True, True, True], "touch": [1.0, np.nan, 3.0, 1.0, 1.5]})
    acc: dict = {}
    for part in (x[:2], x[2:]):
        rl.collect(acc, part)
    assert acc["ends"].sum(axis=(1, 2)).nonzero()[0].tolist() == [0, 6, 9, 11] and acc["ends"][:, 0].sum() == 5
    assert acc["after"][:, 0].sum(axis=1).tolist() == [1, 1, 0, 0]              # not the row that is not near, nor one lost before the line
    assert acc["after"][0, 0, 40] == 1 and acc["after"][1, 1, 10] == 1 and acc["after"][0, 1].sum() == 0
    s = rl.summary(acc)
    assert s["rows"] == {"sdc": {"all": 2, "near": 2}, "human_beside_sdc": {"all": 2, "near": 1}, "human_with_sdc": {"all": 1, "near": 1},
                         "human_other_direction": {"all": 0, "near": 0}}
    assert s["still_on_record"]["sdc"]["near"][:3] == [1.0, 1.0, 0.5] and s["still_on_record"]["human_other_direction"]["all"] is None
    assert s["after_touching_the_line"]["human_beside_sdc"] == {"attempts": 1, "still_on_record": [1.0] + [0.0] * 5}


# ---- the rows --------------------------------------------------------------------------------------

def test_need_is_from_the_row_to_a_second_after_the_crossing_and_line_to_the_touch() -> None:
    rows = pd.DataFrame({"uid": 7, "cutter_id": [3, 3, 3, 4], "t": [2.0, 2.5, 3.0, 2.5], "side": "left", "y": [0, 1, 0, 0]})
    ev = pd.DataFrame({"uid": [7, 7, 7, 8], "object_id": [3, 3, 4, 3], "side": "right", "t_on": [2.5, 9.0, 2.6, 2.6],
                       "t_touch": [3.9, 10.0, 3.0, 3.0], "t_x": [4.7, 11.0, 5.0, 5.0], "valid": True})
    need, line = rl.needed(rows, ev)
    assert need[1] == pytest.approx(4.7 + 1.0 - 2.5) and line[1] == pytest.approx(3.9 - 2.5)
    assert np.isnan(need[[0, 2, 3]]).all() and np.isnan(line[[0, 2, 3]]).all()
    assert np.isnan(rl.needed(rows, ev.assign(t_touch=np.nan))[1]).all()
    for bad in (ev.assign(valid=False), ev.assign(t_on=3.0), ev.assign(t_on=2.49), ev.assign(uid=9), ev.assign(t_on=np.nan)):
        with pytest.raises(ValueError, match="1 cut-ins without"):
            rl.needed(rows, bad)


def test_direction_place_and_expected_distance_at_the_instants() -> None:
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
    e, lon, lat = (np.stack(rec[c]) for c in ("expected_dist", "place_lon", "place_lat"))
    assert np.allclose(e[0], 0.0) and np.allclose(e[2], np.hypot(80.0, 3.5), atol=0.05) and np.isnan(e[1, 8:10]).all()
    ahead = np.delete(40.0 + 4.0 * s.timestamps[::5], [8, 9])
    assert np.allclose(np.delete(e[1], [8, 9]), np.hypot(ahead + 14.0, 3.5), atol=0.1)
    assert (lon[0] == 0).all() and (lat[0] == 0).all() and np.isnan(lon[1, 8:10]).all() and np.isnan(lat[1, 8:10]).all()
    assert np.allclose(np.delete(lon[1], [8, 9]), ahead, atol=0.05) and np.allclose(lon[2], 80.0, atol=0.05) and np.allclose(lon[3], 130.0, atol=0.05)
    left = np.sign(lat[1, 0])
    assert np.allclose(np.delete(lat[1], [8, 9]), left * 3.5, atol=0.05) and np.allclose(lat[3], 0.0, atol=0.05)
    turned = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    turned.heading[0] += np.pi / 2                                          # the SDC faces to its left: what was ahead is to its right
    r = at.vehicle_records(turned, km.smooth(turned))
    assert np.allclose(r[2]["place_lat"], -80.0, atol=0.05) and np.allclose(r[2]["place_lon"], left * 3.5, atol=0.05)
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


def test_tries_are_those_of_the_attempt_credited_to_the_row() -> None:
    raw = pd.DataFrame({"uid": 1, "t": [1.0, 1.0, 1.5, 1.0], "cutter_id": 7, "side": ["left", "left", "left", "right"], "follower_id": [3, 4, 3, 5],
                        "lane_b": 20, "lag_dist": [12.0, 30.0, 12.0, 9.0]})
    att = pd.DataFrame({"uid": 1, "cutter_id": 7, "side": ["left"], "t_on": 1.2, "corridor_b": [[20, 21]], "t_reach": 2.7, "t_end": 4.0, "reach_max": 0.6})
    got = ar.tries(raw, raw, att)
    assert got["touch"][0] == pytest.approx(1.7) and got["reach"][0] == 0.6           # the nearest follower, that side, that instant
    assert got["touch"][1:].isna().all() and got["reach"][1:].isna().all() and got["inside"].tolist() == [False, False, True, False]
    assert ar.tries(raw, raw, att.assign(t_on=9.0))["touch"].isna().all()


def test_columns_from_the_tables() -> None:
    grid = np.arange(0.0, 20.0, 0.5)
    ones, zeros = np.ones(40, int), np.zeros(40, int)
    rec = pd.DataFrame({"uid": 1, "object_id": [1, 2, 3, 4, 10], "length": 4.5, "t_last": 19.9, "run_start": [[0.0]] * 5,
                        "run_end": [[19.9]] * 4 + [[7.2]], "grid_t": [grid] * 5, "with_sdc": [ones, ones, zeros, ones, ones],
                        "expected_dist": [np.zeros(40)] * 4 + [np.where(grid < 5, 31.0, 60.1)],
                        "place_lon": [np.zeros(40), np.full(40, -15.0), np.full(40, 3.0), np.full(40, -15.1), np.full(40, 20.0)],
                        "place_lat": [np.zeros(40), np.full(40, 1.5), np.full(40, 3.5), np.full(40, -3.5), np.zeros(40)]})
    rows = pd.DataFrame({"uid": 1, "t": [2.0, 2.0, 5.0, 2.0, 5.0], "cutter_id": 10, "side": "left", "follower_id": [1, 2, 3, 4, 2],
                         "sdc": [1, 0, 0, 0, 0], "y": [0, 1, 0, 0, 0], "gb": 0, "vb": 1, "junction": 0})
    ev = pd.DataFrame({"uid": [1], "object_id": [10], "t_on": [2.2], "t_touch": [3.1], "t_x": [4.0], "valid": [True]})
    none = pd.DataFrame({"touch": np.full(5, np.nan), "reach": np.nan, "inside": False})
    x = rl.columns(rows, rec, ev, none)
    assert x["group"].tolist() == [0, 1, 3, 2, 1] and x["cell"].tolist() == [2, 7, 19, 12, 9]
    assert x["near"].tolist() == [True, True, False, True, False] and x["lost"].all() and x["lon"].tolist() == [0.0, -15.0, 3.0, -15.1, -15.0]
    assert x["lat"].tolist() == [0.0, 1.5, 3.5, -3.5, 1.5]
    own = rec.assign(place_lat=[np.zeros(40), np.full(40, -1.49), *rec["place_lat"][2:]])                  # close along the road, but in the SDC's lane
    assert rl.columns(rows, own, ev, none)["group"].tolist() == [0, 2, 3, 2, 2]
    for expected, near, band in ((14.9, True, 0), (15.0, True, 1), (29.9, True, 1), (30.0, True, 2), (45.0, True, 3), (60.0, True, 3), (60.01, False, 4)):
        q = rl.columns(rows, rec.assign(expected_dist=[np.full(40, expected)] * 5), ev, none)
        assert (q["near"] == near).all() and (q["cell"] % len(rl.DISTANCES) == band).all()
    assert np.allclose(x["left"], [5.2, 5.2, 2.2, 5.2, 2.2]) and np.allclose(x["seg_left"], [17.9, 17.9, 14.9, 17.9, 14.9])
    assert x["need"][1] == pytest.approx(3.0) and x["line"][1] == pytest.approx(1.1) and x["need"].notna().sum() == 1
    late = rec.assign(run_end=[[19.9]] * 4 + [[19.0]])
    assert not rl.columns(rows, late, ev, none)["lost"].any()                       # ends 0.9 s before the segment: with it
    unknown = rl.columns(rows, rec.assign(expected_dist=[np.full(40, np.nan)] * 5), ev, none.assign(touch=1.0, reach=0.4, inside=True))
    assert not unknown["near"].any() and (unknown["touch"] == 1.0).all() and (unknown["reach"] == 0.4).all() and unknown["inside"].all()
    for bad in ({"with_sdc": [zeros] * 5}, {"place_lon": [np.full(40, 1.0)] * 5}, {"place_lat": [np.full(40, 1.0)] * 5}):
        with pytest.raises(ValueError, match="not in its own place"):
            rl.columns(rows, rec.assign(**bad), ev, none)


# ---- gaps found by single changes of the code (to be appended to tests/test_record_loss.py) ---------------------------------

def _all_ahead_of_the_sdc(expected: list[float], run_end: float = 7.2) -> pd.DataFrame:
    """columns() of one row per cutter in front of the SDC (object 1), whose expected distances from it are given."""
    n, grid = len(expected), np.arange(0.0, 20.0, 0.5)
    rec = pd.DataFrame({"uid": 1, "object_id": [1, *range(10, 10 + n)], "length": 4.5, "t_last": 19.9, "run_start": [[0.0]] * (n + 1),
                        "run_end": [[19.9]] + [[run_end]] * n, "grid_t": [grid] * (n + 1), "with_sdc": [np.ones(40, int)] * (n + 1),
                        "expected_dist": [np.zeros(40)] + [np.full(40, e) for e in expected], "place_lon": [np.zeros(40)] + [np.full(40, 20.0)] * n, "place_lat": [np.zeros(40)] * (n + 1)})
    rows = pd.DataFrame({"uid": 1, "t": 2.0, "cutter_id": np.arange(10, 10 + n), "side": "left", "follower_id": 1, "sdc": 1, "y": 0, "gb": 0,
                         "vb": 1, "junction": 0})
    ev = pd.DataFrame({"uid": [1], "object_id": [10], "t_on": [9.0], "t_touch": [9.5], "t_x": [10.0], "valid": [True]})
    return rl.columns(rows, rec, ev, pd.DataFrame({"touch": np.full(n, np.nan), "reach": np.nan, "inside": False}))


def test_the_bands_of_the_expected_distance() -> None:
    x = _all_ahead_of_the_sdc([0.0, 14.9, 15.1, 29.9, 30.1, 44.9, 45.1, 60.0, 60.1])
    assert x["cell"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4] and x["near"].tolist() == [True] * 8 + [False]


def test_a_record_that_ends_one_second_before_the_segment_is_lost() -> None:
    assert _all_ahead_of_the_sdc([10.0], run_end=18.9)["lost"].all() and not _all_ahead_of_the_sdc([10.0], run_end=19.0)["lost"].any()


def test_the_near_curve_leaves_the_far_rows_out() -> None:
    x = pd.DataFrame({"cell": [6, 9, 9], "group": 1, "near": [True, False, False], "left": [8.0, 1.0, 1.0], "lost": True, "touch": np.nan})
    acc: dict = {}
    rl.collect(acc, x)
    got = rl.summary(acc)["still_on_record"]["human_beside_sdc"]
    assert got["near"] == [1.0] * 6 and got["all"][1] < 0.5


def test_tries_among_several_attempts() -> None:
    raw = pd.DataFrame({"uid": 1, "t": [1.0, 1.0, 1.5], "cutter_id": 7, "side": "left", "follower_id": [3, 4, 3], "lane_b": 20, "lag_dist": [12.0, 30.0, 12.0]})
    att = pd.DataFrame({"uid": 1, "cutter_id": [8, 7, 7], "side": "left", "t_on": [1.2, 1.0, 1.3], "corridor_b": [[20]] * 3, "t_reach": [9.0, 2.7, 3.3],
                        "t_end": [2.0, 1.2, 1.5], "reach_max": [0.9, 0.6, 0.2]})                       # the first has no row of its cutter
    got = ar.tries(raw, raw, att)
    assert len(got) == 3 and got["touch"][0] == pytest.approx(1.7) and got["reach"][0] == 0.6 and got["touch"][1:].isna().all()
    assert got["inside"].tolist() == [False, False, True]                              # not at its onset, but at its last instant
    assert ar.tries(raw[1:], raw, att)["touch"].isna().all()                             # the nearest follower is not among the rows


def test_the_first_of_two_lane_changes_in_the_same_half_second() -> None:
    rows = pd.DataFrame({"uid": 7, "cutter_id": [3], "t": [2.5], "side": "left", "y": [1]})
    ev = pd.DataFrame({"uid": 7, "object_id": 3, "side": "left", "t_on": [2.9, 2.6], "t_touch": [5.0, 3.9], "t_x": [6.0, 4.7], "valid": True})
    need, line = rl.needed(rows, ev)
    assert need[0] == pytest.approx(4.7 + 1.0 - 2.5) and line[0] == pytest.approx(3.9 - 2.5)
