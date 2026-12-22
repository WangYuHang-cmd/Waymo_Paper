"""womdcut.attempts on scripted moves with known geometry: completed, aborted, too small, cut short, on straight and curved
roads, to both sides; and womdcut.attempt_rows (credits, the risk-set exclusion, records) on the opportunity rows."""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import gaps, synth
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import opportunity as op
from womdcut.proto_io import parse_scenario
from womdcut.scenario import FLAG_LEN_MISMATCH

HALF_LANE = 0.5 * 3.7
EARLY = 0.35                    # s, the wide smoothing kernel sees the onset of a quick move this much before its start
SDC, CAR, OTHER = 0, 1, 2       # track indices of scripted()
ROADS = {"straight": lambda: synth.straight_road(n_lanes=3, length=420.0),
         "joints": lambda: synth.straight_road(n_lanes=3, length=420.0, n_segments=7),       # a joint every 5 s
         "curve_left": lambda: synth.curved_road(turn="left", arc_length=420.0),
         "curve_right": lambda: synth.curved_road(turn="right", arc_length=420.0)}


def step(t: np.ndarray, start: float, duration: float) -> np.ndarray:
    """0 -> 1 between start and start + duration (quintic, as synth's lane changes)."""
    q = np.clip((t - start) / duration, 0.0, 1.0)
    return 10 * q ** 3 - 15 * q ** 4 + 6 * q ** 5


def bump(t: np.ndarray, start: float, out: float, hold: float, back: float) -> np.ndarray:
    """0 -> 1 -> 0: away within `out` s from `start`, there for `hold` s, back within `back` s."""
    return step(t, start, out) - step(t, start + out + hold, back)


def scripted(offset, road: str = "straight", side: str = "left", T: int = 151, width: float = 1.9, last: int | None = None,
             first: int = 0, behind: float = 20.0):
    """Scenario in which track CAR drives at 12 m/s along the middle lane of three with the lateral offset offset(t) (m,
    towards `side`); the SDC follows at 12 m/s, `behind` m behind, in the neighbour lane on that side, and track OTHER
    30 m behind in the neighbour lane on the other side. `first`, `last`: first and last valid step of CAR."""
    r = ROADS[road]()
    sign = at.SIGN[side]
    cars = [synth.VehicleSpec(5.2, 2.3, 2.3, lane=0 if side == "left" else 2, s0=40.0 - behind, speed=12.0),
            synth.VehicleSpec(4.6, width, 1.5, lane=1, s0=40.0, speed=12.0, valid_from=first, valid_to=last),
            synth.VehicleSpec(4.8, 1.9, 1.5, lane=2 if side == "left" else 0, s0=10.0, speed=12.0)]
    proto, _ = synth.build_scenario(r, cars, T=T)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    t = s.timestamps
    x, y, _, _ = r.to_global(1, 40.0 + 12.0 * t, sign * offset(t))
    v = np.stack([np.gradient(x, t), np.gradient(y, t)], axis=-1)
    on = s.valid[CAR]
    s.xyz[CAR, on, :2] = (np.stack([x, y], axis=-1) - s.origin[:2])[on]
    s.vel[CAR, on] = v[on]
    s.heading[CAR, on] = np.arctan2(v[:, 1], v[:, 0])[on]
    return s


def run(s):
    """(attempts, excursions, events, opportunity rows) of a scenario."""
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    ev = lc.detect(s, g, k, a)
    changes = [{**e, "lag_track": gaps.measure(s, g, k, a, e, anchors=("t_x",))["lag_track"]} for e in ev if e["valid"]]
    rows = op.rows(s, g, k, a, changes, keep_other=1.0)
    return at.attempts(s, g, k, a, ev), at.excursions(s, g, k, a, ev), ev, rows


def of(rows: list[dict], track: int = CAR) -> list[dict]:
    return [r for r in rows if r["cutter_track"] == track]


# ---- completed ---------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("road", list(ROADS))
def test_a_completed_change_is_one_attempt_with_the_onset_of_its_lane_change(road: str, side: str) -> None:
    s = scripted(lambda t: 3.7 * step(t, 4.0, 4.0), road, side)
    got, _, events, _ = run(s)
    ev = next(e for e in events if e["track_index"] == CAR)
    assert ev["valid"] and len(of(got)) == 1
    x = of(got)[0]
    assert (x["outcome"], x["side"], x["event"]) == ("completed", side, events.index(ev))
    assert (x["lane_a"], x["lane_b"]) == (ev["lane_from"], ev["lane_to"]) and x["lane_b"] in x["corridor_b"]
    assert x["t_on"] == pytest.approx(ev["t_on"], abs=1e-9)          # a move without a pause: the same onset
    assert 4.0 < x["t_on"] < 4.6 and x["t_end"] == ev["t_x"] == pytest.approx(6.0, abs=0.05)
    assert x["t_reach"] == pytest.approx(ev["t_touch"], abs=0.1)
    assert x["move"] == pytest.approx(HALF_LANE, abs=0.06) and x["v_c"] == pytest.approx(12.0, abs=0.2)
    assert not x["cutter_is_sdc"] and x["cutter_id"] == s.object_id[CAR]


def test_a_pause_on_the_line_keeps_the_first_onset() -> None:
    # over the line by 0.3 m at 4 s, still for 2.5 s, then across: the lane change starts after the pause for detect
    got, _, events, _ = run(scripted(lambda t: 1.2 * step(t, 2.0, 2.0) + 2.5 * step(t, 6.5, 3.0), T=181))
    ev = next(e for e in events if e["track_index"] == CAR)
    x, = of(got)
    assert ev["valid"] and x["outcome"] == "completed"
    assert 2.0 - EARLY < x["t_on"] < 2.5 and 6.5 - EARLY < ev["t_on"] < 7.2 and x["t_reach"] < 4.2


# ---- aborted -----------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("road", list(ROADS))
def test_an_aborted_move_is_one_returned_attempt(road: str, side: str) -> None:
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0), road, side)
    got, _, events, _ = run(s)
    assert not any(e["track_index"] == CAR for e in events)
    x, = of(got)
    assert (x["outcome"], x["side"], x["event"]) == ("returned", side, -1)
    assert 4.0 - EARLY < x["t_on"] < 4.5 < x["t_reach"] < x["t_peak"] < x["t_end"] < 9.0
    assert x["reach_max"] == pytest.approx(1.2 + 0.95 - HALF_LANE, abs=0.05)      # corner 0.3 m over the line
    assert x["move"] == pytest.approx(1.2, abs=0.08)
    # the reach of the box, tilted by the lateral speed: the way back ends later than the centre's distance says
    t = np.linspace(4.0, 9.0, 50001)
    d = 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0)
    psi = np.arctan2(np.gradient(d, t), 12.0)
    over = t[d - HALF_LANE + 2.3 * np.abs(np.sin(psi)) + 0.95 * np.cos(psi) >= 0]
    assert (x["t_reach"], x["t_end"]) == pytest.approx((over[0], over[-1]), abs=0.08)


def test_two_moves_apart_are_two_attempts_with_their_own_onsets() -> None:
    got, _, _, _ = run(scripted(lambda t: 1.3 * (bump(t, 2.0, 1.5, 0.5, 1.5) + bump(t, 8.0, 1.5, 0.5, 1.5)), T=181))
    a, b = of(got)
    assert a["outcome"] == b["outcome"] == "returned"
    assert 2.0 - EARLY < a["t_on"] < 2.5 and 8.0 - EARLY < b["t_on"] < 8.5 and a["t_end"] < b["t_on"]


def test_runs_less_than_half_a_second_apart_are_one() -> None:
    t = np.arange(30) * 0.1 + np.where(np.arange(30) % 2, 0.004, 0.0)              # jitter of a few ms
    over = np.zeros(30, dtype=bool)
    over[[3, 4, 5, 9, 10]] = True                                                  # 0.4 s apart: one
    assert at._runs(t, over, at.JOIN_S) == [(3, 10)]
    over[[9]] = False                                                              # 0.5 s apart: two
    assert at._runs(t, over, at.JOIN_S) == [(3, 5), (10, 10)]
    assert at._runs(t, np.zeros(30, dtype=bool), at.JOIN_S) == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_centre_that_crosses_and_comes_back_is_crossed_other(side: str) -> None:
    # 0.35 m beyond the line for less than a second: the lane association stays on A, no lane change
    got, _, events, _ = run(scripted(lambda t: 2.2 * bump(t, 3.0, 1.5, 0.0, 1.5), side=side))
    assert not any(e["track_index"] == CAR for e in events)
    x, = of(got)
    assert (x["outcome"], x["side"], x["event"]) == ("crossed_other", side, -1)


def test_a_change_that_moves_less_than_two_metres_is_crossed_other() -> None:
    got, _, events, _ = run(scripted(lambda t: 1.97 * step(t, 4.0, 3.0)))          # 0.12 m beyond the line, and stays
    ev = next(e for e in events if e["track_index"] == CAR)
    assert not ev["valid"] and ev["shift_m"] < lc.MIN_SHIFT
    x, = of(got)
    assert x["outcome"] == "crossed_other" and events[x["event"]] is ev


def test_after_a_change_the_corner_left_over_the_line_is_no_attempt_back() -> None:
    got, exc, _, _ = run(scripted(lambda t: 3.7 * step(t, 4.0, 4.0)))
    back = [x for x in of(exc) if x["side"] == "right"]
    assert len(back) == 1 and np.isnan(back[0]["t_on"]) and [x["side"] for x in of(got)] == ["left"]


# ---- not an attempt ----------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
def test_a_drift_that_does_not_reach_the_line_is_nothing(side: str) -> None:
    got, exc, _, _ = run(scripted(lambda t: 0.3 * step(t, 4.0, 3.0), side=side))
    assert of(got) == [] and of(exc) == []


def test_a_wide_vehicle_that_drifts_over_the_line_moves_too_little() -> None:
    # 2.6 m wide, 0.35 m off the centre: corner 0.2 m short of the line; a drift of 0.35 m puts it 0.15 m over it
    got, exc, _, _ = run(scripted(lambda t: 0.35 + 0.35 * bump(t, 5.0, 2.0, 1.0, 2.0), width=2.6))
    x, = of(exc)
    assert x["outcome"] == "returned" and 0 < x["reach_max"] < 0.25 and 0.2 < x["move"] < at.MIN_MOVE
    assert of(got) == []


def test_a_record_that_starts_over_the_line_has_no_onset() -> None:
    got, exc, _, _ = run(scripted(lambda t: 1.3 - 1.3 * step(t, 3.0, 2.0)))
    assert of(got) == []
    x, = of(exc)
    assert np.isnan(x["t_on"]) and x["outcome"] == "returned"


# ---- the record ends ---------------------------------------------------------------------------

def crossing_step(offset) -> int:
    """First step with the centre beyond the line."""
    return int(np.argmax(offset(np.arange(151) * 0.1) > HALF_LANE))


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_track_that_ends_just_after_the_crossing_is_crossed_lost(side: str) -> None:
    def offset(t):
        return 3.7 * step(t, 3.0, 3.0)

    s = scripted(offset, side=side, last=crossing_step(offset) + 4)                # 0.4 s after the crossing
    got, _, events, _ = run(s)
    ev = next(e for e in events if e["track_index"] == CAR)
    assert not ev["valid"] and ev["went_to"] == "none" and ev["dwell_after_s"] < lc.DWELL_S
    x, = of(got)
    assert x["outcome"] == "crossed_lost" and x["t_end"] == pytest.approx(4.5, abs=0.06)
    s = scripted(offset, side=side, last=crossing_step(offset) + 15)               # 1.5 s after it: completed
    assert [x["outcome"] for x in of(run(s)[0])] == ["completed"]


def test_a_track_that_ends_before_the_crossing_is_unresolved() -> None:
    def offset(t):
        return 3.7 * step(t, 3.0, 3.0)

    s = scripted(offset, last=crossing_step(offset) - 3)
    got, _, events, _ = run(s)
    assert not any(e["track_index"] == CAR for e in events)
    x, = of(got)
    assert x["outcome"] == "unresolved" and x["t_end"] == pytest.approx(s.timestamps[crossing_step(offset) - 3], abs=0.02)


@pytest.mark.parametrize(("event", "want"), [
    ({"valid": True}, "completed"),
    ({"went_to": "none", "dwell_after_s": 0.4}, "crossed_lost"),
    ({"went_to": "lane", "dwell_after_s": 0.4}, "crossed_other"),                  # left B itself
    ({"went_to": "off", "dwell_after_s": 0.4}, "crossed_other"),
    ({"went_to": "none", "dwell_after_s": 0.4, "shift_m": 1.4}, "crossed_other"),
    ({"went_to": "none", "dwell_after_s": 0.4, "dwell_before_s": 0.5}, "crossed_other"),
    ({"went_to": "none", "dwell_after_s": 0.4, "reversing_x": True}, "crossed_other"),
    ({"went_to": "none", "dwell_after_s": 3.0}, "crossed_other")])                 # not the record's end
def test_only_the_dwell_cut_by_the_record_makes_a_change_lost(event: dict, want: str) -> None:
    base = {"valid": False, "t_x": 5.0, "dwell_before_s": 3.0, "dwell_after_s": 3.0, "reversing_x": False, "shift_m": 3.7,
            "went_to": "none", "came_from": "none"}
    assert at.event_outcome({**base, **event}) == want


# ---- which lane is B --------------------------------------------------------------------------------

def test_the_neighbour_with_the_longest_range_goes_first() -> None:
    g = SimpleNamespace(xy=np.zeros((20, 2)), pt_start=np.array([0, 10]), n_pts=np.array([10, 10]),
                        nb_lane=np.array([0, 0, 0, 1]), nb_side=np.array([0, 0, 1, 1]), nb_other=np.array([5, 6, 7, 8]),
                        nb_self_start=np.array([0, 0, 4, 9]), nb_self_end=np.array([5, 8, 6, 9]))
    tab = at.neighbour_table(g)
    assert tab[:10, 0].tolist() == [6] * 10                                       # 0-8 beats 0-5, and + 2 points
    assert tab[:10, 1].tolist() == [-1, -1, 7, 7, 7, 7, 7, 7, 7, -1]              # 4-6, widened by 2 on both ends
    assert tab[10:, 1].tolist() == [-1] * 7 + [8] * 3 and (tab[10:, 0] == -1).all()     # never past the lane's ends
    g.nb_self_start, g.nb_self_end = np.array([0, 4, 4, 9]), np.array([3, 9, 6, 9])
    assert at.neighbour_table(g)[:10, 0].tolist() == [5] * 4 + [6] * 6            # a range proper beats a widened longer one


def _follow(lane_b: list[int], lane: list[int], linked: set[tuple[int, int]], metres: float = 1.0) -> tuple[list, list]:
    """(lane_b, chain) on the left of one vehicle that drives `metres` per step, after following B over the joints."""
    corr = np.eye(10, dtype=bool)
    for a, b in linked:
        corr[a, b] = corr[b, a] = True
    b = np.full((1, len(lane_b), 2), -1, dtype=np.int32)
    b[0, :, 0] = lane_b
    stay = np.where(np.array(lane) >= 0, 0, -1)[None]
    pos = np.stack([np.arange(len(lane_b)) * metres, np.zeros(len(lane_b))], axis=-1)[None]
    at._keep_neighbour_over_joints(b, stay, corr, pos)
    return b[0, :, 0].tolist(), at._chains(b, stay, corr)[0, :, 0].tolist()


def test_b_is_followed_along_its_corridor_only() -> None:
    lane = [0] * 8
    b, chain = _follow([1, 1, 1, 2, 2, 5, 5, 5], lane, {(1, 2)})
    assert chain[0] == chain[4] != chain[5] == chain[7]                           # 2 continues 1; 5 is another lane
    b, chain = _follow([1, 1, -1, -1, -1, 2, 2, 2], lane, {(1, 2)})
    assert b == [1, 1, 1, 1, 1, 2, 2, 2] and len(set(chain)) == 1                 # a gap of 4 m at a joint
    b, chain = _follow([1, 1, -1, -1, -1, 2, 2, 2], lane, {(1, 2)}, metres=3.0)
    assert b[2:5] == [-1] * 3 and chain[2] == -1 and chain[0] != chain[5]         # 12 m without a neighbour lane
    b, chain = _follow([1, 1, -1, -1, -1, 5, 5, 5], lane, {(1, 2)})
    assert b[2:5] == [-1] * 3 and chain[0] != chain[5]                            # not joined


def test_an_excursion_ends_where_b_ends() -> None:
    """The neighbour lane beside C changes to an unrelated one while C's corner is over the line: not one excursion."""
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 3.0, 2.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    b = at.beside(g, k, a)
    u = int(np.flatnonzero(b.reach[CAR, :, 0] >= 0)[10])                          # one second into the excursion
    whole, = of(at.excursions(s, g, k, a, [], b))
    b.chain[CAR, u:, 0] += 1000
    first, second = of(at.excursions(s, g, k, a, [], b))
    assert whole["outcome"] == "returned" and (first["outcome"], second["outcome"]) == ("unresolved", "returned")
    assert first["t_end"] == pytest.approx(s.timestamps[u - 1]) and second["t_reach"] == pytest.approx(s.timestamps[u])


def test_a_return_that_is_not_seen_is_unresolved() -> None:
    """Whether C is back must be known for the whole 0.5 s after its corner left B: a step without an offset leaves it open."""
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 3.0, 2.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    b = at.beside(g, k, a)
    last = int(np.flatnonzero(b.reach[CAR, :, 0] >= 0)[-1])
    for later, outcome in ((3, "unresolved"), (8, "returned")):                  # 0.3 s and 0.8 s after the last step over
        reach = b.reach.copy()
        reach[CAR, last + later, 0] = np.nan
        x, = of(at.excursions(s, g, k, a, [], replace(b, reach=reach)))
        assert x["outcome"] == outcome
    assert np.isfinite(x["t_end"]) and s.timestamps[last] <= x["t_end"] <= s.timestamps[last + 1]


def test_attempts_makes_the_excursions_of_one_move_one(monkeypatch) -> None:
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 3.0, 2.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    whole, = of(at.attempts(s, g, k, a, []))
    b = at.beside(g, k, a)
    b.chain[CAR, int(np.flatnonzero(b.reach[CAR, :, 0] >= 0)[10]):, 0] += 1000
    monkeypatch.setattr(at, "beside", lambda *_: b)
    assert len(of(at.excursions(s, g, k, a, []))) == 2
    x, = of(at.attempts(s, g, k, a, []))
    assert x["outcome"] == "returned" and x["t_on"] == whole["t_on"] and x["t_end"] == pytest.approx(whole["t_end"])


def test_a_move_during_which_b_changes_is_one_attempt() -> None:
    """The lane beside C is replaced by an unlinked one while C moves over: two excursions with one onset, one attempt that
    ended as the last of them did."""
    for offset, event in ((lambda t: 1.2 * bump(t, 4.0, 2.0, 3.0, 2.0), None), (lambda t: 3.7 * step(t, 4.0, 4.0), 0)):
        s = scripted(offset)
        g, k = lg.build(s.map), km.smooth(s)
        a = la.associate(s, g, k)
        events = lc.detect(s, g, k, a)
        whole, = of(at.attempts(s, g, k, a, events))
        b = at.beside(g, k, a)
        first = int(np.flatnonzero(b.reach[CAR, :, 0] >= 0)[0])
        if event is None:
            b.chain[CAR, first + 10:, 0] += 1000
            parts = [x for x in of(at.excursions(s, g, k, a, events, b)) if np.isfinite(x["t_on"])]
            assert [x["outcome"] for x in parts] == ["unresolved", "returned"] and parts[0]["t_on"] == parts[1]["t_on"]
        else:                                                                     # an excursion on the way to the crossing
            parts = [{**whole, "outcome": "unresolved", "event": -1, "reach_max": 0.2, "t_end": whole["t_reach"] + 0.3,
                      "corridor_b": [-7], "sep_min": 1.0, "junction": True},
                     {**whole, "t_reach": whole["t_reach"] + 0.5}]
        x, = at.one_per_move(parts)
        for f in ("t_on", "t_reach", "t_peak", "t_end", "reach_max", "outcome", "event", "move"):
            assert x[f] == pytest.approx(whole[f], abs=1e-9) if isinstance(x[f], float) else x[f] == whole[f], f
        assert set(parts[0]["corridor_b"]) | set(parts[1]["corridor_b"]) == set(x["corridor_b"])
        assert x["sep_min"] == min(p["sep_min"] for p in parts) and x["junction"] == any(p["junction"] for p in parts)


def test_a_crossing_ends_the_move() -> None:
    """The lane association can stay on A for a few steps after the centre has crossed, the corner still over the line: what
    follows the crossing with the same onset is no part of the attempt, whatever the lane change's validity."""
    s = scripted(lambda t: 3.7 * step(t, 4.0, 4.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    whole, = of(at.attempts(s, g, k, a, lc.detect(s, g, k, a)))
    before = {**whole, "event": -1, "outcome": "unresolved", "t_end": whole["t_reach"] + 0.2, "reach_max": 0.1}
    after = {**whole, "event": -1, "outcome": "unresolved", "t_reach": whole["t_end"] + 0.1, "t_end": whole["t_end"] + 0.2,
             "reach_max": whole["reach_max"] + 1.0, "move": whole["move"] + 0.5, "sep_min": 0.1, "junction": True}
    crossing = {**whole, "t_reach": whole["t_reach"] + 0.4}
    assert whole["event"] >= 0 and not whole["junction"]
    assert at.one_per_move([before, crossing, after]) == at.one_per_move([before, crossing]) == [whole]
    for outcome in ("crossed_lost", "crossed_other"):
        x, = at.one_per_move([{**whole, "outcome": outcome}, after])
        assert x == {**whole, "outcome": outcome}


def test_moves_with_their_own_onset_side_or_vehicle_stay_apart() -> None:
    base = {"cutter_track": 1, "side": "left", "t_on": 3.0, "t_reach": 4.0, "t_peak": 5.0, "reach_max": 0.3, "move": 1.0,
            "event": -1, "sep_min": 3.0, "junction": False, "corridor_b": [1], "outcome": "returned", "t_end": 6.0}
    rows = [base, {**base, "t_on": 3.2}, {**base, "side": "right"}, {**base, "cutter_track": 2}]
    assert at.one_per_move(rows) == rows
    x, = at.one_per_move([base, {**base, "reach_max": 0.1, "move": 0.4, "outcome": "unresolved", "t_end": 9.0}])
    assert (x["reach_max"], x["move"], x["outcome"], x["t_end"]) == (0.3, 1.0, "unresolved", 9.0)


def test_a_lane_that_feeds_b_across_a_does_not_count_as_b() -> None:
    """The corridor of B holds the turning lanes that feed it, and one of them can lie right under C: the line is still
    that of the lane beside C."""
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    want, = of(at.attempts(s, g, k, a, []))
    middle, left = (sorted(set(a.lane[i][a.lane[i] >= 0].tolist())) for i in (CAR, SDC))
    for ln in left:                                                       # every lane of the middle feeds the left one
        g.pred[ln] = [*g.pred[ln], *middle]
    assert set(middle) <= lc.corridor(g, left[0])
    got, = of(at.attempts(s, g, k, a, []))
    assert {f: v for f, v in got.items() if f != "corridor_b"} == {f: v for f, v in want.items() if f != "corridor_b"}
    assert got["sep_min"] == pytest.approx(3.7, abs=0.02)


def test_separation_and_junction_are_described() -> None:
    x, = of(run(scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0)))[0])
    assert x["sep_min"] == pytest.approx(3.7, abs=0.02) and x["junction"] is False
    s = scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0))
    g, k = lg.build(s.map), km.smooth(s)
    a = la.associate(s, g, k)
    g.interpolating[:] = True
    assert [x["junction"] for x in of(at.attempts(s, g, k, a, []))] == [True]


def test_side_by_side_needs_two_separate_lanes_outside_a_junction() -> None:
    att = pd.DataFrame({"sep_min": [3.7, 2.5, 2.4, -1.0, 3.7], "junction": [False, False, False, False, True]})
    assert ar.side_by_side(att).tolist() == [True, True, False, False, False]
    assert ar.side_by_side(att.iloc[:0]).tolist() == []


# ---- every synthetic scene of the lane-change tests ----------------------------------------------

@pytest.mark.parametrize("scene", synth.SCENES, ids=lambda f: f.__name__)
def test_every_valid_change_is_one_completed_attempt(scene) -> None:
    proto, _ = scene(T=121)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    got, _, events, _ = run(s)
    valid = [n for n, e in enumerate(events) if e["valid"]]
    assert sorted(x["event"] for x in got) == valid and all(x["outcome"] == "completed" for x in got)
    for x in got:
        assert x["t_on"] <= events[x["event"]]["t_on"] + 1e-9


# ---- the opportunity rows ------------------------------------------------------------------------

def tables(s, uid: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(opportunity rows, attempts, vehicle records) of a scenario, as stored."""
    got, _, _, rows = run(s)
    rec = at.vehicle_records(s, km.smooth(s))
    return tuple(pd.DataFrame(x).assign(uid=uid) for x in (rows, got, rec))


@pytest.mark.parametrize("side", ["left", "right"])
def test_an_aborted_move_is_credited_to_the_row_of_its_onset_and_empties_the_risk_set_until_its_end(side: str) -> None:
    rows, att, _ = tables(scripted(lambda t: 1.2 * bump(t, 4.0, 2.0, 1.0, 2.0), side=side))
    rows = rows[rows["cutter_track"] == CAR]
    assert not rows["y_on"].any() and set(rows["side"]) == {"left", "right"}       # no lane change in the table
    x, = att.to_dict("records")
    y = ar.credited(rows, ar.credit(rows, att))
    hit = rows[y]
    assert len(hit) == 1 and hit["side"].item() == side and hit["follower_is_sdc"].item()
    assert hit["t"].item() <= x["t_on"] < hit["t"].item() + op.HORIZON
    inside = ar.inside(rows, att)                                                  # both sides
    want = (rows["t"] > x["t_on"]) & (rows["t"] <= x["t_end"])
    assert (inside == want.to_numpy()).all() and set(rows.loc[inside, "side"]) == {"left", "right"}
    assert not inside[y].any() and inside.sum() == 16                              # 4.0, 4.5 ... 7.5 s, two sides


def _rows(**cols) -> pd.DataFrame:
    n = max(len(v) for v in cols.values() if isinstance(v, list))
    base = {"uid": 1, "t": 1.0, "cutter_id": 5, "side": "left", "follower_id": 9, "lane_b": 70, "lag_dist": 10.0}
    return pd.DataFrame({k: cols.get(k, [v] * n) for k, v in base.items()})


def _att(**kw) -> pd.DataFrame:
    base = {"uid": 1, "cutter_id": 5, "side": "left", "t_on": 1.2, "t_end": 3.0, "corridor_b": [69, 70, 71]}
    return pd.DataFrame([{**base, **kw}])


def test_the_credit_goes_to_the_nearest_follower_in_bs_corridor() -> None:
    rows = _rows(follower_id=[1, 2, 3, 4], lane_b=[70, 71, 99, 70], lag_dist=[20.0, 12.0, 5.0, 30.0])
    c = ar.credit(rows, _att())
    assert c[["follower_id", "attempt"]].values.tolist() == [[2, 0]]               # 3 is nearer, in another corridor
    assert ar.credited(rows, c).tolist() == [False, True, False, False]


def test_the_credit_needs_the_cutter_the_side_and_the_half_second_of_the_onset() -> None:
    rows = _rows(t=[0.5, 1.0, 1.5])
    assert ar.credited(rows, ar.credit(rows, _att(t_on=1.2))).tolist() == [False, True, False]
    assert ar.credited(rows, ar.credit(rows, _att(t_on=1.0))).tolist() == [False, True, False]      # [t, t + 0.5)
    assert ar.credited(rows, ar.credit(rows, _att(t_on=1.5))).tolist() == [False, False, True]
    for kw in ({"cutter_id": 6}, {"side": "right"}, {"uid": 2}, {"t_on": 2.0}, {"corridor_b": [80]}):
        assert not ar.credited(rows, ar.credit(rows, _att(**kw))).any()


def test_one_credit_per_attempt_and_each_attempt_its_own() -> None:
    rows = _rows(t=[1.0, 1.0, 4.0], follower_id=[1, 2, 1], lag_dist=[10.0, 10.0, 8.0])      # a tie at 1.0 s
    att = pd.concat([_att(t_on=1.3), _att(t_on=4.4, t_end=6.0)], ignore_index=True)
    c = ar.credit(rows, att)
    assert c["attempt"].tolist() == [0, 1] and c["t"].tolist() == [1.0, 4.0]


def test_rows_strictly_inside_an_attempt_are_left_out_on_both_sides() -> None:
    rows = _rows(t=[1.0, 1.5, 3.0, 3.5, 2.0, 2.0], side=["left", "left", "right", "left", "right", "left"],
                 cutter_id=[5, 5, 5, 5, 5, 6])
    assert ar.inside(rows, _att(t_on=1.0, t_end=3.0)).tolist() == [False, True, True, False, True, False]


def test_nothing_to_credit() -> None:
    rows = _rows(t=[1.0])
    none = _att().iloc[:0]
    assert not ar.credited(rows, ar.credit(rows, none)).any() and not ar.inside(rows, none).any()


# ---- vehicle records -----------------------------------------------------------------------------

def test_records_bridge_short_gaps_only() -> None:
    s = scripted(lambda t: 0.0 * t)
    s.valid[CAR, 30:38] = False                                                   # 0.9 s between the states: bridged
    s.valid[CAR, 80:90] = False                                                   # 1.1 s: a new run
    s.valid[CAR, 140:] = False
    rec = {r["track"]: r for r in at.vehicle_records(s, km.smooth(s))}
    c, sdc = rec[CAR], rec[SDC]
    assert np.allclose(c["run_start"], [0.0, 9.0]) and np.allclose(c["run_end"], [7.9, 13.9])
    assert c["t_last"] == pytest.approx(15.0) and c["n_valid"] == 151 - 8 - 10 - 11
    assert (c["length"], c["width"]) == pytest.approx((4.6, 1.9)) and not c["is_sdc"]
    assert sdc["is_sdc"] and sdc["run_end"] == pytest.approx([15.0]) and sdc["object_id"] == s.object_id[SDC]


def test_tracked_takes_the_run_that_holds_the_instant() -> None:
    rec = pd.DataFrame([{"uid": 1, "object_id": 5, "length": 4.5, "t_last": 20.0, "run_start": [0.0, 9.0],
                         "run_end": [7.9, 13.9]},
                        {"uid": 1, "object_id": 9, "length": 12.0, "t_last": 20.0, "run_start": [3.0], "run_end": [20.0]},
                        {"uid": 2, "object_id": 5, "length": 5.5, "t_last": 9.0, "run_start": [0.0], "run_end": [9.0]}])
    rows = _rows(t=[9.0, 5.0, 8.5, 13.9, 4.0], uid=[1, 1, 1, 1, 2])
    c = ar.tracked(rows, rec, "cutter")
    assert c["end"].iloc[[0, 1, 3, 4]].tolist() == [13.9, 7.9, 13.9, 9.0] and np.isnan(c["end"].iloc[2])       # between runs
    assert c["length"].tolist() == [4.5, 4.5, 4.5, 4.5, 5.5] and c["t_last"].tolist() == [20.0] * 4 + [9.0]
    f = ar.tracked(rows, rec, "follower")
    assert f["length"].iloc[:4].tolist() == [12.0] * 4 and f["length"].iloc[4:].isna().all()


# ---- the builder ---------------------------------------------------------------------------------

def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_builder_writes_both_tables_with_their_schema(tmp_path, monkeypatch) -> None:
    s25 = _load("s25", "s25_attempts.py")
    s = scripted(lambda t: 3.7 * step(t, 4.0, 4.0))
    s.shard = 3
    monkeypatch.setattr(s25.events, "default_root", lambda: tmp_path)
    monkeypatch.setattr(s25.store, "read_part", lambda split, part: iter([s]))
    monkeypatch.setattr(s25.splits, "is_dev", lambda split, shard: shard == 3)
    r = s25.build_part(("training_20s", 0, False, True))
    assert r["status"] == "ok" and r["outcomes"] == {"completed": 1} and r["rows"]["records"] == 3
    att = pd.read_parquet(tmp_path / "attempts_dev/training_20s/part-000.parquet")
    rec = pd.read_parquet(tmp_path / "records_dev/training_20s/part-000.parquet")
    assert att["dev"].all() and att["shard"].tolist() == [3] and len(att["corridor_b"][0]) >= 1
    assert rec["run_end"][0].tolist() == pytest.approx([15.0])
    assert s25.build_part(("training_20s", 0, False, True))["status"] == "skipped"
    monkeypatch.setattr(s25.splits, "is_dev", lambda split, shard: False)          # no development shard in the part
    assert s25.build_part(("training_20s", 1, False, True))["rows"] == {"attempts": 0, "records": 0}
    assert list(pd.read_parquet(tmp_path / "attempts_dev/training_20s/part-001.parquet")) == s25.SCHEMAS["attempts"].names


def test_a_misaligned_scenario_or_one_without_a_map_gives_nothing() -> None:
    s25 = _load("s25", "s25_attempts.py")
    s = scripted(lambda t: 0.0 * t)
    s.flags = FLAG_LEN_MISMATCH
    assert s25.scenario_rows(s) == {"attempts": [], "records": []}
    s.flags, s.map = 0, None
    assert s25.scenario_rows(s) == {"attempts": [], "records": []}


def test_the_splits_of_the_builder() -> None:
    assert {"training_20s", "validation_seg", "nuplan_seg"} <= set(_load("s25", "s25_attempts.py").SPLITS)
