"""womdcut.lanechange against the analytic crossing times of the synthetic scenes."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import synth
from womdcut.proto_io import parse_scenario

LC_SCENES = {
    "cutin_straight": synth.scene_cutin_straight,
    "cutin_hdv_target": synth.scene_cutin_hdv_target,
    "cutin_curve_left": lambda **kw: synth.scene_cutin_curve(turn="left", **kw),
    "cutin_curve_right": lambda **kw: synth.scene_cutin_curve(turn="right", **kw),
    "target_changes_lane": synth.scene_target_changes_lane,
    "intervening_vehicle": synth.scene_intervening_vehicle,
    "overpass": synth.scene_overpass,          # a lane change on the lower road, under a crossing road
}
NO_LC_SCENES = {
    "merge": synth.scene_merge,                # two lanes joining into one: no lane line is crossed
    "junction_turn": synth.scene_junction_turn,
    "no_lane_change": synth.scene_no_lane_change,
}


def detect(scene, **opts):
    proto, truth = scene(**opts)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    a = la.associate(s, g, k)
    return s, truth, g, lc.detect(s, g, k, a)


def onset_by_threshold(truth_lc: dict, lane_width: float = 3.7, v: float = lc.V_ON) -> tuple[float, float]:
    """Times at which the quintic lateral profile of the synthetic lane change passes speed v (rising, falling)."""
    t0, dur = truth_lc["t_onset"], truth_lc["t_complete"] - truth_lc["t_onset"]
    tau = np.linspace(0.0, 1.0, 200001)
    speed = lane_width * (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / dur
    above = np.flatnonzero(speed > v)
    return t0 + tau[above[0]] * dur, t0 + tau[above[-1]] * dur


@pytest.mark.parametrize("name", list(LC_SCENES))
def test_one_event_with_the_right_times(name: str) -> None:
    s, truth, g, events = detect(LC_SCENES[name])
    assert len(truth["lane_changes"]) == 1 and len(events) == 1
    ev, want = events[0], truth["lane_changes"][0]
    assert ev["valid"] and ev["track_index"] == want["track_index"] and ev["object_id"] == want["object_id"]
    assert ev["side"] == want["direction"] and ev["is_sdc"] == want["is_sdc"]
    assert ev["lane_to"] == want["to_feature_id"]
    assert ev["t_x"] == pytest.approx(want["t_cross"], abs=0.05)
    assert ev["t_touch"] == pytest.approx(want["t_touch"], abs=0.1)
    assert ev["t_full"] == pytest.approx(want["t_full"], abs=0.1)
    # the velocity threshold alone would put t_on 0.3 s after the true start (onset_by_threshold); the wide
    # smoothing kernel reaches the threshold earlier, so the detected onset lies between the two
    on, off = onset_by_threshold(want)
    assert want["t_onset"] < ev["t_on"] < on and off < ev["t_complete"] < want["t_complete"]
    assert ev["t_on"] - want["t_onset"] < 0.25 and want["t_complete"] - ev["t_complete"] < 0.25
    assert want["t_onset"] < ev["t_on"] < ev["t_touch"] < ev["t_x"] < ev["t_full"] < ev["t_complete"] < want["t_complete"]
    assert not any(ev[f"{n}_censored"] for n in ("t_on", "t_touch", "t_full", "t_complete"))
    assert ev["shift_m"] == pytest.approx(3.7, abs=0.25) and ev["lane_width_x"] == pytest.approx(3.7, abs=0.05)
    assert ev["dwell_before_s"] >= 1.0 and ev["dwell_after_s"] >= 1.0 and not ev["reversing_x"]
    assert ev["came_from"] == "none" and ev["went_to"] == "none"      # in its lanes for the whole window
    assert 0.9 < ev["peak_v_lat"] < 1.9                               # 1.875 * 3.7 m / duration = 1.6-1.8 m/s


@pytest.mark.parametrize("name", list(NO_LC_SCENES))
def test_no_event_without_a_lane_change(name: str) -> None:
    _, truth, _, events = detect(NO_LC_SCENES[name])
    assert truth["lane_changes"] == [] and events == []


def test_noise_moves_the_crossing_time_little() -> None:
    errs = []
    for seed in range(6):
        _, truth, _, events = detect(synth.scene_cutin_straight, pos_noise=0.1, heading_noise=0.03, seed=seed)
        valid = [e for e in events if e["valid"]]
        assert len(valid) == 1
        errs.append(valid[0]["t_x"] - truth["lane_changes"][0]["t_cross"])
    assert np.max(np.abs(errs)) < 0.25 and abs(np.mean(errs)) < 0.1


def test_censoring_at_the_window_edges() -> None:
    """A lane change that is still under way when the window ends has no completion time."""
    proto, truth = synth.scene_cutin_straight(T=91)
    want = truth["lane_changes"][0]
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    cut = int(round((want["t_cross"] + 1.2) * 10))               # 1.2 s after the crossing: before completion
    s.valid[:, cut:] = False
    for arr in (s.xyz, s.size, s.vel):
        arr[:, cut:] = np.nan
    s.heading[:, cut:] = np.nan
    g = lg.build(s.map)
    k = km.smooth(s)
    events = lc.detect(s, g, k, la.associate(s, g, k))
    assert len(events) == 1
    ev = events[0]
    assert ev["t_x"] == pytest.approx(want["t_cross"], abs=0.05)
    assert ev["t_complete_censored"] and np.isnan(ev["t_complete"]) and not ev["t_on_censored"]
    assert ev["dwell_after_s"] == pytest.approx(1.2, abs=0.15)


def test_corridor_and_lane_end() -> None:
    road = synth.straight_road(n_lanes=2, n_segments=3, length=300.0)
    proto, _ = synth.build_scenario(road, [synth.VehicleSpec(4.5, 1.9, 1.5, lane=0, s0=10.0, speed=0.0)], T=11)
    g = lg.build(parse_scenario(proto.SerializeToString(), "synthetic", 0, 0).map)
    chain = [g.lane_index(f) for f in road.lanes[0].feature_ids]
    assert lc.corridor(g, chain[0]) == set(chain) and lc.corridor(g, chain[0], hops=1) == set(chain[:2])
    assert lc.corridor(g, chain[1], hops=1) == set(chain)
    assert lc.distance_to_lane_end(g, chain[0], 20.0, limit=1000.0) == pytest.approx(280.0, abs=0.01)
    assert lc.distance_to_lane_end(g, chain[2], 0.0) == pytest.approx(g.length[chain[2]])
    assert lc.distance_to_lane_end(g, chain[0], 20.0, limit=200.0) == np.inf
