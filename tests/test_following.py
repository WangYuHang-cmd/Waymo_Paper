"""womdcut.following on synthetic scenes with closed-form gaps."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import following as fo
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut import synth
from womdcut.proto_io import parse_scenario

V = synth.VehicleSpec


def run(road, vehicles, T=199, sdc=0, **params):
    proto, truth = synth.build_scenario(road, vehicles, T=T, sdc=sdc)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    a = la.associate(s, g, k)
    return s, truth, fo.episodes(s, g, k, a, **params), fo.leaders(s, g, k, a, params.get("max_spacing", 85.0))


def test_steady_following_in_one_lane() -> None:
    road = synth.straight_road(n_lanes=2, length=500.0)
    vehicles = [V(5.2, 2.3, 2.3, lane=1, s0=60.0, speed=12.0),          # SDC, the leader
                V(4.6, 1.9, 1.5, lane=1, s0=40.0, speed=12.0),          # follower
                V(4.8, 2.0, 1.6, lane=0, s0=50.0, speed=12.0)]          # beside them, never a leader of track 1
    s, truth, eps, fol = run(road, vehicles)
    assert len(eps) == 1
    e = eps[0]
    gap = 20.0 - 0.5 * (5.2 + 4.6)
    assert e["follower_track"] == 1 and e["leader_track"] == 0 and e["leader_is_sdc"] and not e["follower_is_sdc"]
    assert e["duration"] == pytest.approx(19.8) and e["n_steps"] == 199
    assert e["gap_mean"] == pytest.approx(gap, abs=0.01) and e["gap_min"] == pytest.approx(gap, abs=0.01)
    assert e["thw_median"] == pytest.approx(gap / 12.0, abs=0.002) and e["v_f_mean"] == pytest.approx(12.0, abs=0.01)
    assert e["closing_mean"] == pytest.approx(0.0, abs=0.01)
    assert e["share_thw_lt_2"] == pytest.approx(1.0) and e["share_thw_lt_1"] == 0.0
    assert e["sdc_dist_mean"] == pytest.approx(20.0, abs=0.01) and e["leader_length"] == pytest.approx(5.2)
    assert (fol.leader[2] == -1).all()                                   # nobody ahead of track 2 in lane 0
    assert (fol.leader[0] == -1).all()                                   # nobody ahead of the leader


def test_following_across_lane_joints() -> None:
    road = synth.straight_road(n_lanes=1, n_segments=4, length=400.0)  # joints every 100 m
    vehicles = [V(5.2, 2.3, 2.3, lane=0, s0=80.0, speed=10.0), V(4.6, 1.9, 1.5, lane=0, s0=55.0, speed=10.0)]
    s, truth, eps, fol = run(road, vehicles)
    assert len(eps) == 1 and eps[0]["duration"] == pytest.approx(19.8)
    assert eps[0]["gap_mean"] == pytest.approx(25.0 - 0.5 * (5.2 + 4.6), abs=0.01)
    assert np.nanmax(fol.spacing[1]) == pytest.approx(25.0, abs=0.01) and np.nanmin(fol.spacing[1]) == pytest.approx(25.0, abs=0.01)


def test_a_cut_in_splits_the_episode() -> None:
    road = synth.straight_road(n_lanes=2, length=500.0)
    lc = synth.LaneChange(8.0, 4.0, 1)
    vehicles = [V(5.2, 2.3, 2.3, lane=1, s0=40.0, speed=12.0),                       # SDC, follower
                V(4.8, 2.0, 1.6, lane=1, s0=75.0, speed=12.0),                       # first leader
                V(4.6, 1.9, 1.5, lane=0, s0=55.0, speed=12.0, lane_change=lc)]       # cuts in at t = 10 s
    s, truth, eps, fol = run(road, vehicles, min_duration=3.0)
    mine = sorted((e for e in eps if e["follower_track"] == 0), key=lambda e: e["t_start"])
    assert [e["leader_track"] for e in mine] == [1, 2] and mine[0]["follower_is_sdc"]
    assert [e["end_reason"] for e in mine] == ["new_leader", "segment_end"]
    t_cross = truth["lane_changes"][0]["t_cross"]
    assert mine[0]["t_end"] == pytest.approx(t_cross - 0.1, abs=0.15) and mine[1]["t_start"] == pytest.approx(t_cross, abs=0.15)
    # right after the crossing the cutter is still yawed (about 0.1 rad), so its box takes 0.08 m more of the
    # lane than when straight: the minimum gap is slightly below the straight-line value of 10.1 m
    straight = 15.0 - 0.5 * (5.2 + 4.6)
    assert straight - 0.15 < mine[1]["gap_min"] < straight
    assert mine[1]["gap_mean"] == pytest.approx(straight, abs=0.05)


def test_a_lane_change_of_the_follower_ends_the_episode() -> None:
    road = synth.straight_road(n_lanes=2, length=500.0)
    vehicles = [V(5.2, 2.3, 2.3, lane=1, s0=70.0, speed=12.0),
                V(4.6, 1.9, 1.5, lane=1, s0=45.0, speed=12.0, lane_change=synth.LaneChange(12.0, 4.0, 0))]
    s, truth, eps, fol = run(road, vehicles, min_duration=3.0)
    assert len(eps) == 1 and eps[0]["t_start"] == 0.0 and eps[0]["end_reason"] == "follower_lane_change"
    assert eps[0]["t_end"] == pytest.approx(truth["lane_changes"][0]["t_cross"] - 0.1, abs=0.15)


def test_short_track_gaps_are_bridged() -> None:
    road = synth.straight_road(n_lanes=1, length=500.0)
    vehicles = [V(5.2, 2.3, 2.3, lane=0, s0=60.0, speed=12.0), V(4.6, 1.9, 1.5, lane=0, s0=40.0, speed=12.0)]
    proto, _ = synth.build_scenario(road, vehicles, T=199, sdc=0)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    for track, (a0, a1) in ((0, (50, 52)), (1, (120, 121))):          # 2 and 1 missing steps
        s.valid[track, a0:a1] = False
        s.xyz[track, a0:a1] = np.nan
    s.valid[0, 160:166] = False                                       # 6 missing steps: too long to bridge
    s.xyz[0, 160:166] = np.nan
    g = lg.build(s.map)
    k = km.smooth(s)
    eps = fo.episodes(s, g, k, la.associate(s, g, k), min_duration=3.0)
    assert len(eps) == 2
    first, second = sorted(eps, key=lambda e: e["t_start"])
    assert first["t_start"] == 0.0 and first["n_bridged"] == 3 and first["end_reason"] == "leader_lost"
    assert second["t_end"] == pytest.approx(19.8) and second["n_bridged"] == 0
    assert first["gap_min"] == pytest.approx(20.0 - 4.9, abs=0.01)


def test_thresholds_on_speed_and_spacing() -> None:
    road = synth.straight_road(n_lanes=1, length=500.0)
    slow = [V(5.2, 2.3, 2.3, lane=0, s0=60.0, speed=3.0), V(4.6, 1.9, 1.5, lane=0, s0=50.0, speed=3.0)]
    assert run(road, slow)[2] == [] and len(run(road, slow, min_speed=2.0)[2]) == 1
    far = [V(5.2, 2.3, 2.3, lane=0, s0=150.0, speed=12.0), V(4.6, 1.9, 1.5, lane=0, s0=50.0, speed=12.0)]
    assert run(road, far)[2] == [] and len(run(road, far, max_spacing=120.0)[2]) == 1
    short = [V(5.2, 2.3, 2.3, lane=0, s0=60.0, speed=12.0, valid_to=60), V(4.6, 1.9, 1.5, lane=0, s0=40.0, speed=12.0)]
    assert run(road, short)[2] == [] and len(run(road, short, min_duration=3.0)[2]) == 1     # 6 s of following


def test_a_vehicle_on_the_overpass_is_never_a_leader() -> None:
    proto, truth = synth.scene_overpass(T=91)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    fol = fo.leaders(s, g, k, la.associate(s, g, k))
    lower = {0, 1, 2}                                                   # tracks on the lower road (see synth)
    for f in lower:
        leads = set(fol.leader[f][fol.leader[f] >= 0].tolist())
        assert leads <= lower, (f, leads)
