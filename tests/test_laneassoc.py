"""womdcut.laneassoc against the lane occupied by each synthetic vehicle (truth['lane_feature_id'])."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut import synth
from womdcut.proto_io import parse_scenario

SCENES = {
    "cutin_straight": synth.scene_cutin_straight,
    "cutin_hdv_target": synth.scene_cutin_hdv_target,
    "cutin_curve_left": lambda **kw: synth.scene_cutin_curve(turn="left", **kw),
    "cutin_curve_right": lambda **kw: synth.scene_cutin_curve(turn="right", **kw),
    "target_changes_lane": synth.scene_target_changes_lane,
    "intervening_vehicle": synth.scene_intervening_vehicle,
    "merge": synth.scene_merge,
    "junction_turn": synth.scene_junction_turn,
    "overpass": synth.scene_overpass,
    "no_lane_change": synth.scene_no_lane_change,
}


def run(scene, **opts):
    proto, truth = scene(**opts)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    return s, truth, g, k, la.associate(s, g, k)


def feature_ids(g: lg.LaneGraph, lane: np.ndarray) -> np.ndarray:
    return np.where(lane >= 0, g.lane_id[np.maximum(lane, 0)], lane)


def near_changes(want: np.ndarray, radius: int) -> np.ndarray:
    """True within `radius` steps of a change of the true lane feature."""
    change = np.zeros(want.shape, dtype=bool)
    change[:, 1:] = want[:, 1:] != want[:, :-1]
    out = change.copy()
    for k in range(1, radius + 1):
        out[:, k:] |= change[:, :-k]
        out[:, :-k] |= change[:, k:]
    return out


@pytest.mark.parametrize("name", list(SCENES))
def test_offline_lanes_match_the_truth(name: str) -> None:
    s, truth, g, k, a = run(SCENES[name])
    want = truth["lane_feature_id"]
    judged = s.is_vehicle[:, None] & k.ok & (want >= 0)
    bad = judged & (feature_ids(g, a.lane) != want)
    assert not (bad & ~near_changes(want, 2)).any(), np.argwhere(bad & ~near_changes(want, 2))[:5]
    assert bad.sum() <= 2 * max(1, len(truth["lane_changes"]))
    assert (a.lane[~(s.is_vehicle[:, None] & k.ok)] == la.NOT_ESTIMATED).all()
    on = a.lane >= 0
    assert np.isfinite(a.d[on]).all() and np.isnan(a.d[~on]).all()
    assert np.abs(a.d[on & judged]).max() < 3.7                 # within a lane width of the chosen centreline


@pytest.mark.parametrize("name", ["cutin_straight", "cutin_curve_left", "cutin_hdv_target"])
def test_causal_switch_follows_the_offline_one(name: str) -> None:
    s, truth, g, k, a = run(SCENES[name])
    lc = truth["lane_changes"][0]
    i = lc["track_index"]
    off = np.flatnonzero(np.diff(a.lane[i]) != 0)
    cau = np.flatnonzero(np.diff(a.lane_c[i]) != 0)
    is_lc = [t for t in off if g.rel[a.lane[i, t], a.lane[i, t + 1]] in (lg.REL_NB, lg.REL_NB_NEXT)]
    assert len(is_lc) == 1
    t_off = is_lc[0] + 1                                         # first step in the target lane
    assert abs(t_off * 0.1 - lc["t_cross"]) <= 0.15
    t_cau = [t + 1 for t in cau if a.lane_c[i, t] >= 0 and a.lane_c[i, t + 1] >= 0
             and g.rel[a.lane_c[i, t], a.lane_c[i, t + 1]] in (lg.REL_NB, lg.REL_NB_NEXT)]
    assert len(t_cau) == 1 and 0 <= t_cau[0] - t_off <= 10
    agree = (a.lane == a.lane_c) | ~s.is_vehicle[:, None]
    assert agree.mean() > 0.97


def test_noisy_tracks_with_gaps() -> None:
    s, truth, g, k, a = run(synth.scene_cutin_straight, pos_noise=0.15, heading_noise=0.05, size_noise=0.1,
                            n_validity_gaps=3, seed=4)
    want = truth["lane_feature_id"]
    judged = s.is_vehicle[:, None] & k.ok & (want >= 0)
    bad = judged & (feature_ids(g, a.lane) != want)
    assert (bad & ~near_changes(want, 3)).sum() <= 0.01 * judged.sum()


def test_a_vehicle_far_from_every_lane_is_off() -> None:
    proto, _ = synth.scene_no_lane_change()
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    road_heading = np.arctan2(*np.diff(g.xy[g.pt_start[0]:g.pt_start[0] + 2], axis=0)[0][::-1])
    normal = np.array([-np.sin(road_heading), np.cos(road_heading)], dtype=np.float32)
    s.xyz[1, :, :2] += 40.0 * normal                             # 40 m to the side of the road
    a = la.associate(s, g)
    k = km.smooth(s)
    assert (a.lane[1, k.ok[1]] == la.OFF).all() and (a.lane_c[1, k.ok[1]] == la.OFF).all()
    assert np.isnan(a.d[1]).all()
    assert (a.lane[0, k.ok[0]] >= 0).all()


def test_no_lanes_at_all() -> None:
    proto, _ = synth.scene_no_lane_change()
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    s.map.kind[:] = 0
    g = lg.build(s.map)
    a = la.associate(s, g)
    k = km.smooth(s)
    est = s.is_vehicle[:, None] & k.ok
    assert (a.lane[est] == la.OFF).all() and (a.lane[~est] == la.NOT_ESTIMATED).all()
