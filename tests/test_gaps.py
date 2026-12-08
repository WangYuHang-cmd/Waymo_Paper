"""womdcut.gaps against the analytic followers, leaders and gaps of the synthetic scenes."""
from __future__ import annotations

import numpy as np
import pytest

from womdcut import gaps, synth
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.proto_io import parse_scenario

SCENES = {
    "cutin_straight": synth.scene_cutin_straight,
    "cutin_hdv_target": synth.scene_cutin_hdv_target,
    "cutin_curve_left": lambda **kw: synth.scene_cutin_curve(turn="left", **kw),
    "cutin_curve_right": lambda **kw: synth.scene_cutin_curve(turn="right", **kw),
    "target_changes_lane": synth.scene_target_changes_lane,
    "intervening_vehicle": synth.scene_intervening_vehicle,
    "overpass": synth.scene_overpass,
}


def run(scene, **opts):
    proto, truth = scene(**opts)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    a = la.associate(s, g, k)
    events = lc.detect(s, g, k, a)
    return s, truth, g, k, a, events


@pytest.mark.parametrize("name", list(SCENES))
def test_roles_and_gaps_match_the_truth(name: str) -> None:
    s, truth, g, k, a, events = run(SCENES[name])
    want = truth["lane_changes"][0]
    ev = dict(events[0], t_on=want["t_onset"], t_x=want["t_cross"])       # evaluate at the true instants
    m = gaps.measure(s, g, k, a, ev, anchors=("t_on", "t_x"))
    assert m["lag_id"] == (want["lag_id"] if want["lag_id"] is not None else -1)
    assert m["lead_id"] == (want["lead_id"] if want["lead_id"] is not None else -1)
    assert m["lag_is_sdc"] == want["lag_is_sdc"] and m["lead_is_sdc"] == want["lead_is_sdc"]
    assert m["lag_id_on"] == (want["lag_id_at_onset"] if want["lag_id_at_onset"] is not None else -1)
    # The truth projects the four box corners on the curved centreline; gap_path projects the box on the lane
    # direction at the foot point of its centre. For a box at lateral offset d from a centreline of radius R the
    # two differ by about (d / R) times its half length: 0.06 m for the cutter at onset (d = 3.7 m, R = 150 m),
    # 0.03 m at the crossing, nothing on a straight road.
    tol = {"x": 0.05, "on": 0.05} if "curve" not in name else {"x": 0.08, "on": 0.12}
    for role in ("lag", "lead"):
        for suffix, key in (("x", "cross"), ("on", "onset")):
            ref = want[f"{role}_gap_{key}"]
            got = m[f"{role}_gap_path_{suffix}"]
            if ref is None:
                assert np.isnan(got)
            else:
                assert got == pytest.approx(ref, abs=tol[suffix]), (role, suffix)
    # speeds along the lane at the crossing
    assert m["cutter_v_x"] == pytest.approx(want["cutter_speed_cross"], abs=0.15)
    if want["lag_speed_cross"] is not None:
        assert m["lag_v_rear_x"] == pytest.approx(want["lag_speed_cross"], abs=0.05)
        assert m["lag_closing_x"] == pytest.approx(m["lag_v_rear_x"] - m["lag_v_front_x"])
        assert m["lag_thw_x"] == pytest.approx(m["lag_gap_path_x"] / m["lag_v_rear_x"], rel=1e-3)
    if want["lead_speed_cross"] is not None:
        assert m["lead_v_front_x"] == pytest.approx(want["lead_speed_cross"], abs=0.05)


def test_gap_definitions_on_a_straight_road() -> None:
    s, truth, g, k, a, events = run(synth.scene_cutin_straight)
    want = truth["lane_changes"][0]
    ev = dict(events[0], t_x=want["t_cross"])
    m = gaps.measure(s, g, k, a, ev, anchors=("t_x",))
    c, f = want["track_index"], int(m["lag_track"])
    lc_, lf = truth["length"][c], truth["length"][f]
    u = int(round(want["t_cross"] * 10))
    centre = np.hypot(truth["x"][c, u] - truth["x"][f, u], truth["y"][c, u] - truth["y"][f, u])
    # the follower drives straight: its heading is the lane direction, so the frame gap is the path centre gap
    assert m["lag_gap_center_x"] == pytest.approx(m["lag_gap_frame_x"], abs=0.02)
    assert m["lag_dist_center_x"] == pytest.approx(centre, abs=0.05)
    # the cutter is yawed at the crossing: its projected half extent is not half its length
    assert m["lag_gap_path_x"] != pytest.approx(m["lag_gap_center_x"], abs=0.01)
    assert abs(m["lag_gap_path_x"] - m["lag_gap_center_x"]) < 0.5
    assert m["lag_gap_center_x"] < m["lag_dist_center_x"] - 0.5 * (lc_ + lf) + 0.3
    # the boxes are in neighbouring halves of a lane: the box distance is close to the path gap, never above
    # the centre distance
    assert 0.0 < m["lag_dist_box_x"] <= m["lag_dist_center_x"]
    assert m["lag_dist_box_x"] == pytest.approx(m["lag_gap_path_x"], abs=1.0)
    # ratios are interpolated between two steps, so they equal the ratio of the interpolated values only closely
    assert m["lag_inv_ttc_x"] == pytest.approx(m["lag_closing_x"] / m["lag_gap_path_x"], rel=1e-3)
    assert m["lag_drac_x"] == (0.0 if m["lag_closing_x"] <= 0 else
                               pytest.approx(m["lag_closing_x"] ** 2 / (2 * m["lag_gap_path_x"]), rel=1e-3))


def test_box_distance() -> None:
    a = gaps.box_corners(np.array([0.0, 0.0]), 0.0, 4.0, 2.0)
    assert gaps.box_distance(a, gaps.box_corners(np.array([10.0, 0.0]), 0.0, 4.0, 2.0)) == pytest.approx(6.0)
    assert gaps.box_distance(a, gaps.box_corners(np.array([3.0, 0.5]), 0.3, 4.0, 2.0)) == 0.0          # overlap
    assert gaps.box_distance(a, gaps.box_corners(np.array([0.0, 5.0]), np.pi / 2, 4.0, 2.0)) == pytest.approx(2.0)
    diag = gaps.box_corners(np.array([5.0, 4.0]), 0.0, 4.0, 2.0)                                       # corner to corner
    assert gaps.box_distance(a, diag) == pytest.approx(np.hypot(1.0, 2.0))
    inside = gaps.box_corners(np.array([0.2, 0.1]), 0.7, 1.0, 0.5)                                     # contained
    assert gaps.box_distance(a, inside) == 0.0 and gaps.box_distance(inside, a) == 0.0


def test_reach_offsets() -> None:
    road = synth.straight_road(n_lanes=1, n_segments=3, length=300.0)
    proto, _ = synth.build_scenario(road, [synth.VehicleSpec(4.5, 1.9, 1.5, lane=0, s0=10.0, speed=0.0)], T=11)
    g = lg.build(parse_scenario(proto.SerializeToString(), "synthetic", 0, 0).map)
    chain = [g.lane_index(f) for f in road.lanes[0].feature_ids]
    up, down = gaps.reach(g, chain[1], 30.0, max_dist=1000.0)
    assert up == {chain[1]: 30.0, chain[0]: pytest.approx(30.0 + g.length[chain[0]])}
    assert down == {chain[1]: -30.0, chain[2]: pytest.approx(g.length[chain[1]] - 30.0)}
    up, down = gaps.reach(g, chain[1], 30.0, max_dist=20.0)                # nothing within 20 m beyond this lane
    assert set(up) == {chain[1]} and set(down) == {chain[1]}


def test_no_neighbours_gives_nan() -> None:
    road = synth.straight_road(n_lanes=2, length=400.0)
    vehicles = [synth.VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=20.0, speed=10.0),
                synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=60.0, speed=12.0, lane_change=synth.LaneChange(2.0, 4.0, 1))]
    proto, truth = synth.build_scenario(road, vehicles, T=91)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    a = la.associate(s, g, k)
    ev = lc.detect(s, g, k, a)[0]
    m = gaps.measure(s, g, k, a, ev)
    assert m["lag_track"] == -1 and m["lead_track"] == -1 and m["lag_id"] == -1 and not m["lag_is_sdc"]
    assert all(np.isnan(m[f"lag_{key}_x"]) and np.isnan(m[f"lead_{key}_on"]) for key in gaps.PAIR_KEYS)
    assert m["cutter_v_x"] == pytest.approx(12.0, abs=0.1)
