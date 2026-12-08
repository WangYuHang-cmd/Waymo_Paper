"""womdcut.lanegraph on synthetic roads with exact geometry."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from womdcut import lanegraph as lg
from womdcut import synth
from womdcut.proto_io import parse_scenario
from womdcut.scenario import LANE_BIKE, SIDE_LEFT, SIDE_RIGHT, ScenarioArrays


def scenario_on(road: synth.Road) -> ScenarioArrays:
    """A parsed scenario on `road` (one parked vehicle; only the map and the origin matter here)."""
    proto, _ = synth.build_scenario(road, [synth.VehicleSpec(4.5, 1.9, 1.5, lane=0, s0=10.0, speed=0.0)], T=11)
    return parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)


def feature_start(road: synth.Road, lane: int, fid: np.ndarray) -> np.ndarray:
    """Arc length along logical lane `lane` at which each feature id starts."""
    pos = {f: j for j, f in enumerate(road.lanes[lane].feature_ids)}
    return road.lanes[lane].breaks[[pos[int(f)] for f in fid]]


# On a curve the polyline is a chain of 0.5 m chords. A point at lateral offset d projects onto a chord whose
# direction differs from the true tangent by up to half the chord angle (0.5 m / R / 2), which moves the foot
# point along the lane by up to |d| * 0.25 / R: 2.6 mm for d = 1.5 m and R = 146 m.
@pytest.mark.parametrize("road_fn, tol, tol_s", [
    (lambda: synth.straight_road(n_segments=2), 1e-4, 1e-4),
    (lambda: synth.curved_road(turn="left"), 2e-3, 4e-3),
    (lambda: synth.curved_road(turn="right"), 2e-3, 4e-3),
])
def test_projection_recovers_road_coordinates(road_fn, tol: float, tol_s: float) -> None:
    road = road_fn()
    s = scenario_on(road)
    g = lg.build(s.map)
    rng = np.random.default_rng(0)
    for lane in range(road.n_lanes):
        ss = rng.uniform(1.0, road.lane_length(lane) - 1.0, 60)
        dd = rng.uniform(-1.5, 1.5, 60)
        x, y, z, h = road.to_global(lane, ss, dd)
        c = g.project(np.stack([x, y], -1) - s.origin[:2], z - s.origin[2])
        fid = road.lane_feature_at(lane, ss)
        for i in range(ss.size):
            row = np.flatnonzero((c.q == i) & (g.lane_id[c.lane] == fid[i]))
            assert row.size == 1, (lane, i)
            r = row[0]
            assert c.d[r] == pytest.approx(dd[i], abs=tol)
            assert c.s[r] == pytest.approx(ss[i] - feature_start(road, lane, fid[i:i + 1])[0], abs=tol_s)
            assert abs(np.angle(np.exp(1j * (c.heading[r] - h[i])))) < 1.5 * tol + 1e-6
            assert c.dz[r] == pytest.approx(0.0, abs=1e-4) and c.beyond[r] == 0
        assert np.all(np.diff(c.q) >= 0)                       # sorted by query


def test_relations_and_sides() -> None:
    road = synth.straight_road(n_lanes=3, n_segments=2)
    g = lg.build(scenario_on(road).map)
    a = [g.lane_index(f) for f, _ in (road.lanes[k].feature_ids for k in range(3))]
    b = [g.lane_index(f) for _, f in (road.lanes[k].feature_ids for k in range(3))]
    assert min(a + b) >= 0 and g.n_lanes == 6
    assert g.rel[a[0], a[0]] == lg.REL_SAME
    assert g.rel[a[0], b[0]] == lg.REL_NEXT and g.rel[b[0], a[0]] == lg.REL_PREV
    assert g.rel[a[0], a[1]] == lg.REL_NB and g.rel[a[1], a[2]] == lg.REL_NB
    assert g.rel[a[0], b[1]] == lg.REL_NB_NEXT and g.rel[b[1], a[0]] == lg.REL_NB_NEXT
    assert g.rel[a[0], a[2]] == lg.REL_OTHER and g.rel[a[0], b[2]] == lg.REL_OTHER
    assert list(g.succ[a[1]]) == [b[1]] and list(g.pred[b[1]]) == [a[1]] and g.succ[b[1]].size == 0
    assert lg.side_of(g, a[1], a[0]) == SIDE_LEFT and lg.side_of(g, a[1], a[2]) == SIDE_RIGHT
    assert lg.side_of(g, a[0], a[2]) is None
    rows = g.neighbours(a[1])
    assert sorted(g.nb_other[rows].tolist()) == sorted([a[0], a[2]])
    assert (g.nb_self_start[rows] >= 0).all() and (g.nb_self_end[rows] <= g.n_pts[a[1]] - 1).all()


def test_overpass_height_difference() -> None:
    road = synth.overpass(n_lanes=2)
    s = scenario_on(road)
    g = lg.build(s.map)
    upper = 2                                                 # logical lanes 2, 3 are the upper road
    lower_z, upper_z = road.lanes[0].curve.z, road.lanes[upper].curve.z
    assert upper_z - lower_z == pytest.approx(6.0)
    # the point of the upper lane that is closest to the lower road's lane 0 (where they cross)
    ss = np.linspace(0.0, road.lane_length(upper), 2001)
    x, y, z, _ = road.to_global(upper, ss)
    d0 = np.abs(road.project(0, x, y)[1])
    i = int(np.argmin(d0))
    c = g.project(np.array([[x[i], y[i]]]) - s.origin[:2], np.array([z[i]]) - s.origin[2])
    up_ids = set(road.lanes[upper].feature_ids) | set(road.lanes[upper + 1].feature_ids)
    low_ids = set(road.lanes[0].feature_ids) | set(road.lanes[1].feature_ids)
    ids = g.lane_id[c.lane]
    on_up = np.isin(ids, list(up_ids))
    on_low = np.isin(ids, list(low_ids))
    assert on_up.any() and on_low.any()
    assert np.abs(c.dz[on_up]).max() < 1e-3 and np.abs(c.dz[on_low] - 6.0).max() < 1e-3


def test_beyond_the_ends_and_point_at() -> None:
    road = synth.straight_road(n_lanes=1, n_segments=1, length=100.0)
    s = scenario_on(road)
    g = lg.build(s.map)
    x, y, _, _ = road.to_global(0, np.array([-3.0, 50.0, 103.0]), np.zeros(3))
    c = g.project(np.stack([x, y], -1) - s.origin[:2])
    assert c.beyond.tolist() == [-1, 0, 1]
    np.testing.assert_allclose(c.over, [3.0, 0.0, 3.0], atol=1e-4)
    assert c.s[0] == pytest.approx(0.0) and c.s[2] == pytest.approx(g.length[0])
    assert c.d[1] == pytest.approx(0.0, abs=1e-4) and np.isnan(c.dz).all()
    p, h = g.point_at(0, np.array([0.0, 50.0, 1e9]))
    np.testing.assert_allclose(p[1], np.array([x[1], y[1]]) - s.origin[:2], atol=1e-4)
    np.testing.assert_allclose(p[2], g.xy[g.pt_start[0] + g.n_pts[0] - 1], atol=1e-9)    # clamped to the end
    assert np.allclose(h, h[0])


def test_bike_lanes_are_left_out_and_empty_maps_work() -> None:
    s = scenario_on(synth.straight_road(n_lanes=3, n_segments=1))
    m = s.map
    lanes = np.flatnonzero(m.kind == 1)
    sub = m.subtype.copy()
    sub[lanes[0]] = LANE_BIKE
    g = lg.build(dataclasses.replace(m, subtype=sub))
    assert g.n_lanes == lanes.size - 1 and lanes[0] not in g.feat
    none = dataclasses.replace(m, kind=np.zeros_like(m.kind))
    g0 = lg.build(none)
    assert g0.n_lanes == 0 and g0.tree is None and g0.rel.shape == (0, 0)
    c = g0.project(np.zeros((3, 2)))
    assert c.q.size == 0 and c.lane.size == 0


def test_crowded_points_are_searched_further() -> None:
    """With k = 2 every query saturates; the second, wider query must still find every lane within reach."""
    road = synth.straight_road(n_lanes=3, n_segments=2)
    s = scenario_on(road)
    g = lg.build(s.map)
    x, y, _, _ = road.to_global(1, np.array([30.0, 60.0]), np.zeros(2))
    q = np.stack([x, y], -1) - s.origin[:2]
    full, small = g.project(q), g.project(q, k=2)
    assert full.q.size == small.q.size and np.array_equal(full.lane, small.lane)
    np.testing.assert_allclose(full.d, small.d)
