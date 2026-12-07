"""Tests of the synthetic scenario generator (womdcut/synth.py).

Trajectories, crossing times, gaps and speeds of the ground truth are checked against INDEPENDENT closed-form
models written in this file (straight road with heading 0, circular road in polar coordinates), not against
the generator's own geometry code.
"""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from waymo_open_dataset.protos import map_pb2, scenario_pb2

from womdcut import scenario as sc
from womdcut import synth
from womdcut.synth import LaneChange, VehicleSpec

# no example database (nothing is written to a .hypothesis directory) and a fixed sequence of examples
HYP = dict(deadline=None, database=None, derandomize=True)

W = 3.7                    # lane width used throughout
OX, OY, OZ = 1000.0, 2000.0, 10.0   # default road origin


# ---------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------
def poly(mf: map_pb2.MapFeature) -> np.ndarray:
    pts = getattr(mf, mf.WhichOneof("feature_data")).polyline
    return np.array([[p.x, p.y, p.z] for p in pts])


def track_arrays(scn: scenario_pb2.Scenario) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n, n_steps = len(scn.tracks), len(scn.timestamps_seconds)
    names = {"x": "center_x", "y": "center_y", "z": "center_z", "heading": "heading", "vx": "velocity_x",
             "vy": "velocity_y", "length": "length", "width": "width", "height": "height"}
    out = {k: np.full((n, n_steps), np.nan) for k in names}
    valid = np.zeros((n, n_steps), dtype=bool)
    for i, tr in enumerate(scn.tracks):
        assert len(tr.states) == n_steps
        for t, s in enumerate(tr.states):
            valid[i, t] = s.valid
            if s.valid:
                for k, f in names.items():
                    out[k][i, t] = getattr(s, f)
    return out, valid


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def corners(x, y, h, length, width) -> np.ndarray:
    """Independent box corners [..., 4, 2]."""
    out = []
    for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        out.append(np.stack([x + a * length / 2 * np.cos(h) - b * width / 2 * np.sin(h),
                             y + a * length / 2 * np.sin(h) + b * width / 2 * np.cos(h)], axis=-1))
    return np.stack(out, axis=-2)


def q5(tau):
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def dq5(tau):
    return 30 * tau ** 2 * (1 - tau) ** 2


class Ref:
    """Independent closed-form model of a road that starts at (OX, OY) with heading 0.

    geom = ("straight",) or ("curve", radius_of_lane_0, "left" | "right"). Lane k is k * W to the right of
    lane 0. On the curve everything is expressed in polar coordinates about the centre of curvature.
    """

    def __init__(self, *geom):
        self.geom = geom
        if geom[0] == "curve":
            self.r0, self.turn = geom[1], geom[2]
            self.cx, self.cy = (OX, OY + self.r0) if self.turn == "left" else (OX, OY - self.r0)

    def radius(self, lane: int) -> float:
        return self.r0 + lane * W if self.turn == "left" else self.r0 - lane * W

    def state(self, v: VehicleSpec, t):
        """x, y, heading of the box at time(s) t."""
        t = np.asarray(t, dtype=float)
        s, sd = v.s0 + v.speed * t + 0.5 * v.accel * t * t, v.speed + v.accel * t
        d = dd = np.zeros_like(t)
        if v.lane_change is not None:
            lc = v.lane_change
            tau = np.clip((t - lc.t_start) / lc.duration, 0.0, 1.0)
            delta = W * (v.lane - lc.to_lane)   # a lower lane index is to the left, i.e. positive d
            d, dd = delta * q5(tau), delta * dq5(tau) / lc.duration
        if self.geom[0] == "straight":
            return OX + s, OY - v.lane * W + d, np.arctan2(dd, sd)
        ra = self.radius(v.lane)
        if self.turn == "left":   # counter-clockwise; left = towards the centre
            phi, r = -np.pi / 2 + s / ra, ra - d
            h = phi + np.pi / 2 + np.arctan2(dd, sd * r / ra)
        else:                     # clockwise; left = away from the centre
            phi, r = np.pi / 2 - s / ra, ra + d
            h = phi - np.pi / 2 + np.arctan2(dd, sd * r / ra)
        return self.cx + r * np.cos(phi), self.cy + r * np.sin(phi), h

    def lateral(self, lane: int, px, py):
        """Lateral coordinate (left positive) of points relative to the centreline of `lane`."""
        if self.geom[0] == "straight":
            return py - (OY - lane * W)
        r = np.hypot(px - self.cx, py - self.cy)
        return self.radius(lane) - r if self.turn == "left" else r - self.radius(lane)

    def arclength(self, lane: int, px, py):
        """Arc length along `lane` of the orthogonal projection of points (closed form)."""
        if self.geom[0] == "straight":
            return px - OX
        ang = np.arctan2(py - self.cy, px - self.cx)
        turned = wrap(ang + np.pi / 2) if self.turn == "left" else wrap(np.pi / 2 - ang)
        return turned * self.radius(lane)

    def road(self, n_lanes: int = 3, length: float = 300.0) -> synth.Road:
        if self.geom[0] == "straight":
            return synth.straight_road(n_lanes=n_lanes, length=length)
        return synth.curved_road(radius=self.r0, arc_length=length, turn=self.turn, n_lanes=n_lanes)


def all_roads() -> dict[str, synth.Road]:
    return {
        "straight": synth.straight_road(),
        "straight_stagger": synth.straight_road(n_lanes=4, length=123.4, heading=0.7, n_segments=3, stagger=7.3),
        "curve_left": synth.curved_road(),
        "curve_right": synth.curved_road(radius=80.0, arc_length=140.3, turn="right", n_lanes=2, heading=2.0,
                                         n_segments=3, stagger=5.2),
        "split_right": synth.split_road(),
        "split_left": synth.split_road(side="left", heading=-1.0),
        "merge_right": synth.merge_road(),
        "merge_left": synth.merge_road(side="left", heading=2.5),
        "junction_left": synth.junction(),
        "junction_right": synth.junction(turn="right", heading=0.4),
        "overpass": synth.overpass(),
    }


ROADS = all_roads()
MAPS = {name: {mf.id: mf for mf in road.map_features()} for name, road in ROADS.items()}
ROAD_NAMES = sorted(ROADS)


@pytest.fixture(scope="module")
def scenes91():
    return synth.scene_all(T=91)


def by_id(scenes) -> dict[str, tuple[scenario_pb2.Scenario, dict]]:
    return {scn.scenario_id: (scn, truth) for scn, truth in scenes}


# ---------------------------------------------------------------------------------------------------
# geometry primitives
# ---------------------------------------------------------------------------------------------------
@settings(max_examples=60, **HYP)
@given(st.lists(st.tuples(st.floats(5.0, 60.0), st.floats(-0.011, 0.011)), min_size=1, max_size=3),
       st.floats(0.0, 1.0), st.floats(-4.0, 4.0), st.floats(-3.0, 3.0))
def test_curve_eval_project_roundtrip(pieces, frac, d, heading):
    curve = synth.Curve.build(OX, OY, heading, OZ, pieces)
    s = frac * curve.length
    x, y, h, _ = curve.eval(s, d)
    s2, d2 = curve.project(x, y)
    assert abs(float(s2) - s) < 1e-7 and abs(float(d2) - d) < 1e-7
    # the parallel curve is a curve again and agrees with the offset evaluation
    off = curve.offset(d)
    xo, yo, ho, _ = off.eval(curve.station_on_offset(s, d))
    assert math.hypot(float(xo - x), float(yo - y)) < 1e-8 and abs(float(ho - h)) < 1e-9
    # tangent = numerical derivative of the position
    eps = 1e-4
    xa, ya, _, _ = curve.eval(s - eps)
    xb, yb, _, _ = curve.eval(s + eps)
    xc, yc, hc, _ = curve.eval(s)
    if eps < s < curve.length - eps:
        assert abs(float(wrap(math.atan2(yb - ya, xb - xa) - hc))) < 1e-4
        assert abs(math.hypot(xb - xa, yb - ya) - 2 * eps) < 1e-9


def test_curve_arc_against_polar_form():
    ref = Ref("curve", 150.0, "left")
    curve = synth.Curve.build(OX, OY, 0.0, OZ, [(300.0, 1.0 / 150.0)])
    s = np.linspace(0.0, 300.0, 601)
    x, y, h, k = curve.eval(s, 1.3)
    r = 150.0 - 1.3
    assert np.allclose(x, ref.cx + r * np.cos(-np.pi / 2 + s / 150.0), atol=1e-9)
    assert np.allclose(y, ref.cy + r * np.sin(-np.pi / 2 + s / 150.0), atol=1e-9)
    assert np.allclose(h, s / 150.0) and np.allclose(k, 1.0 / 150.0)


def test_s_curve_shifts_by_one_lane():
    for shift in (W, -W):
        c = synth.Curve.build(0.0, 0.0, 0.0, 0.0, synth._s_curve(shift, 60.0))
        x, y, h, _ = c.eval(c.length)
        assert abs(x - 60.0) < 1e-9 and abs(y - shift) < 1e-9 and abs(h) < 1e-12
        assert c.length > 60.0


# ---------------------------------------------------------------------------------------------------
# map content
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ROAD_NAMES)
def test_feature_ids_unique_and_kinds(name):
    feats = ROADS[name].map_features()
    ids = [mf.id for mf in feats]
    assert len(ids) == len(set(ids)) and min(ids) >= synth.FIRST_FEATURE_ID
    kinds = {mf.WhichOneof("feature_data") for mf in feats}
    assert kinds <= {"lane", "road_line", "road_edge"} and "lane" in kinds and "road_edge" in kinds
    for mf in feats:
        if mf.HasField("road_line"):
            assert mf.road_line.type == map_pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE
        elif mf.HasField("road_edge"):
            assert mf.road_edge.type == map_pb2.RoadEdge.TYPE_ROAD_EDGE_BOUNDARY
        else:
            assert mf.lane.type == map_pb2.LaneCenter.TYPE_SURFACE_STREET and mf.lane.speed_limit_mph > 0


@pytest.mark.parametrize("name", ROAD_NAMES)
def test_polyline_spacing(name):
    for mf in MAPS[name].values():
        p = poly(mf)
        assert len(p) >= 3
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        assert np.all(np.abs(step[:-1] - 0.5) < 1e-3), (name, mf.id)
        assert 1e-6 < step[-1] < 0.5 + 1e-3, (name, mf.id, step[-1])


@pytest.mark.parametrize("name", ROAD_NAMES)
def test_entry_exit_consistent(name):
    lanes = {i: mf for i, mf in MAPS[name].items() if mf.HasField("lane")}
    n_links = 0
    for i, mf in lanes.items():
        assert len(set(mf.lane.exit_lanes)) == len(mf.lane.exit_lanes)
        for j in mf.lane.exit_lanes:
            assert i in lanes[j].lane.entry_lanes
            # the downstream lane starts where this one ends, with the same direction
            a, b = poly(mf), poly(lanes[j])
            assert np.linalg.norm(a[-1] - b[0]) < 1e-6
            da, db = a[-1] - a[-2], b[1] - b[0]
            assert abs(wrap(math.atan2(da[1], da[0]) - math.atan2(db[1], db[0]))) < 0.05
            n_links += 1
        for j in mf.lane.entry_lanes:
            assert i in lanes[j].lane.exit_lanes
    assert n_links == sum(len(mf.lane.entry_lanes) for mf in lanes.values())
    # every logical lane is a chain of consecutive lane features
    for lane in ROADS[name].lanes:
        for a, b in zip(lane.feature_ids[:-1], lane.feature_ids[1:], strict=True):
            assert b in lanes[a].lane.exit_lanes and a in lanes[b].lane.entry_lanes
        assert math.isclose(lane.breaks[-1], lane.curve.length) and len(lane.breaks) == len(lane.feature_ids) + 1


def _side(a: np.ndarray, i: int, p: np.ndarray) -> float:
    """Signed lateral position (left positive) of point p relative to polyline a at index i."""
    j = min(i, len(a) - 2)
    t = (a[j + 1] - a[j])[:2]
    t = t / np.linalg.norm(t)
    v = (p - a[i])[:2]
    return float(t[0] * v[1] - t[1] * v[0])


@pytest.mark.parametrize("name", ROAD_NAMES)
def test_neighbors_in_bounds_symmetric_and_placed(name):
    feats = MAPS[name]
    lanes = {i: mf for i, mf in feats.items() if mf.HasField("lane")}
    polys = {i: poly(mf) for i, mf in feats.items()}
    for i, mf in lanes.items():
        for nbs, mirror, sign in ((mf.lane.left_neighbors, "right_neighbors", 1.0),
                                  (mf.lane.right_neighbors, "left_neighbors", -1.0)):
            for nb in nbs:
                j = nb.feature_id
                assert j in lanes and j != i
                na, nb_len = len(polys[i]), len(polys[j])
                assert 0 <= nb.self_start_index < nb.self_end_index <= na - 1
                assert 0 <= nb.neighbor_start_index < nb.neighbor_end_index <= nb_len - 1
                # symmetric: the neighbour lists this lane on its other side with swapped ranges
                back = [m for m in getattr(lanes[j].lane, mirror) if m.feature_id == i
                        and (m.self_start_index, m.self_end_index) == (nb.neighbor_start_index, nb.neighbor_end_index)
                        and (m.neighbor_start_index, m.neighbor_end_index) == (nb.self_start_index, nb.self_end_index)]
                assert len(back) == 1
                # geometry: the two stretches face each other, one lane width apart, on the stated side
                for ia, ib in ((nb.self_start_index, nb.neighbor_start_index),
                               (nb.self_end_index, nb.neighbor_end_index)):
                    lat = _side(polys[i], ia, polys[j][ib])
                    assert abs(lat - sign * W) < 0.05, (name, i, j, lat)
                    assert np.linalg.norm(polys[i][ia] - polys[j][ib]) < math.hypot(W, 0.51)
                # same direction, same height
                assert abs(polys[i][0, 2] - polys[j][0, 2]) < 1e-9
                # boundary segments of the neighbour entry: road lines, inside the self range, covering it
                assert len(nb.boundaries) >= 1
                for seg in nb.boundaries:
                    assert feats[seg.boundary_feature_id].HasField("road_line")
                    assert seg.boundary_type == map_pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE
                    assert nb.self_start_index <= seg.lane_start_index < seg.lane_end_index <= nb.self_end_index
                    bl = polys[seg.boundary_feature_id]
                    for idx in (seg.lane_start_index, seg.lane_end_index):
                        k = int(np.argmin(np.linalg.norm(bl - polys[i][idx], axis=1)))
                        assert abs(_side(polys[i], idx, bl[k]) - sign * W / 2) < 0.02
                assert min(s.lane_start_index for s in nb.boundaries) == nb.self_start_index
                assert max(s.lane_end_index for s in nb.boundaries) == nb.self_end_index


@pytest.mark.parametrize("name", ROAD_NAMES)
def test_boundaries_in_bounds_and_placed(name):
    feats = MAPS[name]
    polys = {i: poly(mf) for i, mf in feats.items()}
    n_seg = 0
    for i, mf in feats.items():
        if not mf.HasField("lane"):
            continue
        for segs, sign in ((mf.lane.left_boundaries, 1.0), (mf.lane.right_boundaries, -1.0)):
            for seg in segs:
                n_seg += 1
                b = feats[seg.boundary_feature_id]
                assert b.HasField("road_line") or b.HasField("road_edge")
                is_line = b.HasField("road_line")
                expect = map_pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE if is_line else map_pb2.RoadLine.TYPE_UNKNOWN
                assert seg.boundary_type == expect
                assert 0 <= seg.lane_start_index < seg.lane_end_index <= len(polys[i]) - 1
                bl = polys[seg.boundary_feature_id]
                for idx in (seg.lane_start_index, (seg.lane_start_index + seg.lane_end_index) // 2, seg.lane_end_index):
                    k = int(np.argmin(np.linalg.norm(bl - polys[i][idx], axis=1)))
                    assert abs(_side(polys[i], idx, bl[k]) - sign * W / 2) < 0.02, (name, i, seg.boundary_feature_id)
            # consecutive segments tile the lane without overlap beyond a shared point
            order = sorted(segs, key=lambda s: s.lane_start_index)
            for a, b2 in zip(order[:-1], order[1:], strict=True):
                assert 0 <= b2.lane_start_index - a.lane_end_index <= 1
    assert n_seg > 0


def test_parallel_lanes_have_full_boundaries_and_neighbors():
    """On straight and curved roads every lane feature is bounded on both sides over its whole length and
    lists the adjacent lanes over its whole length."""
    for name in ("straight", "straight_stagger", "curve_left", "curve_right", "overpass"):
        road, feats = ROADS[name], MAPS[name]
        for k, lane in enumerate(road.lanes):
            per_road = road.n_lanes // 2 if name == "overpass" else road.n_lanes
            for fid in lane.feature_ids:
                m, n = feats[fid].lane, len(poly(feats[fid]))
                for segs in (m.left_boundaries, m.right_boundaries):
                    assert min(s.lane_start_index for s in segs) == 0 and max(s.lane_end_index for s in segs) == n - 1
                has_left, has_right = k % per_road > 0, k % per_road < per_road - 1
                for nbs, has, other in ((m.left_neighbors, has_left, k - 1), (m.right_neighbors, has_right, k + 1)):
                    assert bool(len(nbs)) == has
                    if has:
                        assert {nb.feature_id for nb in nbs} <= set(road.lanes[other].feature_ids)
                        assert min(nb.self_start_index for nb in nbs) == 0
                        assert max(nb.self_end_index for nb in nbs) == n - 1
                # outer boundaries are road edges, inner ones road lines
                left_kinds = {feats[s.boundary_feature_id].WhichOneof("feature_data") for s in m.left_boundaries}
                right_kinds = {feats[s.boundary_feature_id].WhichOneof("feature_data") for s in m.right_boundaries}
                assert left_kinds == ({"road_line"} if has_left else {"road_edge"})
                assert right_kinds == ({"road_line"} if has_right else {"road_edge"})


def test_staggered_cuts_give_partial_overlaps():
    road, feats = ROADS["straight_stagger"], MAPS["straight_stagger"]
    multi_nb = multi_bd = partial = 0
    for lane in road.lanes:
        for fid in lane.feature_ids:
            m, n = feats[fid].lane, len(poly(feats[fid]))
            multi_nb += len(m.right_neighbors) > 1
            multi_bd += len(m.right_boundaries) > 1
            partial += any((nb.self_start_index, nb.self_end_index) != (0, n - 1) for nb in m.right_neighbors)
    assert multi_nb > 0 and multi_bd > 0 and partial > 0


@pytest.mark.parametrize("name", ROAD_NAMES)
def test_to_global_matches_polylines_and_lane_order(name):
    road, feats = ROADS[name], MAPS[name]
    for lane in road.lanes:
        for j, fid in enumerate(lane.feature_ids):
            p = poly(feats[fid])
            u = np.minimum(np.arange(len(p)) * 0.5, lane.breaks[j + 1] - lane.breaks[j])
            x, y, z, h = road.to_global(lane.index, lane.breaks[j] + u)
            assert np.allclose(np.column_stack([x, y, z]), p, atol=1e-6)
            assert np.all((h >= -np.pi) & (h < np.pi))
            mid = len(p) // 2
            assert int(road.lane_feature_at(lane.index, lane.breaks[j] + u[mid])) == fid
        # d > 0 is to the left of the direction of travel
        s = 0.37 * lane.curve.length
        x0, y0, _, h0 = road.to_global(lane.index, s)
        x1, y1, _, _ = road.to_global(lane.index, s, 1.0)
        assert np.allclose([x1 - x0, y1 - y0], [-math.sin(h0), math.cos(h0)], atol=1e-9)
        sp, dp = road.project(lane.index, x1, y1)
        assert abs(float(sp) - s) < 1e-7 and abs(float(dp) - 1.0) < 1e-7


@pytest.mark.parametrize("name", ["straight", "straight_stagger", "curve_left", "curve_right"])
def test_lane_zero_is_leftmost(name):
    road = ROADS[name]
    for k in range(road.n_lanes - 1):
        x, y, _, _ = road.to_global(k + 1, 0.4 * road.lane_length(k + 1))
        _, d = road.project(k, x, y)
        assert abs(float(d) + W) < 1e-7   # lane k + 1 is one lane width to the RIGHT of lane k


def test_straight_road_closed_form():
    feats = MAPS["straight"]
    road = ROADS["straight"]
    assert road.n_lanes == 3 and all(len(lane.feature_ids) == 2 for lane in road.lanes)
    for k, lane in enumerate(road.lanes):
        p = np.concatenate([poly(feats[f]) for f in lane.feature_ids])
        assert np.allclose(p[:, 1], OY - k * W) and np.allclose(p[:, 2], OZ)
        assert p[0, 0] == OX and abs(p[-1, 0] - (OX + 400.0)) < 1e-9
        assert len(poly(feats[lane.feature_ids[0]])) == 401
    ys = sorted({round(float(poly(mf)[0, 1]), 6) for mf in feats.values() if mf.HasField("road_line")})
    assert ys == [round(OY - 1.5 * W, 6), round(OY - 0.5 * W, 6)]
    ys = sorted({round(float(poly(mf)[0, 1]), 6) for mf in feats.values() if mf.HasField("road_edge")})
    assert ys == [round(OY - 2.5 * W, 6), round(OY + 0.5 * W, 6)]


def test_rotated_straight_road_closed_form():
    h = 0.7
    road, feats = ROADS["straight_stagger"], MAPS["straight_stagger"]      # 4 lanes, 123.4 m, heading 0.7
    for k, lane in enumerate(road.lanes):
        for j, fid in enumerate(lane.feature_ids):
            p = poly(feats[fid])
            s = lane.breaks[j] + np.minimum(np.arange(len(p)) * 0.5, lane.breaks[j + 1] - lane.breaks[j])
            assert np.allclose(p[:, 0], OX + s * math.cos(h) + k * W * math.sin(h), atol=1e-9)
            assert np.allclose(p[:, 1], OY + s * math.sin(h) - k * W * math.cos(h), atol=1e-9)
        assert lane.breaks.tolist() == pytest.approx([0.0, 123.4 / 3 + 7.3 * k, 246.8 / 3 + 7.3 * k, 123.4])
    x, y, z, hh = road.to_global(2, 50.0, 1.0)
    assert (x, y, z, hh) == pytest.approx((OX + 50 * math.cos(h) + (2 * W - 1) * math.sin(h),
                                           OY + 50 * math.sin(h) - (2 * W - 1) * math.cos(h), OZ, h))


@pytest.mark.parametrize("turn", ["left", "right"])
def test_curved_road_closed_form(turn):
    ref = Ref("curve", 150.0, turn)
    road = synth.curved_road(turn=turn)
    feats = {mf.id: mf for mf in road.map_features()}
    for k, lane in enumerate(road.lanes):
        rk = ref.radius(k)
        assert math.isclose(lane.curve.length, 300.0 * rk / 150.0, rel_tol=1e-12)
        p = np.concatenate([poly(feats[f]) for f in lane.feature_ids])
        assert np.allclose(np.hypot(p[:, 0] - ref.cx, p[:, 1] - ref.cy), rk, atol=1e-9)
        assert np.allclose(p[0, :2], [OX, OY - k * W], atol=1e-9)
        # all lanes are cut on the same radial line
        ends = poly(feats[lane.feature_ids[0]])[-1]
        ang = math.atan2(ends[1] - ref.cy, ends[0] - ref.cx)
        assert abs(abs(wrap(ang - (-np.pi / 2 if turn == "left" else np.pi / 2))) - 1.0) < 1e-9  # 150 m / 150 m
    radii = sorted(round(float(np.hypot(*(poly(mf)[5, :2] - [ref.cx, ref.cy]))), 6)
                   for mf in feats.values() if not mf.HasField("lane"))
    expect = sorted({round(ref.radius(0) + s * (b - 0.5) * W, 6) for b in range(4)
                     for s in [1.0 if turn == "left" else -1.0]})
    assert sorted(set(radii)) == expect


@pytest.mark.parametrize("turn", ["left", "right"])
def test_junction_topology(turn):
    road = ROADS[f"junction_{turn}"]
    feats = MAPS[f"junction_{turn}"]
    i_turn, i_through = (0, 1) if turn == "left" else (1, 0)
    assert [lane.label for lane in road.lanes][i_turn] == "turn"
    approach, conn_r, exit_r = road.lanes[i_turn].feature_ids
    approach2, conn_t, exit_t = road.lanes[i_through].feature_ids
    assert approach == approach2 and set(feats[approach].lane.exit_lanes) == {conn_r, conn_t}
    for c in (conn_r, conn_t):   # lanes inside the intersection: no boundaries, no neighbours
        m = feats[c].lane
        assert not m.left_boundaries and not m.right_boundaries and not m.left_neighbors and not m.right_neighbors
        assert m.interpolating and list(m.entry_lanes) == [approach]
    for f in (approach, exit_r, exit_t):
        m = feats[f].lane
        assert len(m.left_boundaries) == 1 and len(m.right_boundaries) == 1 and not m.interpolating
        assert not m.left_neighbors and not m.right_neighbors
    assert set(road.signal_lanes) == {conn_r, conn_t}
    # the turn is a quarter circle of radius 15 m to the stated side; the through movement keeps its direction
    h_in = road.to_global(i_turn, 50.0)[3]
    h_out = road.to_global(i_turn, road.lane_length(i_turn) - 1.0)[3]
    assert abs(wrap(h_out - h_in) - (np.pi / 2 if turn == "left" else -np.pi / 2)) < 1e-9
    assert math.isclose(road.lane_length(i_turn), 100.0 + 15.0 * np.pi / 2 + 150.0)
    assert abs(wrap(road.to_global(i_through, 270.0)[3] - h_in)) < 1e-12
    # lane 0 is the leftmost: after the junction the turn exit lies to the left (right) of the through lane
    x, y, _, _ = road.to_global(i_turn, road.lane_length(i_turn) - 1.0)
    d = float(road.project(i_through, x, y)[1])
    assert d > 50.0 if turn == "left" else d < -50.0


@pytest.mark.parametrize("side", ["left", "right"])
def test_split_and_merge_topology(side):
    i_main, i_other = (0, 1) if side == "right" else (1, 0)
    sign = -1.0 if side == "right" else 1.0   # where the branch / ramp lies relative to the through lane

    road, feats = ROADS[f"split_{side}"], MAPS[f"split_{side}"]
    assert road.lanes[i_main].label == "through" and road.lanes[i_other].label == "branch"
    stem, taper_t, par_t = road.lanes[i_main].feature_ids
    stem2, taper_b, par_b = road.lanes[i_other].feature_ids
    assert stem == stem2 and set(feats[stem].lane.exit_lanes) == {taper_t, taper_b}
    assert math.isclose(road.lane_length(i_main), 400.0) and road.lane_length(i_other) > 400.0
    for f in (taper_t, taper_b):
        m = feats[f].lane
        assert not m.left_neighbors and not m.right_neighbors
        assert len(m.left_boundaries) + len(m.right_boundaries) == 1   # only the outer road edge
    outer = feats[taper_b].lane.left_boundaries if side == "left" else feats[taper_b].lane.right_boundaries
    assert len(outer) == 1 and feats[outer[0].boundary_feature_id].HasField("road_edge")
    # in the parallel zone the branch is exactly one lane width beside the through lane and they are neighbours
    x, y, _, _ = road.to_global(i_other, road.lane_length(i_other) - 100.0)
    s, d = road.project(i_main, x, y)
    assert abs(float(d) - sign * W) < 1e-9 and abs(float(s) - 300.0) < 1e-9
    nbs = feats[par_t].lane.right_neighbors if side == "right" else feats[par_t].lane.left_neighbors
    assert [nb.feature_id for nb in nbs] == [par_b]
    assert not road.merge_points

    road, feats = ROADS[f"merge_{side}"], MAPS[f"merge_{side}"]
    assert road.lanes[i_main].label == "through" and road.lanes[i_other].label == "ramp"
    par_t, taper_t, down = road.lanes[i_main].feature_ids
    par_r, taper_r, down2 = road.lanes[i_other].feature_ids
    assert down == down2 and set(feats[down].lane.entry_lanes) == {taper_t, taper_r}
    assert list(feats[taper_r].lane.exit_lanes) == [down] and list(feats[taper_t].lane.exit_lanes) == [down]
    for f in (taper_t, taper_r):
        m = feats[f].lane
        assert not m.left_neighbors and not m.right_neighbors
        assert len(m.left_boundaries) + len(m.right_boundaries) == 1
    x, y, _, _ = road.to_global(i_other, 60.0)
    assert abs(float(road.project(i_main, x, y)[1]) - sign * W) < 1e-9
    (mp,) = road.merge_points
    assert (mp.lane, mp.into_lane) == (i_other, i_main) and math.isclose(mp.s, road.lanes[i_other].breaks[2])
    xr, yr, _, hr = road.to_global(i_other, mp.s)        # the ramp ends on the through centreline, tangent to it
    xt, yt, _, ht = road.to_global(i_main, 180.0)
    assert math.hypot(xr - xt, yr - yt) < 1e-9 and abs(wrap(hr - ht)) < 1e-12
    # the S-curve is smooth: no kink between consecutive polyline chords along the ramp
    p = np.concatenate([poly(feats[f])[:-1] for f in (par_r, taper_r, down)])
    ang = np.unwrap(np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0])))
    assert np.abs(np.diff(ang)).max() < 0.004


def test_overpass_levels_differ_by_six_metres():
    road, feats = ROADS["overpass"], MAPS["overpass"]
    assert road.n_lanes == 4
    lower = np.concatenate([poly(feats[f]) for k in (0, 1) for f in road.lanes[k].feature_ids])
    upper = np.concatenate([poly(feats[f]) for k in (2, 3) for f in road.lanes[k].feature_ids])
    assert np.allclose(lower[:, 2], OZ) and np.allclose(upper[:, 2], OZ + 6.0)
    # points of the two roads that coincide in plan view (the crossing) are 6 m apart in height
    dxy = np.linalg.norm(lower[:, None, :2] - upper[None, :, :2], axis=2)
    i, j = np.nonzero(dxy < 0.36)
    assert len(i) >= 4   # 2 x 2 lane centrelines cross
    assert np.allclose(upper[j, 2] - lower[i, 2], 6.0)
    # every map feature of the crossing area is on one of the two levels, and the roads are not connected
    for k in (0, 1):
        for f in road.lanes[k].feature_ids:
            m = feats[f].lane
            linked = set(m.entry_lanes) | set(m.exit_lanes) | {n.feature_id for n in m.left_neighbors} \
                | {n.feature_id for n in m.right_neighbors}
            assert all(abs(poly(feats[g])[0, 2] - OZ) < 1e-9 for g in linked)
    # the leftmost lanes cross at half their length
    xl, yl, _, hl = road.to_global(0, 150.0)
    xu, yu, zu, hu = road.to_global(2, 150.0)
    assert math.hypot(xl - xu, yl - yu) < 1e-9 and abs(wrap(hu - hl) - np.pi / 2) < 1e-12 and zu == OZ + 6.0


# ---------------------------------------------------------------------------------------------------
# scenario protos
# ---------------------------------------------------------------------------------------------------
def test_every_scene_builds_and_roundtrips(scenes91):
    assert len(scenes91) == 9 == len(synth.SCENES)
    ids = [scn.scenario_id for scn, _ in scenes91]
    assert len(set(ids)) == 9
    for scn, truth in scenes91:
        data = scn.SerializeToString()
        back = scenario_pb2.Scenario.FromString(data)
        assert back == scn and back.SerializeToString() == data
        n_steps = len(back.timestamps_seconds)
        assert n_steps == 91 == truth["n_steps"] and back.current_time_index == 10
        assert np.allclose(np.diff(back.timestamps_seconds), 0.1, atol=1e-12) and back.timestamps_seconds[0] == 0.0
        assert len(back.dynamic_map_states) == n_steps and not any(len(d.lane_states) for d in back.dynamic_map_states)
        assert not back.objects_of_interest and not back.tracks_to_predict
        # the SDC
        sdc = back.tracks[back.sdc_track_index]
        assert back.sdc_track_index == truth["sdc_track_index"] and sdc.id == truth["sdc_object_id"]
        assert sdc.object_type == scenario_pb2.Track.TYPE_VEHICLE and all(s.valid for s in sdc.states)
        # ids differ from indices and are unique
        tid = [tr.id for tr in back.tracks]
        assert len(set(tid)) == len(tid) and all(i != k for k, i in enumerate(tid))
        assert tid == truth["object_id"].tolist()
        # states equal the exact model up to float32 rounding
        arr, valid = track_arrays(back)
        assert valid.all() and np.array_equal(valid, truth["valid"])
        for k in ("x", "y", "z"):
            assert np.array_equal(arr[k], truth[k])
        for k in ("heading", "vx", "vy"):
            assert np.allclose(arr[k], truth[k], rtol=1e-6, atol=1e-6)
        assert np.all((arr["heading"] >= -np.pi - 1e-6) & (arr["heading"] <= np.pi + 1e-6))
        for k in ("length", "width", "height"):
            assert np.allclose(arr[k], truth[k][:, None], rtol=1e-6)
        ground = [[truth["road"].lanes[lane].curve.z] for lane in truth["lane"][:, 0]]
        assert np.allclose(arr["z"] - arr["height"] / 2, ground, atol=1e-6)


def test_scenes_build_for_20s_segments():
    scenes = synth.scene_all(T=199)
    for scn, truth in scenes:
        assert len(scn.timestamps_seconds) == 199 and all(len(tr.states) == 199 for tr in scn.tracks)
        assert truth["valid"].all()
    scn, truth = synth.scene_cutin_curve(T=199, turn="right")        # the mirrored curve scene
    (lc,) = truth["lane_changes"]
    assert scn.scenario_id == "synth_cutin_curve_right" and truth["road"].name == "curve_right"
    assert lc["direction"] == "left" and lc["lag_is_sdc"] and lc["lead_id"] == truth["object_id"][0]
    merge = by_id(scenes)["synth_merge"][1]
    assert [m["track_index"] for m in merge["merges"]] == [1, 3]
    late = merge["merges"][1]
    assert late["t_merge"] > 9.0 and late["lead_is_sdc"] and late["lag_id"] is None and late["lead_gap_merge"] > 5.0


def _boxes_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Separating-axis test for two sets of rectangles [T, 4, 2]; True where they overlap."""
    hit = np.ones(len(a), dtype=bool)
    for box in (a, b):
        for e in (box[:, 1] - box[:, 0], box[:, 3] - box[:, 0]):      # the two edge directions of the box
            pa = np.einsum("tcj,tj->tc", a, e)
            pb = np.einsum("tcj,tj->tc", b, e)
            hit &= (pa.max(axis=1) > pb.min(axis=1)) & (pb.max(axis=1) > pa.min(axis=1))
    return hit


def test_scene_vehicles_never_collide():
    for scn, truth in synth.scene_all(T=199):
        n = len(scn.tracks)
        box = [corners(truth["x"][i], truth["y"][i], truth["heading"][i], truth["length"][i], truth["width"][i])
               for i in range(n)]
        ground = truth["z"][:, 0] - truth["height"] / 2
        for i in range(n):
            for j in range(i + 1, n):
                if abs(ground[i] - ground[j]) < 1.0:
                    assert not _boxes_overlap(box[i], box[j]).any(), (scn.scenario_id, i, j)
    assert _boxes_overlap(corners(np.zeros(1), np.zeros(1), np.zeros(1), 4.0, 2.0),
                          corners(np.array([3.0]), np.array([1.5]), np.array([0.5]), 4.0, 2.0)).all()
    assert not _boxes_overlap(corners(np.zeros(1), np.zeros(1), np.zeros(1), 4.0, 2.0),
                              corners(np.array([0.0]), np.array([2.1]), np.array([0.0]), 4.0, 2.0)).any()


def test_velocities_match_finite_differences(scenes91):
    for scn, _ in scenes91:
        arr, valid = track_arrays(scn)
        assert valid.all()
        for k, vk in (("x", "vx"), ("y", "vy")):
            fd = (arr[k][:, 2:] - arr[k][:, :-2]) / 0.2
            # 0.1 m/s covers the O(dt * acceleration jump / 4) error where the curvature or the braking is
            # discontinuous (junction, merge taper, standstill); elsewhere the error is below 0.01 m/s
            assert np.abs(fd - arr[vk][:, 1:-1]).max() < 0.1, scn.scenario_id
        if scn.scenario_id in ("synth_cutin_straight", "synth_cutin_hdv_target", "synth_cutin_curve_left",
                               "synth_intervening_vehicle", "synth_overpass"):
            for k, vk in (("x", "vx"), ("y", "vy")):
                fd = (arr[k][:, 2:] - arr[k][:, :-2]) / 0.2
                assert np.abs(fd - arr[vk][:, 1:-1]).max() < 0.01, scn.scenario_id


def test_velocity_is_exact_derivative_and_heading_follows_it():
    """Continuous-time check at 0.1 ms: velocity = d(position)/dt and heading = direction of the velocity."""
    cases = [
        (synth.straight_road(heading=0.8), VehicleSpec(4.8, 2.0, 1.6, 0, 10.0, 12.0, 0.7, LaneChange(1.1, 3.6, 1))),
        (synth.curved_road(turn="left"), VehicleSpec(4.8, 2.0, 1.6, 2, 10.0, 12.0, -0.3, LaneChange(0.9, 4.2, 1))),
        (synth.curved_road(turn="right", radius=90.0),
         VehicleSpec(4.8, 2.0, 1.6, 0, 5.0, 9.0, 0.4, LaneChange(2.0, 5.0, 1))),
        (synth.junction(), VehicleSpec(4.8, 2.0, 1.6, 0, 70.0, 7.0)),
        (synth.merge_road(), VehicleSpec(4.8, 2.0, 1.6, 1, 60.0, 11.0)),
        (synth.split_road(), VehicleSpec(4.8, 2.0, 1.6, 1, 60.0, 11.0)),
    ]
    rng = np.random.default_rng(1)
    for road, spec in cases:
        t = rng.uniform(0.2, 8.8, 400)
        h = 1e-4
        a, b, c = (synth.vehicle_state(road, spec, t + e) for e in (-h, h, 0.0))
        # 2e-4 m/s bounds the error at the few instants where the path curvature jumps
        assert np.abs((b["x"] - a["x"]) / (2 * h) - c["vx"]).max() < 2e-4
        assert np.abs((b["y"] - a["y"]) / (2 * h) - c["vy"]).max() < 2e-4
        assert np.abs(wrap(c["heading"] - np.arctan2(c["vy"], c["vx"]))).max() < 1e-12
        assert np.allclose(c["speed"], np.hypot(c["vx"], c["vy"]))
        assert np.all(c["z"] == road.lanes[spec.lane].curve.z + 0.8)


def test_heading_is_velocity_direction_in_protos(scenes91):
    for scn, truth in scenes91:
        arr, _ = track_arrays(scn)
        moving = np.hypot(arr["vx"], arr["vy"]) > 0.05
        err = wrap(arr["heading"] - np.arctan2(arr["vy"], arr["vx"]))
        assert np.abs(err[moving]).max() < 1e-5, scn.scenario_id
        if scn.scenario_id == "synth_no_lane_change":
            # tracks 3 and 4 stand still from 6.0 s / 7.5 s on: zero velocity, heading = lane direction
            assert np.all(arr["vx"][3, 61:] == 0.0) and np.all(arr["vy"][4, 76:] == 0.0)
            assert np.allclose(arr["heading"][3:5, 80:], 2.7, atol=1e-6)
            assert np.allclose(truth["s"][3, 61:], 60.0 + 9.0 ** 2 / 3.0) and np.allclose(truth["s"][4, 76:], 53.75)
            assert np.ptp(arr["x"][3, 61:]) == 0.0


def test_lane_change_follows_quintic_closed_form():
    road = synth.straight_road()
    spec = VehicleSpec(4.8, 2.0, 1.6, lane=0, s0=10.0, speed=11.0, accel=0.5, lane_change=LaneChange(1.03, 3.7, 1))
    other = VehicleSpec(4.8, 2.0, 1.6, lane=2, s0=40.0, speed=10.0, lane_change=LaneChange(0.4, 5.0, 1))
    scn, truth = synth.build_scenario(road, [spec, other], T=91, sdc=1)
    arr, _ = track_arrays(scn)
    t = np.arange(91) * 0.1
    tau = np.clip((t - 1.03) / 3.7, 0.0, 1.0)
    assert np.allclose(arr["x"][0], OX + 10.0 + 11.0 * t + 0.25 * t * t, atol=1e-9)
    assert np.allclose(arr["y"][0], OY - W * q5(tau), atol=1e-9)
    assert np.allclose(arr["vx"][0], 11.0 + 0.5 * t, atol=1e-5)
    assert np.allclose(arr["vy"][0], -W * dq5(tau) / 3.7, atol=1e-5)
    tau = np.clip((t - 0.4) / 5.0, 0.0, 1.0)
    assert np.allclose(arr["y"][1], OY - 2 * W + W * q5(tau), atol=1e-9)
    assert arr["y"][0, 0] == OY and abs(arr["y"][0, -1] - (OY - W)) < 1e-12
    assert np.allclose(arr["z"], OZ + 0.8)
    assert [lc["direction"] for lc in truth["lane_changes"]] == ["right", "left"]


def test_generator_matches_independent_models():
    cases = [
        (Ref("straight"), VehicleSpec(4.8, 2.0, 1.6, 2, 10.0, 12.0, 0.4, LaneChange(1.1, 3.6, 1))),
        (Ref("curve", 150.0, "left"), VehicleSpec(4.8, 2.0, 1.6, 2, 10.0, 12.0, -0.3, LaneChange(0.9, 4.2, 1))),
        (Ref("curve", 150.0, "left"), VehicleSpec(4.8, 2.0, 1.6, 0, 10.0, 12.0, 0.0, LaneChange(0.9, 4.2, 1))),
        (Ref("curve", 90.0, "right"), VehicleSpec(4.8, 2.0, 1.6, 0, 5.0, 9.0, 0.4, LaneChange(2.0, 5.0, 1))),
        (Ref("curve", 90.0, "right"), VehicleSpec(4.8, 2.0, 1.6, 2, 5.0, 9.0, 0.0, LaneChange(2.0, 5.0, 1))),
        (Ref("curve", 90.0, "right"), VehicleSpec(4.8, 2.0, 1.6, 1, 5.0, 9.0, 0.2)),
    ]
    t = np.linspace(0.0, 9.0, 9001)
    for ref, spec in cases:
        got = synth.vehicle_state(ref.road(), spec, t)
        x, y, h = ref.state(spec, t)
        assert np.abs(got["x"] - x).max() < 1e-9 and np.abs(got["y"] - y).max() < 1e-9
        assert np.abs(wrap(got["heading"] - h)).max() < 1e-11


# ---------------------------------------------------------------------------------------------------
# ground truth: timing
# ---------------------------------------------------------------------------------------------------
def brute_force_times(ref: Ref, spec: VehicleSpec, step: float = 1e-3) -> dict[str, float]:
    """Crossing times from the independent model, on a 1 ms grid: the first grid time at which each
    condition holds (so the true instant lies in the preceding millisecond)."""
    lc = spec.lane_change
    sign = 1.0 if lc.to_lane < spec.lane else -1.0
    n = int(round(lc.duration / step))
    t = lc.t_start + np.arange(n + 1) * step
    x, y, h = ref.state(spec, t)
    c = corners(x, y, h, spec.length, spec.width)
    over = sign * ref.lateral(spec.lane, c[..., 0], c[..., 1]) - W / 2      # [n, 4], > 0 beyond the lane line
    centre = sign * ref.lateral(spec.lane, x, y) - W / 2
    return {"t_touch": t[np.argmax(over.max(axis=1) >= 0.0)],
            "t_cross": t[np.argmax(centre >= -1e-12)],
            "t_full": t[len(t) - np.argmax((over.min(axis=1) < 0.0)[::-1])]}


TIMING_CASES = [
    (Ref("straight"), VehicleSpec(4.6, 1.9, 1.5, 0, 38.0, 14.0, 0.0, LaneChange(2.03, 4.3, 1))),
    (Ref("straight"), VehicleSpec(8.5, 2.6, 3.4, 2, 20.0, 9.0, 0.6, LaneChange(0.71, 6.2, 1))),
    (Ref("straight"), VehicleSpec(4.2, 1.8, 1.5, 1, 20.0, 18.0, -0.8, LaneChange(1.18, 2.9, 2))),
    (Ref("curve", 150.0, "left"), VehicleSpec(4.6, 1.9, 1.5, 2, 42.0, 12.6, 0.0, LaneChange(1.83, 4.4, 1))),
    (Ref("curve", 150.0, "left"), VehicleSpec(5.4, 2.1, 1.9, 0, 30.0, 11.0, 0.5, LaneChange(0.52, 5.1, 1))),
    (Ref("curve", 60.0, "right"), VehicleSpec(4.6, 1.9, 1.5, 0, 10.0, 8.0, 0.0, LaneChange(1.37, 3.8, 1))),
    (Ref("curve", 60.0, "right"), VehicleSpec(7.0, 2.5, 3.0, 2, 10.0, 7.0, 0.3, LaneChange(2.2, 4.9, 1))),
]


@pytest.mark.parametrize("case", range(len(TIMING_CASES)))
def test_crossing_times_match_brute_force(case):
    ref, spec = TIMING_CASES[case]
    road = ref.road(length=220.0)
    _, truth = synth.build_scenario(road, [spec, VehicleSpec(5.0, 2.0, 1.6, 1, 150.0, 5.0)], T=91, sdc=1)
    (lc,) = truth["lane_changes"]
    bf = brute_force_times(ref, spec)
    assert lc["t_onset"] == spec.lane_change.t_start
    assert lc["t_complete"] == spec.lane_change.t_start + spec.lane_change.duration
    assert lc["t_onset"] < lc["t_touch"] < lc["t_cross"] < lc["t_full"] < lc["t_complete"]
    for k in ("t_touch", "t_cross", "t_full"):
        assert bf[k] - 1e-3 - 1e-9 <= lc[k] <= bf[k] + 1e-9, (k, lc[k], bf[k])
    # the roots satisfy the independent corner equations far below the grid resolution
    sign = 1.0 if spec.lane_change.to_lane < spec.lane else -1.0
    for k, pick in (("t_touch", np.max), ("t_full", np.min)):
        x, y, h = ref.state(spec, lc[k])
        c = corners(x, y, h, spec.length, spec.width)
        assert abs(pick(sign * ref.lateral(spec.lane, c[:, 0], c[:, 1])) - W / 2) < 1e-9
    x, y, _ = ref.state(spec, lc["t_cross"])
    assert abs(sign * ref.lateral(spec.lane, x, y) - W / 2) < 1e-12
    assert lc["direction"] == ("left" if sign > 0 else "right")
    assert (lc["from_lane"], lc["to_lane"]) == (spec.lane, spec.lane_change.to_lane)


@settings(max_examples=30, **HYP)
@given(st.floats(3.5, 9.0), st.floats(1.6, 2.6), st.floats(5.0, 25.0), st.floats(2.5, 8.0), st.floats(0.0, 3.0),
       st.sampled_from([(0, 1), (1, 0), (1, 2), (2, 1)]))
def test_crossing_times_on_straight_road_properties(length, width, speed, duration, t_start, lanes):
    """Constant speed on a straight road: the manoeuvre is point-symmetric about t_cross, and the touch
    instant solves the closed-form corner equation d + L/2 sin(psi) + W/2 cos(psi) = lane_width / 2."""
    road = synth.straight_road(length=40.0 + 25.0 * 11.5)
    spec = VehicleSpec(length, width, 1.6, lanes[0], 10.0, speed, 0.0, LaneChange(t_start, duration, lanes[1]))
    _, truth = synth.build_scenario(road, [spec], T=91)
    (lc,) = truth["lane_changes"]
    assert lc["t_onset"] < lc["t_touch"] < lc["t_cross"] < lc["t_full"] < lc["t_complete"]
    assert abs((lc["t_touch"] - lc["t_onset"]) - (lc["t_complete"] - lc["t_full"])) < 1e-9
    assert lc["t_cross"] == t_start + duration / 2
    tau = (lc["t_touch"] - t_start) / duration
    psi = math.atan2(W * dq5(tau) / duration, speed)
    assert abs(W * q5(tau) + length / 2 * math.sin(psi) + width / 2 * math.cos(psi) - W / 2) < 1e-9


# ---------------------------------------------------------------------------------------------------
# ground truth: lag / lead vehicles, gaps, speeds
# ---------------------------------------------------------------------------------------------------
def _gap_scene(ref: Ref, T: int = 91):
    """Cutter (track 1) moves from lane 2 to lane 1 between a lag (track 0) and a lead (track 2), all with
    different accelerations; track 3 is farther behind, track 4 farther ahead, track 5 in lane 0."""
    vehicles = [
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=22.0, speed=11.0, accel=0.3),
        VehicleSpec(4.6, 1.9, 1.5, lane=2, s0=46.0, speed=12.5, accel=-0.2, lane_change=LaneChange(1.42, 4.7, 1)),
        VehicleSpec(8.5, 2.6, 3.4, lane=1, s0=83.0, speed=11.5, accel=0.1),
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=3.0, speed=11.0),
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=120.0, speed=12.0),
        VehicleSpec(4.8, 2.0, 1.6, lane=0, s0=60.0, speed=12.0),
    ]
    scn, truth = synth.build_scenario(ref.road(length=260.0), vehicles, T=T, sdc=0)
    return vehicles, scn, truth


def _half_extent_straight(v: VehicleSpec, t: float) -> float:
    lc = v.lane_change
    if lc is None:
        return v.length / 2
    tau = min(max((t - lc.t_start) / lc.duration, 0.0), 1.0)
    psi = math.atan2(W * dq5(tau) / lc.duration, v.speed + v.accel * t)
    return v.length / 2 * math.cos(psi) + v.width / 2 * math.sin(psi)


def test_gaps_on_straight_road_match_closed_form():
    vehicles, scn, truth = _gap_scene(Ref("straight"))
    (lc,) = truth["lane_changes"]
    ids = truth["object_id"].tolist()
    assert (lc["lag_id"], lc["lead_id"]) == (ids[0], ids[2]) and lc["lag_is_sdc"] and not lc["lead_is_sdc"]
    assert (lc["lag_id_at_onset"], lc["lead_id_at_onset"]) == (ids[0], ids[2])
    assert lc["t_cross"] == 1.42 + 2.35

    def s_of(v, t):
        return v.s0 + v.speed * t + 0.5 * v.accel * t * t

    lag, cut, lead = vehicles[:3]
    for name, t in (("cross", lc["t_cross"]), ("onset", lc["t_onset"])):
        half = _half_extent_straight(cut, t)
        lag_gap = (s_of(cut, t) - half) - (s_of(lag, t) + lag.length / 2)
        lead_gap = (s_of(lead, t) - lead.length / 2) - (s_of(cut, t) + half)
        assert abs(lc[f"lag_gap_{name}"] - lag_gap) < 1e-9 and abs(lc[f"lead_gap_{name}"] - lead_gap) < 1e-9
        assert abs(lc[f"lag_speed_{name}"] - (lag.speed + lag.accel * t)) < 1e-12
        assert abs(lc[f"lead_speed_{name}"] - (lead.speed + lead.accel * t)) < 1e-12
        tau = (t - 1.42) / 4.7
        assert abs(lc[f"cutter_speed_{name}"] - math.hypot(cut.speed + cut.accel * t, W * dq5(tau) / 4.7)) < 1e-12
    # at the crossing the yawed box is longer along the lane than its length
    assert _half_extent_straight(cut, lc["t_cross"]) > cut.length / 2 + 0.05
    assert lc["lag_gap_cross"] > 5.0 and lc["lead_gap_cross"] > 5.0


def test_lane_extent_projection_rule():
    road = synth.straight_road(heading=1.1)
    x, y, _, h = road.to_global(1, 77.0, 0.9)
    for psi in (-0.4, 0.0, 0.07, 0.3, 2.9):
        rear, front = synth.lane_extent(road, 1, x, y, h + psi, 4.6, 1.9)
        half = 2.3 * abs(math.cos(psi)) + 0.95 * abs(math.sin(psi))
        assert abs(float(rear) - (77.0 - half)) < 1e-9 and abs(float(front) - (77.0 + half)) < 1e-9
    # same extent whichever adjacent lane the box is projected on (parallel lanes of a straight road)
    assert np.allclose(synth.lane_extent(road, 0, x, y, h + 0.07, 4.6, 1.9),
                       synth.lane_extent(road, 2, x, y, h + 0.07, 4.6, 1.9))


@pytest.mark.parametrize("turn,radius", [("left", 150.0), ("right", 70.0)])
def test_gaps_on_curve_match_arc_length_integration(turn, radius):
    ref = Ref("curve", radius, turn)
    vehicles, scn, truth = _gap_scene(ref)
    (lc,) = truth["lane_changes"]
    ids = truth["object_id"].tolist()
    assert (lc["lag_id"], lc["lead_id"]) == (ids[0], ids[2])
    lag, cut, lead = vehicles[:3]
    # dense polyline of the target lane centreline (lane 1) from the polar form, 0.25 mm apart
    rb = ref.radius(1)
    ang = np.arange(0.0, 200.0, 2.5e-4) / rb
    phi = -np.pi / 2 + ang if turn == "left" else np.pi / 2 - ang
    line = np.column_stack([ref.cx + rb * np.cos(phi), ref.cy + rb * np.sin(phi)])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])   # integrated length

    def extent(v, t):
        x, y, h = ref.state(v, t)
        c = corners(x, y, h, v.length, v.width)
        # arc length of the closest polyline point; a coarse closed-form guess keeps the search window small
        s = []
        for p in c:
            guess = int(ref.arclength(1, p[0], p[1]) / 2.5e-4)
            win = slice(max(guess - 4000, 0), guess + 4000)
            s.append(arc[win][np.argmin(np.hypot(line[win, 0] - p[0], line[win, 1] - p[1]))])
        closed = ref.arclength(1, c[:, 0], c[:, 1])
        assert np.abs(np.array(s) - closed).max() < 5e-4       # numeric projection agrees with the polar form
        return min(s), max(s)

    for name, t in (("cross", lc["t_cross"]), ("onset", lc["t_onset"])):
        c_rear, c_front = extent(cut, t)
        _, lag_front = extent(lag, t)
        lead_rear, _ = extent(lead, t)
        assert abs(lc[f"lag_gap_{name}"] - (c_rear - lag_front)) < 1e-3
        assert abs(lc[f"lead_gap_{name}"] - (lead_rear - c_front)) < 1e-3
        # closed form in polar coordinates, to rounding error
        cs = ref.arclength(1, *corners(*ref.state(cut, t), cut.length, cut.width).T)
        ls = ref.arclength(1, *corners(*ref.state(lag, t), lag.length, lag.width).T)
        ds = ref.arclength(1, *corners(*ref.state(lead, t), lead.length, lead.width).T)
        assert abs(lc[f"lag_gap_{name}"] - (cs.min() - ls.max())) < 1e-9
        assert abs(lc[f"lead_gap_{name}"] - (ds.min() - cs.max())) < 1e-9
    # on a curve the gap along the lane is not the difference of the vehicles' own arc lengths
    own = (cut.s0 + cut.speed * lc["t_onset"] + 0.5 * cut.accel * lc["t_onset"] ** 2) - cut.length / 2 \
        - (lag.s0 + lag.speed * lc["t_onset"] + 0.5 * lag.accel * lc["t_onset"] ** 2) - lag.length / 2
    assert abs(own - lc["lag_gap_onset"]) > 0.2


def test_partner_missing_or_not_yet_visible():
    road = synth.straight_road(length=260.0)
    vehicles = [
        VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=40.0, speed=12.0, lane_change=LaneChange(2.0, 4.0, 1)),
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=15.0, speed=12.0, valid_from=30),          # lag, appears at 3.0 s
        VehicleSpec(4.8, 2.0, 1.6, lane=2, s0=100.0, speed=12.0),                         # other lane: no lead
        VehicleSpec(1.8, 0.6, 1.7, lane=1, s0=70.0, speed=12.0, object_type=sc.TYPE_CYCLIST),  # not a vehicle
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=80.0, speed=12.0, valid_to=35),             # gone before t_cross
    ]
    scn, truth = synth.build_scenario(road, vehicles, T=91, sdc=0)
    (lc,) = truth["lane_changes"]
    ids = truth["object_id"].tolist()
    assert lc["is_sdc"] and lc["lag_id"] == ids[1] and lc["lead_id"] is None
    assert lc["lead_gap_cross"] is None and lc["lead_gap_onset"] is None and lc["lead_speed_cross"] is None
    assert lc["lag_gap_cross"] == pytest.approx(40.0 - 15.0 - 2.4 - synth_half(vehicles[0], 4.0), abs=1e-9)
    assert lc["lag_gap_onset"] is None and lc["lag_speed_onset"] is None      # lag not valid yet at t_onset
    assert lc["lag_id_at_onset"] is None and lc["lead_id_at_onset"] == ids[4]
    arr, valid = track_arrays(scn)
    assert not valid[1, :30].any() and valid[1, 30:].all() and valid[4, :36].all() and not valid[4, 36:].any()
    assert np.isnan(truth["x"][1, :30]).all() and (truth["lane"][1, :30] == -1).all()
    st0 = scn.tracks[1].states[0]
    assert not st0.valid and not st0.HasField("center_x") and not st0.HasField("heading")


def synth_half(v: VehicleSpec, t: float) -> float:
    return _half_extent_straight(v, t)


def test_scene_ground_truth(scenes91):
    scenes = by_id(scenes91)
    expected = {   # scenario id: (cutter track, lag track, lead track, direction, sdc track)
        "synth_cutin_straight": (1, 0, 2, "right", 0),
        "synth_cutin_hdv_target": (1, 0, 2, "left", 3),
        "synth_cutin_curve_left": (2, 1, 0, "left", 1),
        "synth_target_changes_lane": (2, 1, 0, "right", 2),
        "synth_intervening_vehicle": (0, 1, 2, "left", 3),
        "synth_overpass": (0, 1, 2, "right", 1),
    }
    for sid, (cut, lag, lead, direction, sdc) in expected.items():
        scn, truth = scenes[sid]
        ids = truth["object_id"].tolist()
        (lc,) = truth["lane_changes"]
        assert truth["sdc_track_index"] == sdc == scn.sdc_track_index
        assert (lc["track_index"], lc["object_id"]) == (cut, ids[cut])
        assert (lc["lag_id"], lc["lead_id"], lc["direction"]) == (ids[lag], ids[lead], direction), sid
        assert (lc["is_sdc"], lc["lag_is_sdc"], lc["lead_is_sdc"]) == (cut == sdc, lag == sdc, lead == sdc)
        assert lc["observed"]
        assert 0.0 < lc["t_onset"] < lc["t_touch"] < lc["t_cross"] < lc["t_full"] < lc["t_complete"] < 9.0
        assert 5.0 < lc["lag_gap_cross"] < 40.0 and 5.0 < lc["lead_gap_cross"] < 40.0
        assert not truth["merges"]
        # per-frame lane truth: origin lane before t_cross, target lane from t_cross on
        t = np.arange(91) * 0.1
        assert np.all(truth["lane"][cut][t < lc["t_cross"]] == lc["from_lane"])
        assert np.all(truth["lane"][cut][t >= lc["t_cross"]] == lc["to_lane"])
        k = int(np.searchsorted(t, lc["t_cross"]))
        assert abs(abs(truth["d"][cut, k - 1] - truth["d"][cut, k]) - W) < 0.25
        assert np.abs(truth["d"][cut]).max() <= W / 2
        assert truth["d"][cut, 0] == 0.0 and abs(truth["d"][cut, -1]) < 1e-9
        road = truth["road"]
        assert lc["from_feature_id"] in road.lanes[lc["from_lane"]].feature_ids
        assert lc["to_feature_id"] in road.lanes[lc["to_lane"]].feature_ids
    for sid in ("synth_merge", "synth_junction_turn", "synth_no_lane_change"):
        assert scenes[sid][1]["lane_changes"] == []
    assert not scenes["synth_junction_turn"][1]["merges"] and not scenes["synth_no_lane_change"][1]["merges"]
    # the pattern of interest in each scene
    assert scenes["synth_cutin_straight"][1]["lane_changes"][0]["lag_is_sdc"]
    assert not scenes["synth_cutin_hdv_target"][1]["lane_changes"][0]["lag_is_sdc"]
    assert scenes["synth_target_changes_lane"][1]["lane_changes"][0]["is_sdc"]
    assert np.all(scenes["synth_target_changes_lane"][1]["lane"][0] == 1)        # the vehicle ahead keeps lane 1
    inter = scenes["synth_intervening_vehicle"][1]
    assert not inter["lane_changes"][0]["lag_is_sdc"]
    k = 36   # first frame after t_cross = 3.57 s: cutter > intervening vehicle > SDC along lane 1
    assert np.all(inter["lane"][[0, 1, 3], k] == 1) and inter["s"][0, k] > inter["s"][1, k] > inter["s"][3, k]


def test_per_frame_lane_truth_reproduces_positions(scenes91):
    for _, truth in scenes91:
        road = truth["road"]
        n = truth["lane"].shape[0]
        for i in range(n):
            for lane in np.unique(truth["lane"][i]):
                m = truth["lane"][i] == lane
                x, y, z, _ = road.to_global(int(lane), truth["s"][i, m], truth["d"][i, m])
                assert np.allclose(x, truth["x"][i, m], atol=1e-7) and np.allclose(y, truth["y"][i, m], atol=1e-7)
                assert np.allclose(z + truth["height"][i] / 2, truth["z"][i, m])
                fid = truth["lane_feature_id"][i, m]
                assert np.array_equal(fid, road.lane_feature_at(int(lane), truth["s"][i, m]))
                assert set(fid.tolist()) <= set(road.lanes[int(lane)].feature_ids)
        if not truth["lane_changes"]:
            assert np.all(truth["d"] == 0.0) and np.all(truth["lane"] == truth["lane"][:, :1])


def test_merge_scene_truth(scenes91):
    scn, truth = by_id(scenes91)["synth_merge"]
    road = truth["road"]
    (m,) = truth["merges"]
    ids = truth["object_id"].tolist()
    assert (m["track_index"], m["lag_id"], m["lead_id"]) == (1, ids[0], ids[2]) and m["lag_is_sdc"] and not m["is_sdc"]
    assert (m["from_lane"], m["into_lane"]) == (1, 0)
    assert (m["from_feature_id"], m["into_feature_id"]) == road.lanes[1].feature_ids[1:]
    # closed form: the ramp is 50 m + the S-curve long; the merge point is at s = 110 m of the through lane
    s_merge = road.merge_points[0].s
    arc = synth._s_curve(W, 60.0)[0][0]
    assert s_merge == pytest.approx(50.0 + 2 * arc, abs=1e-9) and s_merge > 110.0
    t_m = (s_merge - 30.0) / 12.6
    assert m["t_merge"] == pytest.approx(t_m, abs=1e-9)
    assert m["lag_gap_merge"] == pytest.approx((110.0 - 2.3) - (12.0 + 12.0 * t_m + 2.6), abs=1e-6)
    assert m["lead_gap_merge"] == pytest.approx((70.0 + 12.5 * t_m - 2.45) - (110.0 + 2.3), abs=1e-6)
    assert (m["cutter_speed_merge"], m["lag_speed_merge"], m["lead_speed_merge"]) == pytest.approx((12.6, 12.0, 12.5))
    # lane features along the ramp vehicle's track: ramp, taper, shared downstream lane
    k = int(math.ceil(m["t_merge"] / 0.1))
    fids = truth["lane_feature_id"][1]
    assert fids[k - 1] == m["from_feature_id"] and fids[k] == m["into_feature_id"]
    assert truth["lane_feature_id"][0, -1] == m["into_feature_id"]            # the SDC ends in the same feature
    # no lane line is crossed: the ramp vehicle is always on its own centreline
    assert np.all(truth["d"][1] == 0.0) and np.all(truth["lane"][1] == 1)


def test_junction_scene_truth(scenes91):
    scn, truth = by_id(scenes91)["synth_junction_turn"]
    road = truth["road"]
    arr, _ = track_arrays(scn)
    assert abs(wrap(arr["heading"][0, -1] - arr["heading"][0, 0]) - np.pi / 2) < 1e-6      # track 0 turned left
    assert np.allclose(arr["heading"][1:], 1.75, atol=1e-6)                                # the others did not
    approach, conn_turn, exit_turn = road.lanes[0].feature_ids
    _, conn_through, exit_through = road.lanes[1].feature_ids
    s = 61.0 + 7.0 * np.arange(91) * 0.1                      # arc length of the turning vehicle
    n_app, n_conn = int((s < 90.0).sum()), int(((s >= 90.0) & (s < 90.0 + 7.5 * np.pi)).sum())
    assert (n_app, n_conn) == (42, 34)
    assert truth["lane_feature_id"][0].tolist() == [approach] * 42 + [conn_turn] * 34 + [exit_turn] * 15
    assert set(truth["lane_feature_id"][2].tolist()) == {conn_through, exit_through}
    assert truth["lane_feature_id"][1, 0] == approach == truth["lane_feature_id"][3, 0]


def test_overpass_scene_decoy_is_above_the_target_lane(scenes91):
    scn, truth = by_id(scenes91)["synth_overpass"]
    road = truth["road"]
    (lc,) = truth["lane_changes"]
    assert lc["t_cross"] == pytest.approx(4.45)
    # all tracks move at constant velocity around t_cross, so the midpoint of frames 44 and 45 is exact
    xy = np.stack([(truth[k][:, 44] + truth[k][:, 45]) / 2 for k in ("x", "y")], axis=1)
    s, d = road.project(1, xy[:, 0], xy[:, 1])
    cutter, sdc, decoy = 0, 1, 3
    assert abs(d[decoy]) < 1e-6 and abs(d[sdc]) < 1e-9 and abs(abs(d[cutter]) - W / 2) < 1e-6
    assert s[sdc] < s[decoy] < s[cutter]                 # in plan view the decoy is the nearest "follower"
    assert s[cutter] - s[decoy] == pytest.approx(9.0, abs=1e-6) and s[decoy] - s[sdc] == pytest.approx(14.0, abs=1e-6)
    assert truth["z"][decoy, 44] - truth["height"][decoy] / 2 == pytest.approx(OZ + 6.0)
    assert truth["z"][sdc, 44] - truth["height"][sdc] / 2 == pytest.approx(OZ)
    assert lc["lag_id"] == truth["object_id"][sdc] and lc["lag_is_sdc"]
    assert set(truth["lane"][decoy].tolist()) == {2}


# ---------------------------------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------------------------------
def test_options_are_off_by_default_and_seeded():
    base = synth.scene_cutin_straight()[0].SerializeToString()
    assert synth.scene_cutin_straight(seed=5)[0].SerializeToString() == base     # no option on: seed irrelevant
    opts = dict(pos_noise=0.05, heading_noise=0.01, size_noise=0.02, n_validity_gaps=4, unwrapped_headings=True,
                add_pedestrian=True, add_cyclist=True, traffic_signals=True)
    a = synth.scene_cutin_straight(seed=3, **opts)[0].SerializeToString()
    assert a == synth.scene_cutin_straight(seed=3, **opts)[0].SerializeToString()
    assert a != synth.scene_cutin_straight(seed=4, **opts)[0].SerializeToString() and a != base


def test_noise_options():
    scn, truth = synth.scene_cutin_straight(T=199, pos_noise=0.05, heading_noise=0.01, size_noise=0.02, seed=11)
    arr, valid = track_arrays(scn)
    assert valid.all()
    for k in ("x", "y"):
        err = arr[k] - truth[k]
        assert abs(err.std() - 0.05) < 0.006 and abs(err.mean()) < 0.006
    assert np.array_equal(arr["z"], truth["z"])
    assert np.allclose(arr["vx"], truth["vx"], atol=1e-5) and np.allclose(arr["vy"], truth["vy"], atol=1e-5)
    err = wrap(arr["heading"] - truth["heading"])
    assert abs(err.std() - 0.01) < 0.0015
    for k in ("length", "width", "height"):
        err = arr[k] - truth[k][:, None]
        assert abs(err.std() - 0.02) < 0.003 and np.ptp(arr[k], axis=1).min() > 0.0
    # the ground truth does not depend on the noise
    clean = synth.scene_cutin_straight(T=199)[1]
    assert clean["lane_changes"] == truth["lane_changes"] and np.array_equal(clean["x"], truth["x"])


def test_validity_gaps_and_unwrapped_headings():
    scn, truth = synth.scene_cutin_curve(n_validity_gaps=6, unwrapped_headings=True, seed=2)
    arr, valid = track_arrays(scn)
    sdc = scn.sdc_track_index
    assert valid[sdc].all() and np.array_equal(valid, truth["valid"])
    n_invalid = int((~valid).sum())
    assert 6 <= n_invalid <= 48 and valid[:, 0].all()
    for tr in scn.tracks:
        for s in tr.states:
            if not s.valid:
                assert not s.HasField("center_x") and not s.HasField("length") and not s.HasField("velocity_x")
    assert not np.isnan(truth["x"]).any()                      # truth keeps the states hidden by the gaps
    h = arr["heading"][valid]
    assert (np.abs(h) > np.pi + 0.1).mean() > 0.1               # raw headings outside [-pi, pi)
    assert np.abs(wrap(h - truth["heading"][valid])).max() < 2e-6
    k = np.round((h - truth["heading"][valid]) / (2 * np.pi))
    assert set(k.tolist()) == {-1.0, 0.0, 1.0}
    # the contract's wrap brings them back
    assert np.all((sc.wrap_angle(h) >= -np.pi) & (sc.wrap_angle(h) < np.pi))


def test_pedestrian_cyclist_interest_and_predict_options():
    scn, truth = synth.scene_cutin_straight(add_pedestrian=True, add_cyclist=True, objects_of_interest=(1, 0),
                                            tracks_to_predict=(0, 1, 2))
    assert [tr.object_type for tr in scn.tracks] == [1, 1, 1, 1, 1, sc.TYPE_PEDESTRIAN, sc.TYPE_CYCLIST]
    assert truth["object_type"].tolist() == [1, 1, 1, 1, 1, 2, 3] and len(set(truth["object_id"].tolist())) == 7
    ids = truth["object_id"].tolist()
    assert list(scn.objects_of_interest) == [ids[1], ids[0]]
    assert [(p.track_index, p.difficulty) for p in scn.tracks_to_predict] == [(0, 1), (1, 2), (2, 1)]
    arr, valid = track_arrays(scn)
    assert valid.all()
    road = truth["road"]
    for i, speed, off in ((5, 1.4, 2.0), (6, 5.0, 0.8)):
        assert np.all(truth["lane"][i] == -1) and np.all(truth["lane_feature_id"][i] == -1)
        assert np.isnan(truth["s"][i]).all()
        s, d = road.project(2, arr["x"][i], arr["y"][i])
        assert np.allclose(d, -(W / 2 + off)) and np.allclose(np.diff(s), speed * 0.1)   # beyond the right edge
        assert np.allclose(np.hypot(arr["vx"][i], arr["vy"][i]), speed, atol=1e-5)
    # the extra tracks never become lag or lead vehicles and do not change the lane-change truth
    plain = synth.scene_cutin_straight()[1]
    assert plain["lane_changes"] == truth["lane_changes"]


def test_traffic_signal_option():
    scn, truth = synth.scene_junction_turn(traffic_signals=True, seed=7)
    road = truth["road"]
    assert len(scn.dynamic_map_states) == 91
    lanes = {mf.id: mf for mf in scn.map_features if mf.HasField("lane")}
    states = {fid: [] for fid in road.signal_lanes}
    for dyn in scn.dynamic_map_states:
        assert sorted(ls.lane for ls in dyn.lane_states) == sorted(road.signal_lanes)
        for ls in dyn.lane_states:
            first = lanes[ls.lane].lane.polyline[0]
            assert (ls.stop_point.x, ls.stop_point.y, ls.stop_point.z) == (first.x, first.y, first.z)
            states[ls.lane].append(ls.state)
    go, caution, stop = 6, 5, 4
    for seq in states.values():
        assert set(seq) <= {go, caution, stop} and len(set(seq)) >= 2
        change = [(a, b) for a, b in zip(seq[:-1], seq[1:], strict=True) if a != b]
        assert set(change) <= {(go, caution), (caution, stop), (stop, go)}
    assert states[road.signal_lanes[0]] != states[road.signal_lanes[1]]          # independent random phases
    # roads without an intersection use the last feature of every lane
    scn, truth = synth.scene_cutin_straight(traffic_signals=True)
    last = {lane.feature_ids[-1] for lane in truth["road"].lanes}
    assert {ls.lane for ls in scn.dynamic_map_states[0].lane_states} == last


def test_custom_ids_and_validation_errors():
    road = synth.straight_road(length=200.0)
    car = dict(length=4.8, width=2.0, height=1.6)
    scn, truth = synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=10.0, object_id=7),
                                             VehicleSpec(**car, lane=1, s0=5.0, speed=10.0)], T=91, sdc=1,
                                      scenario_id="abc", current_time_index=3)
    assert [tr.id for tr in scn.tracks] == [7, synth.FIRST_OBJECT_ID + synth.OBJECT_ID_STEP]
    assert scn.scenario_id == "abc" and scn.current_time_index == 3 and scn.sdc_track_index == 1
    with pytest.raises(ValueError, match="leaves lane"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=150.0, speed=10.0)], T=91)
    with pytest.raises(ValueError, match="not adjacent"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=10.0,
                                                lane_change=LaneChange(1.0, 4.0, 2))], T=91)
    with pytest.raises(ValueError, match="invalid target lane"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=10.0,
                                                lane_change=LaneChange(1.0, 4.0, 0))], T=91)
    with pytest.raises(ValueError, match="stands still"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=4.0, accel=-2.0,
                                                lane_change=LaneChange(1.0, 4.0, 1))], T=91)
    with pytest.raises(ValueError, match="sdc"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=10.0, object_type=sc.TYPE_CYCLIST)], T=91)
    with pytest.raises(ValueError, match="unique"):
        synth.build_scenario(road, [VehicleSpec(**car, lane=0, s0=5.0, speed=10.0, object_id=3),
                                    VehicleSpec(**car, lane=1, s0=5.0, speed=10.0, object_id=3)], T=91)
    # lanes of the two overpass roads are never adjacent, and the two branches of a junction are not either
    with pytest.raises(ValueError, match="not adjacent"):
        synth.build_scenario(synth.overpass(), [VehicleSpec(**car, lane=1, s0=100.0, speed=10.0,
                                                            lane_change=LaneChange(1.0, 4.0, 2))], T=91)
    with pytest.raises(ValueError, match="not adjacent"):
        synth.build_scenario(synth.junction(), [VehicleSpec(**car, lane=0, s0=10.0, speed=5.0,
                                                            lane_change=LaneChange(1.0, 4.0, 1))], T=91)
    # a lane change needs the target lane to stay parallel until the end of the track
    with pytest.raises(ValueError, match="parallel|leaves lane"):
        synth.build_scenario(synth.merge_road(), [VehicleSpec(**car, lane=1, s0=10.0, speed=14.0,
                                                              lane_change=LaneChange(1.0, 4.0, 0))], T=91)
    # ... which holds in the parallel zone of a split
    scn, truth = synth.build_scenario(synth.split_road(), [VehicleSpec(**car, lane=1, s0=185.0, speed=12.0,
                                                                       lane_change=LaneChange(1.0, 4.0, 0))], T=91)
    assert truth["lane_changes"][0]["direction"] == "left" and truth["lane"][0, -1] == 0


def test_lane_change_partly_outside_the_window():
    road = synth.straight_road(length=200.0)
    spec = VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=30.0, speed=10.0, lane_change=LaneChange(-1.5, 4.0, 0))
    scn, truth = synth.build_scenario(road, [spec], T=91)
    (lc,) = truth["lane_changes"]
    assert lc["t_onset"] == -1.5 and not lc["observed"] and lc["t_cross"] == 0.5
    arr, _ = track_arrays(scn)
    assert 0.0 < arr["y"][0, 0] - (OY - W) < W / 2 and arr["y"][0, -1] == pytest.approx(OY)


# ---------------------------------------------------------------------------------------------------
# TFRecord shard
# ---------------------------------------------------------------------------------------------------
def test_write_synthetic_shard(tmp_path, scenes91):
    pytest.importorskip("womdcut.tfrecord")
    path = tmp_path / "synthetic.tfrecord-00000-of-00001"
    assert synth.write_synthetic_shard(path, scenes91) == 9
    data = path.read_bytes()
    records, pos = [], 0
    while pos < len(data):   # TFRecord framing: u64 length, u32 crc, payload, u32 crc
        (n,) = struct.unpack_from("<Q", data, pos)
        records.append(data[pos + 12:pos + 12 + n])
        pos += 12 + n + 4
    assert pos == len(data) and len(records) == 9
    for rec, (scn, _) in zip(records, scenes91, strict=True):
        assert scenario_pb2.Scenario.FromString(rec) == scn
    # bare protos are accepted as well
    path2 = tmp_path / "two.tfrecord"
    assert synth.write_synthetic_shard(path2, [scenes91[0][0], scenes91[1][0]]) == 2
    assert path2.stat().st_size == sum(len(r) + 16 for r in records[:2])


def test_write_synthetic_shard_refuses_repository_paths():
    pytest.importorskip("womdcut.tfrecord")
    from womdcut import paths

    target = paths.CODE / "womdcut" / "must_not_exist.tfrecord"
    with pytest.raises(RuntimeError):
        synth.write_synthetic_shard(target, [])
    assert not target.exists()
