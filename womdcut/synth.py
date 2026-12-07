"""Synthetic WOMD scenarios (scenario_pb2.Scenario) with exactly known ground truth.

The generator is the test bed for the parser and, later, for lane association, lane-change detection,
lead/lag search and gap computation. Everything is exact closed-form geometry: roads are made of straight
and circular-arc pieces, motion is generated in road coordinates and mapped to global coordinates.

Conventions (all lengths in metres, times in seconds, angles in radians)
- Global frame: x east, y north, z up, as in WOMD. Headings are measured from +x, counter-clockwise positive.
- Time t is measured from the first time step; frame i is at t = i * DT with DT = 0.1 s (10 Hz).
- Road coordinates (lane, s, d): `lane` is a LOGICAL LANE INDEX into `Road.lanes` (0 = leftmost lane, lanes
  are ordered left to right as seen in the direction of travel); s is the arc length along that lane's
  centreline from its start; d is the lateral offset from that centreline, POSITIVE TO THE LEFT of the
  direction of travel.
- A logical lane is a chain of consecutive lane FEATURES (map_pb2.LaneCenter) linked through exit_lanes and
  entry_lanes. Features are identified by FEATURE ID (MapFeature.id, unique integers that are NOT list
  positions). Indices stored in neighbours and boundary segments are POLYLINE POINT INDICES of a lane feature.
- Tracks are identified by OBJECT ID (Track.id, deliberately different from the track index).
  `sdc_track_index` and `tracks_to_predict.track_index` are TRACK INDICES; `objects_of_interest` holds ids.
  Track index i is `vehicles[i]`; an optional pedestrian and cyclist are appended after the vehicles.
- Box: `center_x/y/z` is the box centre (z = road height + height / 2), `length` is along the heading,
  `width` across. Corners are centre +- length/2 along the heading and +- width/2 across it.

Motion model (see `vehicle_state`)
- Longitudinal: s(t) = s0 + speed * t + accel * t^2 / 2 along the centreline of the lane named in the spec
  (the ORIGIN lane); the vehicle stands still once its speed reaches zero. The origin lane's arc length keeps
  parameterising the vehicle during and after a lane change, so on a curved road the ground speed differs
  from ds/dt by the factor (1 - curvature * d) once d != 0.
- Lateral: d(t) = delta * q(tau), tau = clip((t - t_start) / duration, 0, 1), q(tau) = 10 tau^3 - 15 tau^4
  + 6 tau^5 (quintic minimum-jerk profile), delta = +lane_width for a change to the left lane and
  -lane_width for a change to the right lane.
- velocity_x, velocity_y are the exact time derivative of the centre position; the box heading is the
  direction of that velocity vector (the lane tangent when the vehicle stands still).
"""
from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from waymo_open_dataset.protos import map_pb2, scenario_pb2

from womdcut import scenario as sc

DT = 0.1                 # s, sampling period
POLYLINE_STEP = 0.5      # m, spacing of map polyline points
FIRST_FEATURE_ID = 100   # map feature ids are FIRST_FEATURE_ID, FIRST_FEATURE_ID + 1, ... in creation order
FIRST_OBJECT_ID = 201    # default object ids are FIRST_OBJECT_ID + OBJECT_ID_STEP * track index
OBJECT_ID_STEP = 11

LINE_TYPE = int(map_pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE)
EDGE_TYPE = int(map_pb2.RoadEdge.TYPE_ROAD_EDGE_BOUNDARY)
BOUNDARY_TYPE_EDGE = int(map_pb2.RoadLine.TYPE_UNKNOWN)  # WOMD: boundary_type is TYPE_UNKNOWN for road edges


# ==================================================================================================
# Geometry
# ==================================================================================================
class Curve:
    """Planar curve made of straight and circular-arc pieces with a continuous tangent, at constant height z.

    Arc length s runs from 0 to `length` (m). The heading is the tangent direction (rad, 0 = +x,
    counter-clockwise positive, NOT wrapped: it is continuous along the curve). Curvature is signed (1/m,
    positive = turning left). A lateral offset d (m) is measured along the left normal (-sin h, cos h), so
    d > 0 lies to the left of the direction of travel.
    """

    def __init__(self, x0, y0, h0, kappa, plen, z: float):
        self.x0 = np.atleast_1d(np.asarray(x0, dtype=np.float64))    # piece start points
        self.y0 = np.atleast_1d(np.asarray(y0, dtype=np.float64))
        self.h0 = np.atleast_1d(np.asarray(h0, dtype=np.float64))    # piece start headings
        self.kappa = np.atleast_1d(np.array(kappa, dtype=np.float64))
        # below 1e-100 1/m an arc deviates from a straight line by less than float64 can resolve at any
        # distance; storing 0 keeps subnormal numbers out of the arc formulas
        self.kappa[np.abs(self.kappa) < 1e-100] = 0.0
        self.plen = np.atleast_1d(np.asarray(plen, dtype=np.float64))  # piece lengths, all > 0
        if self.plen.size == 0 or np.any(self.plen <= 0.0):
            raise ValueError("a curve needs at least one piece and all piece lengths must be positive")
        self.start = np.concatenate([[0.0], np.cumsum(self.plen)[:-1]])  # arc length at each piece start
        self.length = float(self.plen.sum())
        self.z = float(z)
        self.n = int(self.plen.size)

    @classmethod
    def build(cls, x: float, y: float, heading: float, z: float, pieces: Sequence[tuple[float, float]]) -> Curve:
        """Chain `pieces` = [(length, curvature), ...] starting at (x, y) with the given heading."""
        xs, ys, hs, ks, ls = [], [], [], [], []
        for length, kappa in pieces:
            xs.append(x), ys.append(y), hs.append(heading), ks.append(kappa), ls.append(length)
            half = 0.5 * kappa * length
            chord = length * np.sinc(half / np.pi)
            x, y = x + chord * math.cos(heading + half), y + chord * math.sin(heading + half)
            heading = heading + kappa * length
        return cls(xs, ys, hs, ks, ls, z)

    @classmethod
    def concat(cls, curves: Sequence[Curve]) -> Curve:
        """Join curves end to start; they must be continuous in position, tangent and height."""
        for a, b in zip(curves[:-1], curves[1:], strict=True):
            xa, ya, ha, _ = a.eval(a.length)
            xb, yb, hb, _ = b.eval(0.0)
            if math.hypot(xa - xb, ya - yb) > 1e-6 or abs(sc.wrap_angle(ha - hb)) > 1e-9 or abs(a.z - b.z) > 1e-9:
                raise ValueError("curves are not continuous at the joint")
        cat = np.concatenate
        return cls(cat([c.x0 for c in curves]), cat([c.y0 for c in curves]), cat([c.h0 for c in curves]),
                   cat([c.kappa for c in curves]), cat([c.plen for c in curves]), curves[0].z)

    def _piece_xyh(self, i, ds):
        """Point and heading at distance ds along piece(s) i (exact for ds outside the piece too)."""
        half = 0.5 * self.kappa[i] * ds
        chord = ds * np.sinc(half / np.pi)  # chord length of the arc, = ds for a straight piece
        a = self.h0[i] + half
        return self.x0[i] + chord * np.cos(a), self.y0[i] + chord * np.sin(a), self.h0[i] + self.kappa[i] * ds

    def _locate(self, s):
        s = np.asarray(s, dtype=np.float64)
        i = np.clip(np.searchsorted(self.start, s, side="right") - 1, 0, self.n - 1)
        return i, s - self.start[i]

    def eval(self, s, d=0.0):
        """Point at arc length s and lateral offset d. Returns (x, y, heading, curvature) arrays.

        `heading` and `curvature` are those of the centreline at s (a parallel curve has the same tangent).
        At a joint between pieces the downstream piece is used. s outside [0, length] extrapolates the end
        pieces analytically.
        """
        i, ds = self._locate(s)
        x, y, h = self._piece_xyh(i, ds)
        return x - d * np.sin(h), y + d * np.cos(h), h, self.kappa[i] + 0.0 * h

    def project(self, x, y):
        """Orthogonal projection (closest point) of points onto the curve. Returns (s, d) arrays.

        s is the arc length of the foot point and d the signed distance from it (positive to the left).
        Closed form per piece: on a straight piece s is the coordinate along the piece; on an arc s is the
        polar angle about the arc centre times the radius, and d is radius minus distance from the centre
        (with the sign that makes left positive). The end pieces are extrapolated, so s may fall outside
        [0, length]. `eval(s, d)` returns the input point.
        """
        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        best = np.full(x.shape, np.inf)
        out_s = np.zeros(x.shape)
        out_d = np.zeros(x.shape)
        for i in range(self.n):
            c, sn, k = math.cos(self.h0[i]), math.sin(self.h0[i]), float(self.kappa[i])
            dx, dy = x - self.x0[i], y - self.y0[i]
            u = dx * c + dy * sn       # coordinates in the frame of the piece start: along the tangent
            d = -dx * sn + dy * c      # ... and along the left normal
            if k != 0.0:
                # The arc centre is at (0, 1/k) in that frame. Written in terms of k (not of the radius) the
                # formulas stay accurate for nearly straight arcs and tend to the straight-piece result.
                rho_k = np.hypot(k * u, 1.0 - k * d)             # |k| * distance from the centre
                turn = np.arctan2(k * u, 1.0 - k * d)            # heading change from the piece start, mod 2 pi
                turn = turn + 2.0 * np.pi * np.round((0.5 * k * self.plen[i] - turn) / (2.0 * np.pi))
                u, d = turn / k, (2.0 * d - k * (u * u + d * d)) / (1.0 + rho_k)
            lo = -np.inf if i == 0 else 0.0
            hi = np.inf if i == self.n - 1 else float(self.plen[i])
            uc = np.clip(u, lo, hi)
            px, py, _ = self._piece_xyh(i, uc)
            cost = np.hypot(x - px, y - py)  # equals |d| when the foot point lies on this piece
            better = cost < best
            best = np.where(better, cost, best)
            out_s = np.where(better, self.start[i] + uc, out_s)
            out_d = np.where(better, d, out_d)
        return out_s, out_d

    def offset(self, d: float) -> Curve:
        """Parallel curve at lateral offset d (again straight and arc pieces, with its own arc length)."""
        scale = 1.0 - self.kappa * d
        if np.any(scale <= 0.0):
            raise ValueError(f"offset {d} m reaches the centre of curvature")
        x, y, _, _ = self.eval(self.start, d)
        return Curve(x, y, self.h0, self.kappa / scale, self.plen * scale, self.z)

    def station_on_offset(self, s, d: float):
        """Arc length along `offset(d)` of the point that corresponds to arc length s on this curve."""
        scale = 1.0 - self.kappa * d
        cum = np.concatenate([[0.0], np.cumsum(self.plen * scale)[:-1]])
        i, ds = self._locate(s)
        return cum[i] + ds * scale[i]

    def sub(self, s0: float, s1: float) -> Curve:
        """The part of the curve between arc lengths s0 and s1 (clipped to the curve)."""
        xs, ys, hs, ks, ls = [], [], [], [], []
        for i in range(self.n):
            a = float(self.start[i])
            lo, hi = max(a, s0), min(a + float(self.plen[i]), s1)
            if hi - lo <= 1e-9:
                continue
            x, y, h = self._piece_xyh(i, lo - a)
            xs.append(x), ys.append(y), hs.append(h), ks.append(self.kappa[i]), ls.append(hi - lo)
        return Curve(xs, ys, hs, ks, ls, self.z)


def _s_curve(shift: float, run: float) -> list[tuple[float, float]]:
    """Two equal arcs of opposite curvature that move a path sideways by `shift` (m, positive = left) over a
    longitudinal distance `run` (m) and end parallel to the start direction. Returns (length, curvature) pieces.
    """
    alpha = 2.0 * math.atan(abs(shift) / run)   # turning angle of each arc
    radius = run / (2.0 * math.sin(alpha))
    kappa = math.copysign(1.0 / radius, shift)
    return [(radius * alpha, kappa), (radius * alpha, -kappa)]


def box_corners(x, y, heading, length, width) -> np.ndarray:
    """Corners [..., 4, 2] of a box: front-left, front-right, rear-right, rear-left (global x, y)."""
    x, y, heading = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(heading, float))
    c, s = np.cos(heading)[..., None], np.sin(heading)[..., None]
    lx = 0.5 * np.asarray(length, float)[..., None] * np.array([1.0, 1.0, -1.0, -1.0])
    ly = 0.5 * np.asarray(width, float)[..., None] * np.array([1.0, -1.0, -1.0, 1.0])
    return np.stack([x[..., None] + c * lx - s * ly, y[..., None] + s * lx + c * ly], axis=-1)


# ==================================================================================================
# Road model and map emission
# ==================================================================================================
@dataclass(frozen=True)
class Neighbor:
    """One LaneNeighbor entry. Index ranges are inclusive polyline point indices."""

    feature_id: int
    self_start: int
    self_end: int
    nbr_start: int
    nbr_end: int
    boundaries: tuple[tuple[int, int, int, int], ...]  # (lane_start_index, lane_end_index, feature id, type)


@dataclass
class Feature:
    """One map feature with exact geometry; its polyline samples `curve` every POLYLINE_STEP metres."""

    fid: int
    kind: int                  # sc.KIND_LANE, sc.KIND_ROAD_LINE or sc.KIND_ROAD_EDGE
    curve: Curve
    subtype: int               # lane type / road-line type / road-edge type
    speed_limit_mph: float = math.nan
    interpolating: bool = False
    entry: list[int] = field(default_factory=list)   # feature ids of lanes leading into this lane
    exit: list[int] = field(default_factory=list)    # feature ids of lanes this lane leads into
    left_boundaries: list[tuple[int, int, int, int]] = field(default_factory=list)   # BoundarySegment tuples:
    right_boundaries: list[tuple[int, int, int, int]] = field(default_factory=list)  # (start, end, id, type)
    left_neighbors: list[Neighbor] = field(default_factory=list)
    right_neighbors: list[Neighbor] = field(default_factory=list)

    def stations(self) -> np.ndarray:
        """Arc length (m, along this feature) of each polyline point: 0, 0.5, 1.0, ..., and the end point.

        The last interval is shorter than 0.5 m unless the feature length is a multiple of 0.5 m.
        """
        length = self.curve.length
        n = int(math.floor(length / POLYLINE_STEP + 1e-9))
        u = np.arange(n + 1, dtype=np.float64) * POLYLINE_STEP
        if length - u[-1] > 1e-6:
            return np.append(u, length)
        u[-1] = length
        return u

    def polyline(self) -> np.ndarray:
        """Polyline points float64 [n, 3] (global x, y, z)."""
        u = self.stations()
        x, y, _, _ = self.curve.eval(u)
        return np.column_stack([x, y, np.full(u.shape, self.curve.z)])


@dataclass(frozen=True)
class Lane:
    """A logical lane: a chain of lane features with one continuous centreline."""

    index: int                    # position in Road.lanes
    label: str
    curve: Curve                  # centreline; its arc length is the lane coordinate s
    feature_ids: tuple[int, ...]  # lane features in driving order
    breaks: np.ndarray            # float64 [len(feature_ids) + 1]: s where each feature starts, then the lane length


@dataclass(frozen=True)
class MergePoint:
    """Lane `lane` (logical index) joins lane `into_lane` at arc length `s` of `lane`: from there on both
    lanes share the same lane feature."""

    lane: int
    s: float
    into_lane: int


class Road:
    """A set of logical lanes with exact geometry plus the WOMD map features that describe them.

    `lanes[0]` is the leftmost lane; see each builder's docstring for the meaning of the lane indices.
    """

    def __init__(self, name: str, lane_width: float, features: dict[int, Feature], lanes: Sequence[Lane],
                 merge_points: Sequence[MergePoint] = (), signal_lanes: Sequence[int] | None = None):
        self.name = name
        self.lane_width = float(lane_width)
        self.features = features             # feature id -> Feature, in creation (= emission) order
        self.lanes = list(lanes)
        self.merge_points = tuple(merge_points)
        if signal_lanes is None:             # default: the last feature of every lane
            signal_lanes = list(dict.fromkeys(lane.feature_ids[-1] for lane in self.lanes))
        self.signal_lanes = tuple(signal_lanes)  # lane feature ids that get traffic-signal states

    @property
    def n_lanes(self) -> int:
        return len(self.lanes)

    def lane_length(self, lane: int) -> float:
        return self.lanes[lane].curve.length

    def to_global(self, lane: int, s, d=0.0):
        """Road coordinates -> global. Returns (x, y, z, heading) arrays.

        lane: logical lane index; s: arc length along that lane's centreline (m); d: lateral offset (m,
        positive to the left). heading is the lane tangent at s, wrapped to [-pi, pi). z is the road height.
        """
        curve = self.lanes[lane].curve
        x, y, h, _ = curve.eval(s, d)
        return x, y, np.full(np.shape(x), curve.z), sc.wrap_angle(h)

    def project(self, lane: int, x, y):
        """Global (x, y) -> (s, d) relative to the centreline of logical lane `lane` (see Curve.project)."""
        return self.lanes[lane].curve.project(x, y)

    def lane_feature_at(self, lane: int, s) -> np.ndarray:
        """Feature id (int64 array) of the lane feature of logical lane `lane` that contains arc length s.

        A point exactly on a break belongs to the downstream feature; s outside the lane is clamped.
        """
        ln = self.lanes[lane]
        i = np.clip(np.searchsorted(ln.breaks, np.asarray(s, float), side="right") - 1, 0, len(ln.feature_ids) - 1)
        return np.asarray(ln.feature_ids, dtype=np.int64)[i]

    def map_features(self) -> list[map_pb2.MapFeature]:
        """The road as WOMD map features (lanes, road lines, road edges)."""
        out = []
        for f in self.features.values():
            mf = map_pb2.MapFeature(id=f.fid)
            if f.kind == sc.KIND_LANE:
                m = mf.lane
                m.type = f.subtype
                m.speed_limit_mph = f.speed_limit_mph
                m.interpolating = f.interpolating
                m.entry_lanes.extend(f.entry)
                m.exit_lanes.extend(f.exit)
                for dst, segs in ((m.left_boundaries, f.left_boundaries), (m.right_boundaries, f.right_boundaries)):
                    for a, b, bid, btype in segs:
                        dst.add(lane_start_index=a, lane_end_index=b, boundary_feature_id=bid, boundary_type=btype)
                for dst, nbs in ((m.left_neighbors, f.left_neighbors), (m.right_neighbors, f.right_neighbors)):
                    for nb in nbs:
                        e = dst.add(feature_id=nb.feature_id, self_start_index=nb.self_start,
                                    self_end_index=nb.self_end, neighbor_start_index=nb.nbr_start,
                                    neighbor_end_index=nb.nbr_end)
                        for a, b, bid, btype in nb.boundaries:
                            e.boundaries.add(lane_start_index=a, lane_end_index=b, boundary_feature_id=bid,
                                             boundary_type=btype)
            elif f.kind == sc.KIND_ROAD_LINE:
                m = mf.road_line
                m.type = f.subtype
            else:
                m = mf.road_edge
                m.type = f.subtype
            for x, y, z in f.polyline().tolist():
                m.polyline.add(x=x, y=y, z=z)
            out.append(mf)
        return out


class _Builder:
    """Accumulates map features while a road is being assembled."""

    def __init__(self, lane_width: float, lane_type: int, speed_limit_mph: float):
        if lane_width <= 0.0:
            raise ValueError("lane_width must be positive")
        self.w = float(lane_width)
        self.lane_type = int(lane_type)
        self.speed_limit_mph = float(speed_limit_mph)
        self.feats: dict[int, Feature] = {}
        self._next = FIRST_FEATURE_ID

    def _new(self, kind: int, curve: Curve, subtype: int, **kw) -> int:
        if curve.length < 2.0 * POLYLINE_STEP:
            raise ValueError(f"map feature too short ({curve.length:.3f} m)")
        fid = self._next
        self._next += 1
        self.feats[fid] = Feature(fid, kind, curve, subtype, **kw)
        return fid

    def lane(self, curve: Curve, interpolating: bool = False) -> int:
        return self._new(sc.KIND_LANE, curve, self.lane_type, speed_limit_mph=self.speed_limit_mph,
                         interpolating=interpolating)

    def link(self, a: int, b: int) -> None:
        """Lane feature a leads into lane feature b."""
        self.feats[a].exit.append(b)
        self.feats[b].entry.append(a)

    def edge_along(self, lane_fid: int, side: int) -> int:
        """Add a road edge half a lane width beside a whole lane feature and register it as its boundary."""
        lane = self.feats[lane_fid]
        fid = self._new(sc.KIND_ROAD_EDGE, lane.curve.offset(0.5 * self.w if side == sc.SIDE_LEFT else -0.5 * self.w),
                        EDGE_TYPE)
        seg = (0, len(lane.stations()) - 1, fid, BOUNDARY_TYPE_EDGE)
        (lane.left_boundaries if side == sc.SIDE_LEFT else lane.right_boundaries).append(seg)
        return fid

    def bundle(self, ref: Curve, n_lanes: int, lane_breaks: Sequence[np.ndarray],
               bound_breaks: np.ndarray) -> list[list[int]]:
        """Add `n_lanes` parallel lanes with their lane lines, road edges, neighbours and boundaries.

        ref: centreline of the leftmost lane; lane k is the parallel curve at lateral offset -k * lane_width.
        lane_breaks[k]: stations (arc length along `ref`, increasing, first 0, last ref.length) at which lane
            k is cut into features. Cuts are radial: all lanes are cut on the same normal of `ref`.
        bound_breaks: the same for the lane lines and road edges.
        Returns the lane feature ids, [lane][segment], in driving order.

        Index conventions: a boundary or neighbour that covers the stations [q0, q1] of a lane feature is
        given the inclusive range of that feature's polyline points lying inside [q0, q1]; when a cut falls
        exactly on a polyline point, the point is shared by the ranges on both sides. Stretches containing
        fewer than two polyline points are not listed.
        """
        w = self.w
        offs = [-k * w for k in range(n_lanes)]

        def index_range(fid: int, off: float, r0: float, q0: float, q1: float) -> tuple[int, int] | None:
            base = ref.station_on_offset(r0, off)
            ua, ub = ref.station_on_offset(q0, off) - base, ref.station_on_offset(q1, off) - base
            u = self.feats[fid].stations()
            i0 = int(np.searchsorted(u, ua - 1e-6, side="left"))
            i1 = int(np.searchsorted(u, ub + 1e-6, side="right")) - 1
            return (i0, i1) if i1 > i0 else None

        def segments(fid: int, off: float, r0: float, q0: float, q1: float, pieces) -> list[tuple[int, int, int, int]]:
            out = []
            for l0, l1, bid, btype in pieces:
                a, b = max(q0, l0), min(q1, l1)
                rng = index_range(fid, off, r0, a, b) if b - a > 1e-9 else None
                if rng is not None:
                    out.append((rng[0], rng[1], bid, btype))
            return out

        # boundary b lies between lane b - 1 and lane b; b = 0 and b = n_lanes are the road edges
        bounds: list[list[tuple[float, float, int, int]]] = []
        for b in range(n_lanes + 1):
            is_edge = b in (0, n_lanes)
            off = 0.5 * w - b * w
            full = ref.offset(off)
            pieces = []
            for r0, r1 in zip(bound_breaks[:-1], bound_breaks[1:], strict=True):
                part = full.sub(float(ref.station_on_offset(r0, off)), float(ref.station_on_offset(r1, off)))
                if is_edge:
                    fid, btype = self._new(sc.KIND_ROAD_EDGE, part, EDGE_TYPE), BOUNDARY_TYPE_EDGE
                else:
                    fid, btype = self._new(sc.KIND_ROAD_LINE, part, LINE_TYPE), LINE_TYPE
                pieces.append((float(r0), float(r1), fid, btype))
            bounds.append(pieces)

        lanes: list[list[tuple[float, float, int]]] = []
        for k in range(n_lanes):
            full = ref.offset(offs[k])
            segs = []
            for r0, r1 in zip(lane_breaks[k][:-1], lane_breaks[k][1:], strict=True):
                part = full.sub(float(ref.station_on_offset(r0, offs[k])), float(ref.station_on_offset(r1, offs[k])))
                segs.append((float(r0), float(r1), self.lane(part)))
            for (_, _, a), (_, _, b) in zip(segs[:-1], segs[1:], strict=True):
                self.link(a, b)
            lanes.append(segs)

        for k in range(n_lanes):
            for r0, r1, fid in lanes[k]:
                self.feats[fid].left_boundaries = segments(fid, offs[k], r0, r0, r1, bounds[k])
                self.feats[fid].right_boundaries = segments(fid, offs[k], r0, r0, r1, bounds[k + 1])
        for k in range(n_lanes - 1):  # lane k (left) and lane k + 1 (right)
            for a0, a1, fa in lanes[k]:
                for b0, b1, fb in lanes[k + 1]:
                    o0, o1 = max(a0, b0), min(a1, b1)
                    if o1 - o0 <= 1e-9:
                        continue
                    ia = index_range(fa, offs[k], a0, o0, o1)
                    ib = index_range(fb, offs[k + 1], b0, o0, o1)
                    if ia is None or ib is None:
                        continue
                    self.feats[fa].right_neighbors.append(
                        Neighbor(fb, *ia, *ib, tuple(segments(fa, offs[k], a0, o0, o1, bounds[k + 1]))))
                    self.feats[fb].left_neighbors.append(
                        Neighbor(fa, *ib, *ia, tuple(segments(fb, offs[k + 1], b0, o0, o1, bounds[k + 1]))))
        return [[fid for _, _, fid in segs] for segs in lanes]

    def single(self, ref: Curve) -> int:
        """One lane as a single feature with a road edge on both sides. Returns its feature id."""
        ends = np.array([0.0, ref.length])
        return self.bundle(ref, 1, [ends], ends)[0][0]

    def route(self, index: int, label: str, fids: Sequence[int]) -> Lane:
        curves = [self.feats[f].curve for f in fids]
        breaks = np.concatenate([[0.0], np.cumsum([c.length for c in curves])])
        return Lane(index, label, Curve.concat(curves), tuple(fids), breaks)

    def end_of(self, fid: int) -> tuple[float, float, float]:
        """(x, y, heading) at the end of a feature."""
        c = self.feats[fid].curve
        x, y, h, _ = c.eval(c.length)
        return float(x), float(y), float(h)


def _parallel_road(name: str, ref: Curve, n_lanes: int, lane_width: float, n_segments: int, lane_type: int,
                   speed_limit_mph: float, stagger: float) -> Road:
    if n_lanes < 1 or n_segments < 1:
        raise ValueError("n_lanes and n_segments must be at least 1")
    b = _Builder(lane_width, lane_type, speed_limit_mph)
    even = np.linspace(0.0, ref.length, n_segments + 1)
    lane_breaks = []
    for k in range(n_lanes):
        br = even.copy()
        br[1:-1] += k * stagger
        if np.any(np.diff(br) < 2.0 * POLYLINE_STEP):
            raise ValueError("stagger too large for the segment length")
        lane_breaks.append(br)
    fids = b.bundle(ref, n_lanes, lane_breaks, even)
    return Road(name, lane_width, b.feats, [b.route(k, f"lane{k}", fids[k]) for k in range(n_lanes)])


def straight_road(n_lanes: int = 3, lane_width: float = 3.7, length: float = 400.0, heading: float = 0.0,
                  origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0), n_segments: int = 2,
                  lane_type: int = sc.LANE_SURFACE_STREET, speed_limit_mph: float = 45.0, stagger: float = 0.0) -> Road:
    """Straight road with `n_lanes` parallel lanes in the same direction.

    origin: (x, y, z) of the START OF THE CENTRELINE OF LANE 0 (the leftmost lane); heading: direction of
    travel. Lane k is centred k * lane_width to the right of lane 0, so every lane has length `length` and
    the same s denotes the same cross-section in all lanes.
    Each lane is a chain of `n_segments` lane features; lane lines and road edges are cut into `n_segments`
    equal features. stagger (m): the interior cuts of lane k are moved downstream by k * stagger, so that
    adjacent lane features overlap only partially and a lane feature can touch several boundary features
    (0 = all cuts aligned).
    """
    ref = Curve.build(origin[0], origin[1], heading, origin[2], [(length, 0.0)])
    return _parallel_road("straight", ref, n_lanes, lane_width, n_segments, lane_type, speed_limit_mph, stagger)


def curved_road(radius: float = 150.0, arc_length: float = 300.0, turn: str = "left", n_lanes: int = 3,
                lane_width: float = 3.7, heading: float = 0.0,
                origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0), n_segments: int = 2,
                lane_type: int = sc.LANE_SURFACE_STREET, speed_limit_mph: float = 45.0, stagger: float = 0.0) -> Road:
    """Road on a circular arc with `n_lanes` concentric lanes.

    radius and arc_length are those of the CENTRELINE OF LANE 0 (the leftmost lane), which starts at `origin`
    with direction `heading`. turn="left": the centre of curvature is on the left, lane k has radius
    radius + k * lane_width (lane 0 is the inside lane); turn="right": lane k has radius
    radius - k * lane_width. Lanes subtend the same angle, so lane k has length arc_length * radius_k / radius
    and a cross-section (a radial line) has different s in different lanes. Cuts (see straight_road) are
    radial; `stagger` is measured along lane 0.
    """
    if turn not in ("left", "right"):
        raise ValueError("turn must be 'left' or 'right'")
    kappa = (1.0 if turn == "left" else -1.0) / radius
    ref = Curve.build(origin[0], origin[1], heading, origin[2], [(arc_length, kappa)])
    return _parallel_road(f"curve_{turn}", ref, n_lanes, lane_width, n_segments, lane_type, speed_limit_mph, stagger)


def split_road(stem_length: float = 120.0, taper_length: float = 60.0, branch_length: float = 220.0,
               side: str = "right", lane_width: float = 3.7, heading: float = 0.0,
               origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0),
               lane_type: int = sc.LANE_SURFACE_STREET, speed_limit_mph: float = 45.0) -> Road:
    """One lane that forks into two.

    Layout along the direction of travel: a single STEM lane (stem_length, starting at `origin`); a TAPER zone
    (taper_length) in which the "through" lane continues straight while the "branch" lane moves one lane width
    to `side` on an S-curve (two equal arcs of opposite curvature); a PARALLEL zone (branch_length) in which
    the two lanes run side by side.
    Logical lanes, left to right: side="right": lane 0 = stem + through, lane 1 = stem + branch;
    side="left": lane 0 = stem + branch, lane 1 = stem + through. Both logical lanes share the stem feature,
    which has two exit lanes.
    Map: the stem and the parallel zone have road edges on both sides, and the parallel zone a lane line and
    neighbour relations. In the taper zone the two lane features overlap: they are NOT neighbours, each has
    only its outer road edge as boundary and none on the inner side.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    b = _Builder(lane_width, lane_type, speed_limit_mph)
    shift = -lane_width if side == "right" else lane_width
    stem = b.single(Curve.build(origin[0], origin[1], heading, origin[2], [(stem_length, 0.0)]))
    x, y, h = b.end_of(stem)
    through = b.lane(Curve.build(x, y, h, origin[2], [(taper_length, 0.0)]))
    branch = b.lane(Curve.build(x, y, h, origin[2], _s_curve(shift, taper_length)))
    left, right = (through, branch) if side == "right" else (branch, through)
    b.edge_along(left, sc.SIDE_LEFT)
    b.edge_along(right, sc.SIDE_RIGHT)
    b.link(stem, through)
    b.link(stem, branch)
    x, y, h = b.end_of(left)
    ends = np.array([0.0, branch_length])
    par = b.bundle(Curve.build(x, y, h, origin[2], [(branch_length, 0.0)]), 2, [ends, ends], ends)
    b.link(left, par[0][0])
    b.link(right, par[1][0])
    labels = ("through", "branch") if side == "right" else ("branch", "through")
    lanes = [b.route(0, labels[0], [stem, left, par[0][0]]), b.route(1, labels[1], [stem, right, par[1][0]])]
    return Road(f"split_{side}", lane_width, b.feats, lanes)


def merge_road(ramp_length: float = 120.0, taper_length: float = 60.0, downstream_length: float = 220.0,
               side: str = "right", lane_width: float = 3.7, heading: float = 0.0,
               origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0),
               lane_type: int = sc.LANE_SURFACE_STREET, speed_limit_mph: float = 45.0) -> Road:
    """An on-ramp (ending lane) joining a through lane: two lanes leading into one.

    Layout along the direction of travel: a PARALLEL zone (ramp_length) in which the ramp runs beside the
    through lane, on its `side`; a TAPER zone (taper_length) in which the through lane continues straight
    while the ramp moves one lane width sideways on an S-curve and ends ON the through lane's centreline,
    tangent to it; a single DOWNSTREAM lane (downstream_length) whose entry lanes are the through taper
    feature and the ramp taper feature.
    Logical lanes, left to right: side="right": lane 0 = through, lane 1 = ramp; side="left": lane 0 = ramp,
    lane 1 = through. Both logical lanes end with the shared downstream feature. `origin` is the start of the
    centreline of lane 0. `Road.merge_points` holds the arc length at which the ramp lane reaches the
    downstream feature.
    Map: boundaries and neighbours as in split_road (none between the two lanes inside the taper zone).
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    b = _Builder(lane_width, lane_type, speed_limit_mph)
    ends = np.array([0.0, ramp_length])
    par = b.bundle(Curve.build(origin[0], origin[1], heading, origin[2], [(ramp_length, 0.0)]), 2, [ends, ends], ends)
    i_through, i_ramp = (0, 1) if side == "right" else (1, 0)
    x, y, h = b.end_of(par[i_through][0])
    through = b.lane(Curve.build(x, y, h, origin[2], [(taper_length, 0.0)]))
    x, y, h = b.end_of(par[i_ramp][0])
    shift = lane_width if side == "right" else -lane_width   # the ramp moves towards the through lane
    ramp = b.lane(Curve.build(x, y, h, origin[2], _s_curve(shift, taper_length)))
    b.edge_along(through if side == "right" else ramp, sc.SIDE_LEFT)
    b.edge_along(ramp if side == "right" else through, sc.SIDE_RIGHT)
    b.link(par[i_through][0], through)
    b.link(par[i_ramp][0], ramp)
    x, y, h = b.end_of(through)
    down = b.single(Curve.build(x, y, h, origin[2], [(downstream_length, 0.0)]))
    b.link(through, down)
    b.link(ramp, down)
    routes = {i_through: ("through", [par[i_through][0], through, down]),
              i_ramp: ("ramp", [par[i_ramp][0], ramp, down])}
    lanes = [b.route(i, routes[i][0], routes[i][1]) for i in (0, 1)]
    merge = MergePoint(lane=i_ramp, s=float(lanes[i_ramp].breaks[2]), into_lane=i_through)
    return Road(f"merge_{side}", lane_width, b.feats, lanes, merge_points=[merge])


def junction(approach_length: float = 100.0, junction_length: float = 30.0, turn_radius: float = 15.0,
             exit_length: float = 150.0, turn: str = "left", lane_width: float = 3.7, heading: float = 0.0,
             origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0),
             lane_type: int = sc.LANE_SURFACE_STREET, speed_limit_mph: float = 35.0) -> Road:
    """An intersection with one through movement and one turning movement out of a single approach lane.

    Layout: an APPROACH lane (approach_length, starting at `origin`, direction `heading`) with two exit lanes:
    a straight THROUGH connector (junction_length) leading into a straight exit lane (exit_length), and a
    TURN connector, a 90-degree arc of radius turn_radius to the `turn` side, leading into an exit lane
    (exit_length) at right angles to the approach. The two connectors start at the same point and overlap
    at first.
    Logical lanes, left to right: turn="left": lane 0 = turning movement, lane 1 = through movement;
    turn="right": lane 0 = through, lane 1 = turn. Both share the approach feature.
    Map: the approach and exit lanes have a road edge on each side. The two connector lanes inside the
    intersection have NO boundaries and NO neighbours and are flagged `interpolating`. `Road.signal_lanes`
    are the two connectors.
    """
    if turn not in ("left", "right"):
        raise ValueError("turn must be 'left' or 'right'")
    b = _Builder(lane_width, lane_type, speed_limit_mph)
    z = origin[2]
    approach = b.single(Curve.build(origin[0], origin[1], heading, z, [(approach_length, 0.0)]))
    x, y, h = b.end_of(approach)
    kappa = (1.0 if turn == "left" else -1.0) / turn_radius
    conn_t = b.lane(Curve.build(x, y, h, z, [(junction_length, 0.0)]), interpolating=True)
    conn_r = b.lane(Curve.build(x, y, h, z, [(0.5 * math.pi * turn_radius, kappa)]), interpolating=True)
    exit_t = b.single(Curve.build(*b.end_of(conn_t), z, [(exit_length, 0.0)]))
    exit_r = b.single(Curve.build(*b.end_of(conn_r), z, [(exit_length, 0.0)]))
    for a, c in ((approach, conn_t), (approach, conn_r), (conn_t, exit_t), (conn_r, exit_r)):
        b.link(a, c)
    routes = [("turn", [approach, conn_r, exit_r]), ("through", [approach, conn_t, exit_t])]
    if turn == "right":
        routes.reverse()
    lanes = [b.route(i, label, fids) for i, (label, fids) in enumerate(routes)]
    return Road(f"junction_{turn}", lane_width, b.feats, lanes, signal_lanes=[conn_t, conn_r])


def overpass(n_lanes: int = 2, lane_width: float = 3.7, length: float = 300.0, heading: float = 0.0,
             origin: tuple[float, float, float] = (1000.0, 2000.0, 10.0), crossing_angle: float = 0.5 * math.pi,
             dz: float = 6.0, n_segments: int = 2, lane_type: int = sc.LANE_SURFACE_STREET,
             speed_limit_mph: float = 45.0) -> Road:
    """Two straight roads that cross at different heights, with no connection between them.

    Lower road: as straight_road(n_lanes, lane_width, length, heading, origin), at height origin[2].
    Upper road: same cross-section and length, direction heading + crossing_angle, at height origin[2] + dz;
    the centreline of its leftmost lane passes over the centreline of the lower road's leftmost lane where
    both are at half their length.
    Logical lanes: 0 .. n_lanes - 1 are the lower road (left to right), n_lanes .. 2 * n_lanes - 1 the upper
    road (left to right).
    """
    b = _Builder(lane_width, lane_type, speed_limit_mph)
    even = np.linspace(0.0, length, n_segments + 1)
    low = Curve.build(origin[0], origin[1], heading, origin[2], [(length, 0.0)])
    xm, ym, _, _ = low.eval(0.5 * length)
    hu = heading + crossing_angle
    up = Curve.build(float(xm) - 0.5 * length * math.cos(hu), float(ym) - 0.5 * length * math.sin(hu), hu,
                     origin[2] + dz, [(length, 0.0)])
    f_low = b.bundle(low, n_lanes, [even] * n_lanes, even)
    f_up = b.bundle(up, n_lanes, [even] * n_lanes, even)
    lanes = [b.route(k, f"lower{k}", f_low[k]) for k in range(n_lanes)]
    lanes += [b.route(n_lanes + k, f"upper{k}", f_up[k]) for k in range(n_lanes)]
    return Road("overpass", lane_width, b.feats, lanes)


# ==================================================================================================
# Vehicles and their continuous-time motion
# ==================================================================================================
@dataclass(frozen=True)
class LaneChange:
    """A lane change into the adjacent logical lane `to_lane`, starting at t_start (s) and lasting `duration` (s)."""

    t_start: float
    duration: float
    to_lane: int


@dataclass(frozen=True)
class VehicleSpec:
    """One object that follows a logical lane (see the module docstring for the motion model).

    length, width, height: box size (m). lane: logical lane index at t = 0 (the origin lane). s0: arc length
    of the box centre along that lane at t = 0 (m). speed: ds/dt at t = 0 (m/s, >= 0). accel: constant
    d2s/dt2 (m/s^2) until the speed reaches zero. valid_from / valid_to: first and LAST valid frame index
    (inclusive; None = the last frame of the scenario). object_id: Track.id (None = FIRST_OBJECT_ID +
    OBJECT_ID_STEP * track index).
    """

    length: float
    width: float
    height: float
    lane: int
    s0: float
    speed: float
    accel: float = 0.0
    lane_change: LaneChange | None = None
    valid_from: int = 0
    valid_to: int | None = None
    object_type: int = sc.TYPE_VEHICLE
    object_id: int | None = None


def _longitudinal(spec: VehicleSpec, t):
    """s(t) and ds/dt(t) of the origin-lane arc length; the vehicle stands still while speed + accel * t <= 0."""
    t = np.asarray(t, dtype=np.float64)
    if spec.accel == 0.0:
        return spec.s0 + spec.speed * t, np.full(t.shape, float(spec.speed))
    v = spec.speed + spec.accel * t
    moving = v > 0.0
    s_rest = spec.s0 - spec.speed ** 2 / (2.0 * spec.accel)
    return np.where(moving, spec.s0 + spec.speed * t + 0.5 * spec.accel * t * t, s_rest), np.where(moving, v, 0.0)


def lane_change_offset(road: Road, spec: VehicleSpec) -> float:
    """Signed lateral offset (m) of the target lane's centreline from the origin lane's: +lane_width for a
    change to the left, -lane_width to the right. Raises ValueError if the lanes are not adjacent where the
    manoeuvre starts."""
    lc = spec.lane_change
    if lc is None:
        return 0.0
    if not 0 <= lc.to_lane < road.n_lanes or lc.to_lane == spec.lane:
        raise ValueError(f"invalid target lane {lc.to_lane}")
    origin, target = road.lanes[spec.lane].curve, road.lanes[lc.to_lane].curve
    s_on, _ = _longitudinal(spec, lc.t_start)
    x, y, _, _ = origin.eval(s_on)
    s_b, d_b = target.project(x, y)
    if (abs(abs(float(d_b)) - road.lane_width) > 1e-6 or abs(origin.z - target.z) > 1e-6
            or not 0.0 <= float(s_b) <= target.length):
        raise ValueError(f"lane {lc.to_lane} is not adjacent to lane {spec.lane} at s = {float(s_on):.1f} m")
    return math.copysign(road.lane_width, -float(d_b))


def _frenet_state(curve: Curve, s, sd, d, dd, height: float) -> dict[str, np.ndarray]:
    """Global state of a point moving at arc length s(t), offset d(t) (time derivatives sd, dd) along `curve`."""
    x, y, th, k = curve.eval(s, d)
    vt = sd * (1.0 - k * d)                 # speed along the lane tangent
    c, sn = np.cos(th), np.sin(th)
    vx, vy = vt * c - dd * sn, vt * sn + dd * c
    return {"x": x, "y": y, "z": np.full(np.shape(x), curve.z + 0.5 * height),
            "heading": sc.wrap_angle(th + np.arctan2(dd, vt)), "vx": vx, "vy": vy, "speed": np.hypot(vx, vy),
            "s": np.asarray(s, float) + 0.0 * x, "d": np.asarray(d, float) + 0.0 * x}


def vehicle_state(road: Road, spec: VehicleSpec, t) -> dict[str, np.ndarray]:
    """Exact continuous-time state of a vehicle at time(s) t (s, any real values, not only frame times).

    Returns arrays shaped like t: x, y, z (box centre, global, m), heading (rad, wrapped to [-pi, pi)),
    vx, vy (m/s, global axes, exact derivative of x, y), speed (m/s, ground speed), and the road coordinates
    s, d (m) RELATIVE TO THE ORIGIN LANE `spec.lane` (also after a lane change, when d = +-lane_width).
    """
    t = np.asarray(t, dtype=np.float64)
    s, sd = _longitudinal(spec, t)
    lc = spec.lane_change
    if lc is None:
        d = dd = np.zeros(t.shape)
    else:
        delta = lane_change_offset(road, spec)
        tau = np.clip((t - lc.t_start) / lc.duration, 0.0, 1.0)
        d = delta * tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)
        dd = delta * 30.0 * tau ** 2 * (1.0 - tau) ** 2 / lc.duration
    return _frenet_state(road.lanes[spec.lane].curve, s, sd, d, dd, spec.height)


def lane_extent(road: Road, lane: int, x, y, heading, length: float, width: float):
    """Longitudinal extent of a (possibly yawed) box along logical lane `lane`. Returns (s_rear, s_front).

    Projection rule used for every gap in the ground truth: each of the four box corners (centre +- length/2
    along the box heading, +- width/2 across it) is projected orthogonally onto the lane's centreline (its
    closest point, see Curve.project); s_rear and s_front are the smallest and the largest arc length of the
    four foot points. On a straight lane with the box yawed by psi relative to the lane this is
    s_centre -+ (length/2 * |cos psi| + width/2 * |sin psi|).
    """
    c = box_corners(x, y, heading, length, width)
    s, _ = road.lanes[lane].curve.project(c[..., 0], c[..., 1])
    return s.min(axis=-1), s.max(axis=-1)


# ==================================================================================================
# Ground truth
# ==================================================================================================
def _upcrossing(f: Callable, t0: float, t1: float, last: bool) -> float:
    """First (or last) time in [t0, t1] at which f goes from negative to non-negative.

    f is scanned on a grid of at most 1 ms and the bracket is refined with Brent's method (1e-12 s).
    Returns t0 if f >= 0 on the whole grid and nan if f < 0 on the whole grid.
    """
    grid = np.linspace(t0, t1, max(int(math.ceil((t1 - t0) / 1e-3)), 1000) + 1)
    v = f(grid)
    up = np.flatnonzero((v[:-1] < 0.0) & (v[1:] >= 0.0))
    if up.size == 0:
        return t0 if v[0] >= 0.0 else math.nan
    j = int(up[-1] if last else up[0])
    return float(brentq(lambda t: float(f(np.float64(t))), grid[j], grid[j + 1], xtol=1e-12))


def _present(spec: VehicleSpec, t: float, n_steps: int) -> bool:
    """True if t lies inside the object's nominal validity window (random validity gaps are ignored)."""
    last = n_steps - 1 if spec.valid_to is None else spec.valid_to
    return spec.valid_from * DT - 1e-9 <= t <= last * DT + 1e-9


def _lag_lead(road: Road, specs: Sequence[VehicleSpec], i: int, lane: int, t: float,
              n_steps: int) -> tuple[int | None, int | None]:
    """Track indices of the lag and lead vehicle of track i in logical lane `lane` at time t (None if absent).

    Candidates are the other objects of type VEHICLE that are present at t, drive at the height of `lane`
    (within 1 m) and whose box CENTRE lies strictly inside the lane: |d| < lane_width / 2 and 0 <= s <= lane
    length, (s, d) being the projection of the centre on the lane's centreline. The lag is the candidate with
    the largest s below the s of track i's centre, the lead the one with the smallest s above it.
    """
    curve = road.lanes[lane].curve
    me = vehicle_state(road, specs[i], t)
    s_me = float(curve.project(me["x"], me["y"])[0])
    lag = lead = None
    s_lag, s_lead = -math.inf, math.inf
    for j, o in enumerate(specs):
        if j == i or o.object_type != sc.TYPE_VEHICLE or not _present(o, t, n_steps):
            continue
        if abs(road.lanes[o.lane].curve.z - curve.z) > 1.0:
            continue
        st = vehicle_state(road, o, t)
        s, d = (float(v) for v in curve.project(st["x"], st["y"]))
        if not (abs(d) < 0.5 * road.lane_width and 0.0 <= s <= curve.length):
            continue
        if s_lag < s < s_me:
            lag, s_lag = j, s
        elif s_me < s < s_lead:
            lead, s_lead = j, s
    return lag, lead


def _gap(road: Road, lane: int, rear: VehicleSpec, front: VehicleSpec, t: float) -> float:
    """Bumper-to-bumper gap (m) along `lane` at time t: s_rear of the front box minus s_front of the rear box."""
    a, b = vehicle_state(road, rear, t), vehicle_state(road, front, t)
    _, a_front = lane_extent(road, lane, a["x"], a["y"], a["heading"], rear.length, rear.width)
    b_rear, _ = lane_extent(road, lane, b["x"], b["y"], b["heading"], front.length, front.width)
    return float(b_rear - a_front)


def _partners(road: Road, specs: Sequence[VehicleSpec], ids: Sequence[int], i: int, lane: int, t_id: float,
              times: dict[str, float], sdc: int, n_steps: int) -> dict:
    """Lag / lead of track i in `lane` identified at time t_id, with gaps and speeds at each of `times`."""
    lag, lead = _lag_lead(road, specs, i, lane, t_id, n_steps)
    out = {"lag_id": None if lag is None else ids[lag], "lead_id": None if lead is None else ids[lead],
           "lag_is_sdc": lag == sdc, "lead_is_sdc": lead == sdc}
    for name, t in times.items():
        out[f"cutter_speed_{name}"] = float(vehicle_state(road, specs[i], t)["speed"])
        for role, j in (("lag", lag), ("lead", lead)):
            ok = j is not None and _present(specs[j], t, n_steps)
            out[f"{role}_speed_{name}"] = float(vehicle_state(road, specs[j], t)["speed"]) if ok else None
            if not ok:
                out[f"{role}_gap_{name}"] = None
            elif role == "lag":
                out[f"{role}_gap_{name}"] = _gap(road, lane, specs[j], specs[i], t)
            else:
                out[f"{role}_gap_{name}"] = _gap(road, lane, specs[i], specs[j], t)
    return out


def _lane_change_truth(road: Road, specs: Sequence[VehicleSpec], ids: Sequence[int], i: int, sdc: int,
                       n_steps: int) -> dict:
    spec = specs[i]
    lc = spec.lane_change
    delta = lane_change_offset(road, spec)
    sign = 1.0 if delta > 0.0 else -1.0
    origin = road.lanes[spec.lane].curve
    t_onset, t_complete = lc.t_start, lc.t_start + lc.duration
    t_cross = lc.t_start + 0.5 * lc.duration  # q(1/2) = 1/2 exactly: the centre is on the line at mid-manoeuvre

    def beyond_line(t) -> np.ndarray:
        """[..., 4] distance (m) of each box corner beyond the lane line, positive on the target-lane side."""
        st = vehicle_state(road, spec, t)
        c = box_corners(st["x"], st["y"], st["heading"], spec.length, spec.width)
        return sign * origin.project(c[..., 0], c[..., 1])[1] - 0.5 * road.lane_width

    t_touch = _upcrossing(lambda t: beyond_line(t).max(axis=-1), t_onset, t_complete, last=False)
    t_full = _upcrossing(lambda t: beyond_line(t).min(axis=-1), t_onset, t_complete, last=True)

    st = vehicle_state(road, spec, t_cross)
    s_to = road.project(lc.to_lane, st["x"], st["y"])[0]
    last = n_steps - 1 if spec.valid_to is None else spec.valid_to
    out = {
        "object_id": ids[i], "track_index": i, "is_sdc": i == sdc,
        "from_lane": spec.lane, "to_lane": lc.to_lane, "direction": "left" if delta > 0.0 else "right",
        "from_feature_id": int(road.lane_feature_at(spec.lane, st["s"])),
        "to_feature_id": int(road.lane_feature_at(lc.to_lane, s_to)),
        "t_onset": t_onset, "t_touch": t_touch, "t_cross": t_cross, "t_full": t_full, "t_complete": t_complete,
        "observed": spec.valid_from * DT <= t_onset + 1e-9 and t_complete <= last * DT + 1e-9,
    }
    out.update(_partners(road, specs, ids, i, lc.to_lane, t_cross, {"cross": t_cross, "onset": t_onset}, sdc, n_steps))
    lag0, lead0 = _lag_lead(road, specs, i, lc.to_lane, t_onset, n_steps)
    out["lag_id_at_onset"] = None if lag0 is None else ids[lag0]
    out["lead_id_at_onset"] = None if lead0 is None else ids[lead0]
    return out


def _merge_truth(road: Road, specs: Sequence[VehicleSpec], ids: Sequence[int], i: int, mp: MergePoint, sdc: int,
                 n_steps: int) -> dict | None:
    spec = specs[i]
    last = n_steps - 1 if spec.valid_to is None else spec.valid_to
    t_lo, t_hi = spec.valid_from * DT, last * DT

    def before(t: float) -> float:
        return float(_longitudinal(spec, t)[0]) - mp.s

    if not (before(t_lo) < 0.0 <= before(t_hi)):
        return None
    t_merge = float(brentq(before, t_lo, t_hi, xtol=1e-12))
    out = {"object_id": ids[i], "track_index": i, "is_sdc": i == sdc, "from_lane": mp.lane, "into_lane": mp.into_lane,
           "from_feature_id": int(road.lanes[mp.lane].feature_ids[-2]),
           "into_feature_id": int(road.lanes[mp.lane].feature_ids[-1]), "t_merge": t_merge}
    out.update(_partners(road, specs, ids, i, mp.into_lane, t_merge, {"merge": t_merge}, sdc, n_steps))
    return out


def _check_spec(road: Road, spec: VehicleSpec, i: int, n_steps: int) -> tuple[int, int]:
    """Validate one spec against the road and the window; returns its (first, last) valid frame."""
    last = n_steps - 1 if spec.valid_to is None else spec.valid_to
    if not 0 <= spec.lane < road.n_lanes:
        raise ValueError(f"vehicle {i}: lane {spec.lane} does not exist")
    if not 0 <= spec.valid_from <= last <= n_steps - 1:
        raise ValueError(f"vehicle {i}: invalid validity window {spec.valid_from}..{last}")
    if spec.speed < 0.0 or min(spec.length, spec.width, spec.height) <= 0.0:
        raise ValueError(f"vehicle {i}: speed must be >= 0 and the box size positive")
    t = np.arange(spec.valid_from, last + 1) * DT
    s, sd = _longitudinal(spec, t)
    length = road.lane_length(spec.lane)
    if s.min() < -1e-9 or s.max() > length + 1e-9:
        raise ValueError(f"vehicle {i}: leaves lane {spec.lane} (s in [{s.min():.1f}, {s.max():.1f}] m, lane length "
                         f"{length:.1f} m); lengthen the road or shorten the validity window")
    lc = spec.lane_change
    if lc is not None:
        if lc.duration <= 0.0:
            raise ValueError(f"vehicle {i}: lane-change duration must be positive")
        delta = lane_change_offset(road, spec)
        during = (t > lc.t_start) & (t < lc.t_start + lc.duration)
        if np.any(sd[during] <= 0.0) or float(_longitudinal(spec, lc.t_start + 0.5 * lc.duration)[1]) <= 0.0:
            raise ValueError(f"vehicle {i}: stands still during its lane change")
        after = t >= lc.t_start
        st = vehicle_state(road, spec, t[after])
        s_b, d_b = road.project(lc.to_lane, st["x"], st["y"])
        if s_b.size and (np.abs(d_b - (st["d"] - delta)).max() > 1e-6 or s_b.min() < -1e-9
                         or s_b.max() > road.lane_length(lc.to_lane) + 1e-9):
            raise ValueError(f"vehicle {i}: lane {lc.to_lane} does not stay parallel to lane {spec.lane} "
                             "from the start of the lane change to the end of the track")
    return spec.valid_from, last


def build_scenario(road: Road, vehicles: Sequence[VehicleSpec], T: int = 199, scenario_id: str = "synthetic",
                   current_time_index: int = 10, sdc: int = 0, *, pos_noise: float = 0.0,
                   heading_noise: float = 0.0, size_noise: float = 0.0, n_validity_gaps: int = 0,
                   unwrapped_headings: bool = False, add_pedestrian: bool = False, add_cyclist: bool = False,
                   objects_of_interest: Sequence[int] = (), tracks_to_predict: Sequence[int] = (),
                   traffic_signals: bool = False, seed: int = 0) -> tuple[scenario_pb2.Scenario, dict]:
    """Build one Scenario proto and its ground truth.

    road, vehicles: see Road and VehicleSpec. Track index i is vehicles[i]. T: number of 10 Hz time steps
    (91 or 199 in WOMD); timestamps are i * 0.1 s. sdc: index into `vehicles` of the SDC (must be a VEHICLE).

    Options (all off by default; every random draw comes from numpy.random.default_rng(seed)):
    pos_noise: std (m) of independent Gaussian noise added to center_x and center_y of every state
        (center_z and the velocities stay exact).
    heading_noise: std (rad) of Gaussian noise added to every heading.
    size_noise: std (m) of Gaussian noise added to length, width and height of every state.
    n_validity_gaps: number of gaps of 1..8 consecutive invalid states cut into randomly chosen tracks other
        than the SDC. Invalid states (gaps and frames outside valid_from..valid_to) carry valid=False and no
        other field.
    unwrapped_headings: add +2 pi or -2 pi to about 30 % of the headings, so raw values leave [-pi, pi).
    add_pedestrian, add_cyclist: append a pedestrian / cyclist track moving beside the right edge of the
        last logical lane (2.0 m and 0.8 m outside the lane); they are never lag or lead vehicles.
    objects_of_interest: indices into `vehicles`; their object IDS are written to the proto.
    tracks_to_predict: indices into `vehicles`, written as track indices with difficulty LEVEL_1, LEVEL_2,
        LEVEL_1, ... in the given order.
    traffic_signals: write a GO 6 s / CAUTION 3 s / STOP 6 s cycle with a random phase for every lane feature
        in road.signal_lanes, with the stop point at the start of that feature. dynamic_map_states always
        has T entries (with no lane states when the option is off).

    Returns (scenario, truth). `truth` describes the noise-free continuous-time model:
      scenario_id, n_steps, dt, road (the Road object)
      object_id int64 [N], object_type uint8 [N], sdc_track_index, sdc_object_id
      valid bool [N, T]                 as written to the proto (validity window and random gaps)
      x, y, z, heading, vx, vy float64 [N, T]   exact states at the frame times, NaN outside the validity
                                        window (random gaps are NOT blanked); heading wrapped to [-pi, pi)
      length, width, height float64 [N] nominal box size
      lane int32 [N, T]                 logical lane index occupied by the box centre: the origin lane before
                                        t_cross, the target lane from t_cross on; -1 outside the validity
                                        window and for the pedestrian / cyclist
      lane_feature_id int64 [N, T]      id of the lane feature of that lane containing the centre; -1 as above.
                                        Logical lanes can share features (split stem, merge downstream lane,
                                        junction approach): two vehicles are in the same physical lane when
                                        their lane_feature_id agree, whatever their `lane`
      s, d float64 [N, T]               arc length along and lateral offset (left positive) from that lane's
                                        centreline; NaN as above
      lane_changes: list of dicts, one per vehicle with a LaneChange, in track order:
        object_id, track_index, is_sdc (the lane-changing vehicle is the SDC), from_lane, to_lane (logical
        lane indices), direction ("left" / "right"), from_feature_id, to_feature_id (lane features beside the
        box centre at t_cross)
        t_onset     start of the lateral motion (= t_start)
        t_touch     first instant at which a box corner reaches the lane line between the two lanes
        t_cross     instant at which the box centre is on the lane line (= t_start + duration / 2)
        t_full      instant at which the last box corner passes the lane line
        t_complete  end of the lateral motion (= t_start + duration)
                    The lane line is the curve half a lane width from the origin lane's centreline, i.e. the
                    curve sampled by the road_line feature. t_touch and t_full are roots of the corner
                    positions of the continuous-time model (1 ms scan refined to 1e-12 s), not of the 10 Hz
                    samples; t_touch = t_onset if a corner is over the line from the start and t_full is nan
                    if the box never clears the line. Times are in seconds from the first frame and may lie
                    outside the scenario window.
        observed    True if [t_onset, t_complete] lies inside the vehicle's validity window
        lag_id, lead_id   object ids of the nearest vehicle behind / ahead IN THE TARGET LANE AT t_cross, or
                    None (rule: see _lag_lead); lag_is_sdc, lead_is_sdc
        lag_gap_cross, lead_gap_cross, lag_gap_onset, lead_gap_onset   bumper-to-bumper gaps (m) along the
                    target lane to THOSE vehicles at t_cross and at t_onset: lag gap = s_rear(cutter) -
                    s_front(lag), lead gap = s_rear(lead) - s_front(cutter), with the box extents of
                    `lane_extent` on the target lane's centreline. A gap is negative when the boxes overlap
                    along the lane (possible at t_onset, when the cutter is still in its own lane) and None
                    if there is no such vehicle or it is outside its validity window at that time.
        cutter_speed_cross, lag_speed_cross, lead_speed_cross, cutter_speed_onset, lag_speed_onset,
        lead_speed_onset   ground speeds (m/s); None like the gaps
        lag_id_at_onset, lead_id_at_onset   the nearest vehicles in the target lane identified at t_onset
      merges: list of dicts, one per vehicle on a merging lane (Road.merge_points) whose centre reaches the
        shared downstream feature inside its validity window: object_id, track_index, is_sdc, from_lane,
        into_lane, from_feature_id, into_feature_id, t_merge, and lag_id, lead_id, lag_is_sdc, lead_is_sdc,
        lag_gap_merge, lead_gap_merge, cutter_speed_merge, lag_speed_merge, lead_speed_merge defined as above
        on lane `into_lane` at t_merge. A merge is NOT a lane change: no lane line is crossed.
    """
    specs = list(vehicles)
    n_veh = len(specs)
    if not 0 <= sdc < n_veh or specs[sdc].object_type != sc.TYPE_VEHICLE:
        raise ValueError("sdc must index a vehicle of type VEHICLE")
    if not 0 <= current_time_index < T:
        raise ValueError("current_time_index outside the scenario")
    rng = np.random.default_rng(seed)
    t_all = np.arange(T) * DT
    span = (T - 1) * DT

    # pedestrian / cyclist: (type, (length, width, height), s0, speed, lateral offset) beside the last lane
    extras = []
    last_lane = road.lanes[-1].curve
    if add_pedestrian:
        extras.append((sc.TYPE_PEDESTRIAN, (0.9, 0.8, 1.75), 0.30 * last_lane.length,
                       min(1.4, 0.6 * last_lane.length / span), -(0.5 * road.lane_width + 2.0)))
    if add_cyclist:
        extras.append((sc.TYPE_CYCLIST, (1.8, 0.6, 1.7), 0.15 * last_lane.length,
                       min(5.0, 0.6 * last_lane.length / span), -(0.5 * road.lane_width + 0.8)))
    n = n_veh + len(extras)

    ids = [FIRST_OBJECT_ID + OBJECT_ID_STEP * i if i >= n_veh or specs[i].object_id is None else specs[i].object_id
           for i in range(n)]
    if len(set(ids)) != n:
        raise ValueError("object ids are not unique")
    types = [s.object_type for s in specs] + [e[0] for e in extras]
    dims = np.array([(s.length, s.width, s.height) for s in specs] + [e[1] for e in extras], dtype=np.float64)

    keys = ("x", "y", "z", "heading", "vx", "vy")
    exact = {k: np.full((n, T), np.nan) for k in keys}
    valid = np.zeros((n, T), dtype=bool)
    lane = np.full((n, T), -1, dtype=np.int32)
    lane_fid = np.full((n, T), -1, dtype=np.int64)
    s_arr = np.full((n, T), np.nan)
    d_arr = np.full((n, T), np.nan)
    for i, spec in enumerate(specs):
        f0, f1 = _check_spec(road, spec, i, T)
        fr = slice(f0, f1 + 1)
        st = vehicle_state(road, spec, t_all[fr])
        for k in keys:
            exact[k][i, fr] = st[k]
        valid[i, fr] = True
        li, si, di = np.full(f1 + 1 - f0, spec.lane), st["s"].copy(), st["d"].copy()
        fi = road.lane_feature_at(spec.lane, si)
        lc = spec.lane_change
        if lc is not None:
            after = t_all[fr] >= lc.t_start + 0.5 * lc.duration
            si[after], di[after] = road.project(lc.to_lane, st["x"][after], st["y"][after])
            li[after] = lc.to_lane
            fi[after] = road.lane_feature_at(lc.to_lane, si[after])
        lane[i, fr], lane_fid[i, fr], s_arr[i, fr], d_arr[i, fr] = li, fi, si, di
    for j, (_, size, s0, speed, off) in enumerate(extras):
        st = _frenet_state(last_lane, s0 + speed * t_all, np.full(T, speed), np.full(T, off), np.zeros(T), size[2])
        for k in keys:
            exact[k][n_veh + j] = st[k]
        valid[n_veh + j] = True

    # ---- optional perturbations of what is written to the proto ------------------------------------
    out = {k: v.copy() for k, v in exact.items()}
    size = np.repeat(dims[:, None, :], T, axis=1)
    if pos_noise > 0.0:
        out["x"] += rng.normal(0.0, pos_noise, (n, T))
        out["y"] += rng.normal(0.0, pos_noise, (n, T))
    if heading_noise > 0.0:
        out["heading"] = sc.wrap_angle(out["heading"] + rng.normal(0.0, heading_noise, (n, T)))
    if size_noise > 0.0:
        size = np.maximum(size + rng.normal(0.0, size_noise, (n, T, 3)), 0.1)
    others = [i for i in range(n) if i != sdc]
    if others:
        for _ in range(n_validity_gaps):
            i = others[int(rng.integers(len(others)))]
            length = int(rng.integers(1, 9))
            start = int(rng.integers(1, max(T - length, 2)))
            valid[i, start:start + length] = False
    if unwrapped_headings:
        out["heading"] = out["heading"] + 2.0 * np.pi * rng.choice([-1.0, 0.0, 1.0], size=(n, T), p=[0.15, 0.7, 0.15])

    # ---- proto ---------------------------------------------------------------------------------------
    scn = scenario_pb2.Scenario(scenario_id=scenario_id, current_time_index=current_time_index, sdc_track_index=sdc)
    scn.timestamps_seconds.extend((np.arange(T) / 10.0).tolist())
    cols = [out[k].tolist() for k in keys]
    size_l, valid_l = size.tolist(), valid.tolist()
    for i in range(n):
        track = scn.tracks.add(id=ids[i], object_type=types[i])
        for t in range(T):
            if not valid_l[i][t]:
                track.states.add(valid=False)
                continue
            track.states.add(center_x=cols[0][i][t], center_y=cols[1][i][t], center_z=cols[2][i][t],
                             length=size_l[i][t][0], width=size_l[i][t][1], height=size_l[i][t][2],
                             heading=cols[3][i][t], velocity_x=cols[4][i][t], velocity_y=cols[5][i][t], valid=True)
    scn.map_features.extend(road.map_features())
    sites = []
    if traffic_signals:
        go, caution, stop = (map_pb2.TrafficSignalLaneState.LANE_STATE_GO,
                             map_pb2.TrafficSignalLaneState.LANE_STATE_CAUTION,
                             map_pb2.TrafficSignalLaneState.LANE_STATE_STOP)
        for fid in road.signal_lanes:
            sites.append((fid, road.features[fid].polyline()[0].tolist(), float(rng.uniform(0.0, 15.0))))
    for t in range(T):
        dyn = scn.dynamic_map_states.add()
        for fid, (px, py, pz), phase in sites:
            u = (t * DT + phase) % 15.0
            ls = dyn.lane_states.add(lane=fid, state=go if u < 6.0 else caution if u < 9.0 else stop)
            ls.stop_point.x, ls.stop_point.y, ls.stop_point.z = px, py, pz
    for i in objects_of_interest:
        scn.objects_of_interest.append(ids[i])
    for k, i in enumerate(tracks_to_predict):
        if not 0 <= i < n_veh:
            raise ValueError("tracks_to_predict must index `vehicles`")
        scn.tracks_to_predict.add(track_index=i, difficulty=scenario_pb2.RequiredPrediction.LEVEL_1 + k % 2)

    # ---- ground truth --------------------------------------------------------------------------------
    truth = {
        "scenario_id": scenario_id, "n_steps": T, "dt": DT, "road": road,
        "object_id": np.asarray(ids, dtype=np.int64), "object_type": np.asarray(types, dtype=np.uint8),
        "sdc_track_index": sdc, "sdc_object_id": ids[sdc], "valid": valid, **exact,
        "length": dims[:, 0].copy(), "width": dims[:, 1].copy(), "height": dims[:, 2].copy(),
        "lane": lane, "lane_feature_id": lane_fid, "s": s_arr, "d": d_arr,
        "lane_changes": [_lane_change_truth(road, specs, ids, i, sdc, T)
                         for i, spec in enumerate(specs) if spec.lane_change is not None],
        "merges": [],
    }
    for mp in road.merge_points:
        for i, spec in enumerate(specs):
            if spec.lane == mp.lane and spec.lane_change is None:
                m = _merge_truth(road, specs, ids, i, mp, sdc, T)
                if m is not None:
                    truth["merges"].append(m)
    return scn, truth


# ==================================================================================================
# Ready-made scenes. Each returns (Scenario, truth); **options are passed on to build_scenario.
# Roads are sized so that every vehicle stays on its lane for any T up to 199.
# ==================================================================================================
def scene_cutin_straight(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Straight three-lane road; track 1 moves from lane 0 (left) to lane 1 ahead of the SDC (track 0), behind
    track 2. Truth: one lane change to the right, lag = SDC, lead = track 2."""
    span = (T - 1) * DT
    road = straight_road(n_lanes=3, length=140.0 + 15.0 * span)
    vehicles = [
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=20.0, speed=13.0),                                          # SDC
        VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=38.0, speed=14.0, lane_change=LaneChange(2.03, 4.3, 1)),    # cutter
        VehicleSpec(4.9, 2.0, 1.7, lane=1, s0=75.0, speed=13.5),                                          # lead
        VehicleSpec(4.8, 2.0, 1.6, lane=2, s0=30.0, speed=12.0),
        VehicleSpec(8.5, 2.6, 3.4, lane=0, s0=5.0, speed=13.0),
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_cutin_straight", sdc=0, **options)


def scene_cutin_hdv_target(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Straight three-lane road (heading 0.6 rad, staggered lane cuts); track 1 moves from lane 2 to lane 1
    ahead of the non-SDC track 0 while the SDC (track 3) drives in lane 0. Truth: one lane change to the
    left, lag = track 0 (not the SDC), lead = track 2."""
    span = (T - 1) * DT
    road = straight_road(n_lanes=3, length=150.0 + 15.0 * span, heading=0.6, n_segments=3, stagger=7.5)
    vehicles = [
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=25.0, speed=12.5),                                          # lag
        VehicleSpec(4.7, 1.9, 1.5, lane=2, s0=44.0, speed=13.5, lane_change=LaneChange(1.57, 3.9, 1)),    # cutter
        VehicleSpec(5.0, 2.1, 1.8, lane=1, s0=80.0, speed=13.0),                                          # lead
        VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=30.0, speed=13.0),                                          # SDC
        VehicleSpec(8.5, 2.6, 3.4, lane=2, s0=10.0, speed=12.0),
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_cutin_hdv_target", sdc=3, **options)


def scene_cutin_curve(T: int = 91, turn: str = "left", **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Three-lane curve (lane 0 radius 150 m); track 2 moves from lane 2 to lane 1 ahead of the SDC (track 1),
    behind track 0. Truth: one lane change to the left, lag = SDC, lead = track 0."""
    span = (T - 1) * DT
    road = curved_road(radius=150.0, arc_length=130.0 + 14.0 * span, turn=turn, n_lanes=3, heading=-0.4)
    vehicles = [
        VehicleSpec(4.9, 2.0, 1.7, lane=1, s0=78.0, speed=12.0),                                          # lead
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=18.0, speed=12.0),                                          # SDC
        VehicleSpec(4.6, 1.9, 1.5, lane=2, s0=42.0, speed=12.6, lane_change=LaneChange(1.83, 4.4, 1)),    # cutter
        VehicleSpec(4.8, 2.0, 1.6, lane=0, s0=30.0, speed=12.5),
    ]
    return build_scenario(road, vehicles, T=T, scenario_id=f"synth_cutin_curve_{turn}", sdc=1, **options)


def scene_target_changes_lane(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """The would-be cut-in target changes lane itself: the SDC (track 2) moves from lane 0 to lane 1 and ends
    up behind track 0, which keeps lane 1 throughout. A detector that looks only at relative motion sees
    track 0 "cutting in" ahead of the SDC. Truth: one lane change, made by the SDC (is_sdc), lead = track 0,
    lag = track 1; track 0 makes none."""
    span = (T - 1) * DT
    road = straight_road(n_lanes=3, length=140.0 + 14.0 * span, heading=-2.2)
    vehicles = [
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=52.0, speed=12.4),                                          # keeps lane
        VehicleSpec(4.7, 1.9, 1.5, lane=1, s0=4.0, speed=12.0),
        VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=26.0, speed=12.0, lane_change=LaneChange(2.21, 4.1, 1)),    # SDC
        VehicleSpec(5.0, 2.1, 1.8, lane=2, s0=40.0, speed=11.0),
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_target_changes_lane", sdc=2, **options)


def scene_intervening_vehicle(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Track 0 moves from lane 2 to lane 1; behind it in lane 1 drive track 1 and, farther back, the SDC
    (track 3). Truth: lag = track 1 (the intervening vehicle), NOT the SDC; lead = track 2."""
    span = (T - 1) * DT
    road = straight_road(n_lanes=3, length=150.0 + 15.0 * span, heading=1.9)
    vehicles = [
        VehicleSpec(4.6, 1.9, 1.5, lane=2, s0=58.0, speed=13.4, lane_change=LaneChange(1.27, 4.6, 1)),    # cutter
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=34.0, speed=13.0),                                          # intervening
        VehicleSpec(5.0, 2.1, 1.8, lane=1, s0=96.0, speed=13.2),                                          # lead
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=6.0, speed=13.0),                                           # SDC
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_intervening_vehicle", sdc=3, **options)


def scene_merge(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """On-ramp from the right; track 1 leaves the ramp (lane 1) and joins the through lane ahead of the SDC
    (track 0), behind track 2. Track 3 follows on the ramp and reaches the merge point only after 9 s (so
    only for T = 199), behind the SDC. Truth: NO lane change; `merges` lists track 1 (lag = SDC, lead =
    track 2) and, for T = 199, track 3 (lead = SDC)."""
    span = (T - 1) * DT
    road = merge_road(ramp_length=50.0, taper_length=60.0, downstream_length=40.0 + 14.0 * span, heading=0.9)
    vehicles = [
        VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=12.0, speed=12.0),      # SDC, through lane
        VehicleSpec(4.6, 1.9, 1.5, lane=1, s0=30.0, speed=12.6),      # merges ahead of the SDC
        VehicleSpec(4.9, 2.0, 1.7, lane=0, s0=70.0, speed=12.5),      # through lead
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=5.0, speed=10.5),       # second ramp vehicle
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_merge", sdc=0, **options)


def scene_junction_turn(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Intersection with a left turn; track 0 turns left out of the approach lane it shares with the SDC
    (track 1) and tracks 2 and 3, which drive straight through. Truth: no lane change, no merge."""
    span = (T - 1) * DT
    road = junction(approach_length=90.0, junction_length=30.0, turn_radius=15.0, exit_length=40.0 + 9.0 * span,
                    turn="left", heading=1.75)
    vehicles = [
        VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=61.0, speed=7.0),       # turns left
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=12.0, speed=8.0),       # SDC, through
        VehicleSpec(4.9, 2.0, 1.7, lane=1, s0=98.0, speed=8.5),       # through, already inside the junction
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=38.0, speed=8.0),       # through, between the SDC and the turner
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_junction_turn", sdc=1, **options)


def scene_overpass(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Two two-lane roads crossing at right angles, 6 m apart in height. On the lower road track 0 moves from
    lane 0 to lane 1 ahead of the SDC (track 1). At t_cross track 3, on the upper road (lane 2), is exactly
    above the centreline of the lower lane 1, between the cutter and the SDC. Truth: one lane change, lag =
    SDC and lead = track 2; a search that ignores z would return track 3 as the lag."""
    span = (T - 1) * DT
    length = 200.0 + 14.0 * span
    road = overpass(n_lanes=2, length=length, heading=0.3)
    lc = LaneChange(2.4, 4.1, 1)
    t_cross = lc.t_start + 0.5 * lc.duration
    mid = 0.5 * length  # lower lane 1 passes under the centreline of upper lane 2 at s = mid, where the upper
    #                     lane is at s = mid - lane_width
    vehicles = [
        VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=mid + 9.0 - 13.0 * t_cross, speed=13.0, lane_change=lc),    # cutter
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=mid - 14.0 - 12.5 * t_cross, speed=12.5),                   # SDC
        VehicleSpec(4.9, 2.0, 1.7, lane=1, s0=mid - 14.0, speed=12.0),                                    # lead
        VehicleSpec(4.8, 2.0, 1.6, lane=2, s0=mid - road.lane_width - 11.0 * t_cross, speed=11.0),        # above
        VehicleSpec(5.0, 2.1, 1.8, lane=3, s0=30.0, speed=10.0),
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_overpass", sdc=1, **options)


def scene_no_lane_change(T: int = 91, **options) -> tuple[scenario_pb2.Scenario, dict]:
    """Straight three-lane road, nobody changes lane: track 1 overtakes in lane 0, the SDC (track 2) slows
    down behind track 0, tracks 3 and 4 brake to a standstill in lane 2. Truth: no lane change."""
    span = (T - 1) * DT
    road = straight_road(n_lanes=3, length=120.0 + 16.0 * span, heading=2.7)
    vehicles = [
        VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=40.0, speed=12.0),
        VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=10.0, speed=15.5),
        VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=12.0, speed=12.0, accel=-0.4),     # SDC
        VehicleSpec(4.9, 2.0, 1.7, lane=2, s0=60.0, speed=9.0, accel=-1.5),      # stops at t = 6.0 s
        VehicleSpec(5.0, 2.1, 1.8, lane=2, s0=20.0, speed=9.0, accel=-1.2),      # stops at t = 7.5 s
    ]
    return build_scenario(road, vehicles, T=T, scenario_id="synth_no_lane_change", sdc=2, **options)


SCENES: tuple[Callable[..., tuple[scenario_pb2.Scenario, dict]], ...] = (
    scene_cutin_straight, scene_cutin_hdv_target, scene_cutin_curve, scene_target_changes_lane,
    scene_intervening_vehicle, scene_merge, scene_junction_turn, scene_overpass, scene_no_lane_change,
)


def scene_all(T: int = 91, **options) -> list[tuple[scenario_pb2.Scenario, dict]]:
    """All ready-made scenes, in the order of SCENES."""
    return [scene(T=T, **options) for scene in SCENES]


def write_synthetic_shard(path: str | os.PathLike[str], scenes: Iterable) -> int:
    """Write scenarios to a TFRecord file, one serialized Scenario per record; returns the number written.

    scenes: Scenario protos or (Scenario, truth) pairs as returned by the scene functions. Record index r of
    the file is the r-th scene. Refuses to write inside the code repository.
    """
    from womdcut import paths
    from womdcut.tfrecord import write_records  # imported lazily: synth must work without the TFRecord module

    paths.assert_not_in_repo(path)
    protos = (s if isinstance(s, scenario_pb2.Scenario) else s[0] for s in scenes)
    return write_records(path, (p.SerializeToString() for p in protos))
