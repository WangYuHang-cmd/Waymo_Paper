"""Lane graph of one scenario: drivable lanes, their geometry and topology, and the projection of positions
onto them.

Lanes. Every LANE feature of type UNDEFINED, FREEWAY or SURFACE_STREET with at least two points; bike lanes
are left out. Lane index l (0..L-1) is the position in `LaneGraph.feat`, which holds feature INDICES into
MapArrays; `LaneGraph.lane_id` holds the feature ids. Polylines are kept as given (about 0.5 m spacing).

Geometry, per lane point (rows `pt_start[l] : pt_start[l] + n_pts[l]` of the point arrays): xy and z (relative
to the scenario origin), arc length `s` from the lane's first point, and the unit tangent of the segment that
starts there (the last point repeats the previous tangent).

Topology. `succ[l]` / `pred[l]`: lane indices from exit_lanes / entry_lanes (links to features that are not
drivable lanes are dropped). Lateral neighbours from the LaneNeighbor rows (same direction only), rows `nb_*`:
lane, side, neighbour lane, and the inclusive polyline index range on both lanes. `rel[a, b]` (int8 [L, L])
classifies lane b as seen from lane a, for the lane-association model:
    REL_SAME      b == a
    REL_NEXT      b is a successor of a
    REL_NEXT2     b is a successor of a successor of a
    REL_NB        b is a lateral neighbour of a (either side, anywhere along a)
    REL_NB_NEXT   b is a neighbour of a successor or predecessor of a, or a successor or predecessor of a
                  neighbour of a (a lane change across a lane joint)
    REL_PREV      b is a predecessor of a
    REL_OTHER     anything else
The first applicable code in this order wins.

Projection. `project(xy, z)` returns, for each query point, every lane whose centreline passes within
SEARCH_RADIUS: the foot point's arc length s, the signed lateral offset d (m, positive to the LEFT of the lane
direction), the lane heading at the foot point, the height difference (query z minus lane z) and whether the
foot point was clamped to the first or last point of the lane (`beyond` -1 / +1, else 0). Candidates come from
a KD-tree over points sampled every COARSE_STRIDE lane points; the foot point is then found exactly on the
original segments around the nearest sampled point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from womdcut.scenario import KIND_LANE, LANE_BIKE, SIDE_LEFT, MapArrays

DRIVABLE_TYPES = (0, 1, 2)      # LaneCenter.LaneType UNDEFINED, FREEWAY, SURFACE_STREET
SEARCH_RADIUS = 6.0             # m, lanes farther than this from a point are not candidates
COARSE_STRIDE = 4               # KD-tree over every 4th lane point (about 2 m) plus the last point of each lane
K_NEAREST = 96                  # sampled points returned per query (covers about 15 lanes within the radius)

REL_SAME, REL_NEXT, REL_NEXT2, REL_NB, REL_NB_NEXT, REL_PREV, REL_OTHER = 0, 1, 2, 3, 4, 5, 6


@dataclass
class Candidates:
    """Lanes near a set of query points: one row per (query, lane) pair, sorted by query then lane."""

    q: np.ndarray          # int64 [M]   query index
    lane: np.ndarray       # int32 [M]   lane index
    s: np.ndarray          # float64 [M] arc length of the foot point along the lane, m
    d: np.ndarray          # float64 [M] signed lateral offset, m, positive to the left of the lane direction
    heading: np.ndarray    # float64 [M] lane tangent at the foot point, rad
    dz: np.ndarray         # float64 [M] query z minus lane z at the foot point (NaN without query z)
    beyond: np.ndarray     # int8 [M]    -1 / +1 when the foot point is clamped to the lane's first / last point
    over: np.ndarray       # float64 [M] m, distance before the first / past the last point along the lane (0 inside)
    seg: np.ndarray        # int64 [M]   global row of the segment's first point in the lane point arrays


@dataclass
class LaneGraph:
    feat: np.ndarray            # int32 [L]  feature index in MapArrays
    lane_id: np.ndarray         # int64 [L]  feature id
    lane_type: np.ndarray       # uint8 [L]
    speed_limit_mph: np.ndarray  # float32 [L]
    interpolating: np.ndarray   # bool [L]
    pt_start: np.ndarray        # int64 [L]
    n_pts: np.ndarray           # int64 [L]
    length: np.ndarray          # float64 [L]  m
    xy: np.ndarray              # float64 [P, 2]
    z: np.ndarray               # float64 [P]
    s: np.ndarray               # float64 [P]  arc length from the lane's first point
    tangent: np.ndarray         # float64 [P, 2]  unit tangent of the segment starting at the point
    lane_of_pt: np.ndarray      # int32 [P]
    succ: list                  # list[np.ndarray] lane indices
    pred: list
    nb_lane: np.ndarray         # int32 [K]  lane owning the neighbour entry
    nb_side: np.ndarray         # uint8 [K]  SIDE_LEFT / SIDE_RIGHT
    nb_other: np.ndarray        # int32 [K]  neighbour lane
    nb_self_start: np.ndarray   # int32 [K]  inclusive polyline index range on the owning lane
    nb_self_end: np.ndarray
    nb_other_start: np.ndarray  # int32 [K]  inclusive range on the neighbour lane
    nb_other_end: np.ndarray
    nb_src: np.ndarray          # int32 [K]  row in MapArrays.nb_* (for boundary segments)
    rel: np.ndarray             # int8 [L, L]
    tree: cKDTree | None
    tree_pt: np.ndarray         # int64 [C]  lane point row of each KD-tree point
    tree_margin: float          # m, half the largest arc length between consecutive sampled points of a lane

    @property
    def n_lanes(self) -> int:
        return int(self.feat.shape[0])

    def lane_index(self, feature_id: int) -> int:
        """Lane index of a feature id, or -1."""
        hit = np.flatnonzero(self.lane_id == feature_id)
        return int(hit[0]) if hit.size else -1

    def neighbours(self, lane: int, side: int | None = None) -> np.ndarray:
        """Rows of the nb_* arrays owned by `lane` (optionally on one side)."""
        m = self.nb_lane == lane
        if side is not None:
            m &= self.nb_side == side
        return np.flatnonzero(m)

    def point_at(self, lane: int, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Position [.., 2] and heading [..] on `lane` at arc length s (clamped to the lane)."""
        a, n = int(self.pt_start[lane]), int(self.n_pts[lane])
        ss = self.s[a:a + n]
        s = np.clip(np.asarray(s, dtype=np.float64), 0.0, ss[-1])
        j = np.clip(np.searchsorted(ss, s, side="right") - 1, 0, n - 2)
        u = (s - ss[j]) / np.maximum(ss[j + 1] - ss[j], 1e-9)
        p = self.xy[a + j] + u[..., None] * (self.xy[a + j + 1] - self.xy[a + j])
        t = self.tangent[a + j]
        return p, np.arctan2(t[..., 1], t[..., 0])

    # ---- projection ----------------------------------------------------------------------------
    def project(self, xy: np.ndarray, z: np.ndarray | None = None, radius: float = SEARCH_RADIUS,
                k: int = K_NEAREST) -> Candidates:
        """Candidate lanes of every query point (see the module docstring). xy [Q, 2], z [Q] or None."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        n_q = xy.shape[0]
        if self.tree is None or n_q == 0:
            e = np.zeros(0)
            return Candidates(np.zeros(0, np.int64), np.zeros(0, np.int32), e, e, e, e, np.zeros(0, np.int8), e,
                              np.zeros(0, np.int64))
        n_tree = int(self.tree_pt.shape[0])
        k = min(k, n_tree)
        bound = radius + self.tree_margin + 1e-6
        dist, idx = self.tree.query(xy, k=k, distance_upper_bound=bound)
        dist, idx = dist.reshape(n_q, -1), idx.reshape(n_q, -1)
        hit = idx < n_tree
        qi = np.broadcast_to(np.arange(n_q)[:, None], idx.shape)[hit]
        ii, dd = idx[hit], dist[hit]
        full = hit.all(axis=1)
        if full.any() and k < n_tree:              # a crowded junction (0.05% of real states): look further
            more = np.flatnonzero(full)
            d2, i2 = self.tree.query(xy[more], k=min(n_tree, 8 * k), distance_upper_bound=bound)
            d2, i2 = d2.reshape(more.size, -1), i2.reshape(more.size, -1)
            h2 = i2 < n_tree
            keep = ~full[qi]
            qi = np.concatenate([qi[keep], np.broadcast_to(more[:, None], i2.shape)[h2]])
            ii = np.concatenate([ii[keep], i2[h2]])
            dd = np.concatenate([dd[keep], d2[h2]])
        row = self.tree_pt[ii]
        lane = self.lane_of_pt[row]
        order = np.lexsort((dd, lane, qi))                        # nearest sampled point per (query, lane) first
        qi, row, lane = qi[order], row[order], lane[order]
        first = np.ones(qi.shape[0], dtype=bool)
        first[1:] = (qi[1:] != qi[:-1]) | (lane[1:] != lane[:-1])
        qi, row, lane = qi[first], row[first], lane[first]

        # exact foot point on the original segments around the sampled point
        a = self.pt_start[lane]
        last_seg = a + self.n_pts[lane] - 2
        span = COARSE_STRIDE + 1
        segs = np.clip(row[:, None] + np.arange(-span, span)[None, :], a[:, None], last_seg[:, None])   # [M, S]
        p0, p1 = self.xy[segs], self.xy[segs + 1]
        v = p1 - p0
        vv = np.maximum((v * v).sum(-1), 1e-12)
        w = xy[qi][:, None, :] - p0
        u_raw = (w * v).sum(-1) / vv
        u = np.clip(u_raw, 0.0, 1.0)
        foot = p0 + u[..., None] * v
        dd = np.hypot(*(xy[qi][:, None, :] - foot).transpose(2, 0, 1))
        best = np.argmin(dd, axis=1)
        m_idx = np.arange(qi.shape[0])
        seg = segs[m_idx, best]
        ub, uraw = u[m_idx, best], u_raw[m_idx, best]
        keep = dd[m_idx, best] <= radius
        seg, ub, uraw, qi, lane = seg[keep], ub[keep], uraw[keep], qi[keep], lane[keep]
        vb = self.xy[seg + 1] - self.xy[seg]
        seg_len = np.hypot(vb[:, 0], vb[:, 1])
        tan = vb / np.maximum(seg_len, 1e-12)[:, None]
        foot = self.xy[seg] + ub[:, None] * vb
        rel = xy[qi] - foot
        d = tan[:, 0] * rel[:, 1] - tan[:, 1] * rel[:, 0]
        # a point beside the polyline but off its end has its foot at an end point: d is then the distance to it
        beyond = np.zeros(seg.shape[0], dtype=np.int8)
        over = np.zeros(seg.shape[0])
        a = self.pt_start[lane]
        before = (seg == a) & (uraw < 0.0)
        after = (seg == a + self.n_pts[lane] - 2) & (uraw > 1.0)
        beyond[before], beyond[after] = -1, 1
        over[before] = -uraw[before] * seg_len[before]
        over[after] = (uraw[after] - 1.0) * seg_len[after]
        s = self.s[seg] + ub * seg_len
        zl = self.z[seg] + ub * (self.z[seg + 1] - self.z[seg])
        dz = (np.asarray(z, dtype=np.float64).reshape(-1)[qi] - zl) if z is not None else np.full(seg.shape[0], np.nan)
        return Candidates(q=qi.astype(np.int64), lane=lane.astype(np.int32), s=s, d=d,
                          heading=np.arctan2(tan[:, 1], tan[:, 0]), dz=dz, beyond=beyond, over=over,
                          seg=seg.astype(np.int64))


def build(m: MapArrays) -> LaneGraph:
    """Lane graph of one scenario's map (see the module docstring)."""
    is_lane = (m.kind == KIND_LANE) & np.isin(m.subtype, DRIVABLE_TYPES) & (m.subtype != LANE_BIKE) & (m.n_pts >= 2)
    feat = np.flatnonzero(is_lane).astype(np.int32)
    n_lanes = feat.shape[0]
    lane_of_feat = np.full(m.n_features, -1, dtype=np.int64)
    lane_of_feat[feat] = np.arange(n_lanes)
    id_to_lane = {int(fid): int(lane_of_feat[f]) for f, fid in enumerate(m.feat_id) if lane_of_feat[f] >= 0}

    n_pts = m.n_pts[feat].astype(np.int64)
    pt_start = np.zeros(n_lanes, dtype=np.int64)
    if n_lanes:
        pt_start[1:] = np.cumsum(n_pts)[:-1]
    rows = np.concatenate([np.arange(m.pt_start[f], m.pt_start[f] + m.n_pts[f]) for f in feat]) if n_lanes else \
        np.zeros(0, dtype=np.int64)
    pts = m.points[rows].astype(np.float64)
    xy, z = pts[:, :2], pts[:, 2]
    lane_of_pt = np.repeat(np.arange(n_lanes, dtype=np.int32), n_pts)
    step = np.zeros_like(xy)
    step[:-1] = xy[1:] - xy[:-1]
    last = pt_start + n_pts - 1
    step[last] = 0.0                                           # no segment across two lanes
    seg_len = np.hypot(step[:, 0], step[:, 1])
    s = np.zeros(xy.shape[0])
    for l in range(n_lanes):
        a, b = pt_start[l], last[l]
        s[a + 1:b + 1] = np.cumsum(seg_len[a:b])
    tangent = step / np.maximum(seg_len, 1e-12)[:, None]
    tangent[last] = tangent[np.maximum(last - 1, pt_start)]
    length = s[last] if n_lanes else np.zeros(0)

    def links(ptr: np.ndarray, ids: np.ndarray) -> list:
        out = []
        for f in feat:
            ls = [id_to_lane.get(int(i), -1) for i in ids[ptr[f]:ptr[f + 1]]]
            out.append(np.array(sorted({x for x in ls if x >= 0}), dtype=np.int64))
        return out

    succ = links(m.exit_ptr, m.exit_ids)
    pred = links(m.entry_ptr, m.entry_ids)

    nb_rows = [k for k in range(m.nb_lane.shape[0]) if lane_of_feat[m.nb_lane[k]] >= 0
               and int(m.nb_feat_id[k]) in id_to_lane]
    nb_rows = np.array(nb_rows, dtype=np.int64)
    nb_lane = lane_of_feat[m.nb_lane[nb_rows]].astype(np.int32) if nb_rows.size else np.zeros(0, np.int32)
    nb_other = np.array([id_to_lane[int(m.nb_feat_id[k])] for k in nb_rows], dtype=np.int32)

    rel = _relations(n_lanes, succ, pred, nb_lane, nb_other)

    sample = np.zeros(xy.shape[0], dtype=bool)
    for l in range(n_lanes):
        sample[pt_start[l]:last[l] + 1:COARSE_STRIDE] = True
    sample[last] = True
    tree_pt = np.flatnonzero(sample)
    tree = cKDTree(xy[tree_pt]) if tree_pt.size else None
    same_lane = lane_of_pt[tree_pt[1:]] == lane_of_pt[tree_pt[:-1]]
    gaps = (s[tree_pt[1:]] - s[tree_pt[:-1]])[same_lane]
    tree_margin = 0.5 * float(gaps.max()) if gaps.size else 0.0      # 1.1 m for WOMD's 0.5 m point spacing

    return LaneGraph(
        feat=feat, lane_id=m.feat_id[feat].astype(np.int64), lane_type=m.subtype[feat].astype(np.uint8),
        speed_limit_mph=m.speed_limit_mph[feat], interpolating=m.interpolating[feat].astype(bool),
        pt_start=pt_start, n_pts=n_pts, length=length, xy=xy, z=z, s=s, tangent=tangent, lane_of_pt=lane_of_pt,
        succ=succ, pred=pred, nb_lane=nb_lane, nb_side=m.nb_side[nb_rows].astype(np.uint8), nb_other=nb_other,
        nb_self_start=m.nb_self_start[nb_rows].astype(np.int32), nb_self_end=m.nb_self_end[nb_rows].astype(np.int32),
        nb_other_start=m.nb_nbr_start[nb_rows].astype(np.int32), nb_other_end=m.nb_nbr_end[nb_rows].astype(np.int32),
        nb_src=nb_rows.astype(np.int32), rel=rel, tree=tree, tree_pt=tree_pt, tree_margin=tree_margin)


def _relations(n_lanes: int, succ: list, pred: list, nb_lane: np.ndarray, nb_other: np.ndarray) -> np.ndarray:
    """rel[a, b] (see the module docstring); filled from the weakest code to the strongest."""
    rel = np.full((n_lanes, n_lanes), REL_OTHER, dtype=np.int8)
    if n_lanes == 0:
        return rel
    nbs: list[set] = [set() for _ in range(n_lanes)]
    for a, b in zip(nb_lane.tolist(), nb_other.tolist(), strict=True):
        nbs[a].add(b)
        nbs[b].add(a)                       # 0.4% of entries are not mirrored in WOMD: treat the relation as mutual
    for a in range(n_lanes):
        rel[a, pred[a]] = REL_PREV
        across: set = set()
        for x in list(succ[a]) + list(pred[a]):
            across |= nbs[x]
        for x in nbs[a]:
            across |= set(succ[x].tolist()) | set(pred[x].tolist())
        if across:
            rel[a, np.fromiter(across, dtype=np.int64)] = REL_NB_NEXT
        if nbs[a]:
            rel[a, np.fromiter(nbs[a], dtype=np.int64)] = REL_NB
        two = [succ[x] for x in succ[a]]
        if two:
            rel[a, np.concatenate(two)] = REL_NEXT2
        rel[a, succ[a]] = REL_NEXT
        rel[a, a] = REL_SAME
    return rel


def side_of(g: LaneGraph, a: int, b: int) -> int | None:
    """SIDE_LEFT / SIDE_RIGHT if lane b is a listed neighbour of lane a (either lane's entry), else None."""
    own = np.flatnonzero((g.nb_lane == a) & (g.nb_other == b))
    if own.size:
        return int(g.nb_side[own[0]])
    mirror = np.flatnonzero((g.nb_lane == b) & (g.nb_other == a))
    if mirror.size:
        return 1 - int(g.nb_side[mirror[0]]) if g.nb_side[mirror[0]] in (0, 1) else None
    return None


__all__ = ["Candidates", "LaneGraph", "build", "side_of", "DRIVABLE_TYPES", "SIDE_LEFT", "REL_SAME", "REL_NEXT",
           "REL_NEXT2", "REL_NB", "REL_NB_NEXT", "REL_PREV", "REL_OTHER"]
