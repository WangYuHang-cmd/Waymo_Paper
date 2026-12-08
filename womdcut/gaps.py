"""Followers, leaders and gaps of a lane change.

Roles. C is the lane-changing vehicle (the cutter). In the target lane, F is the nearest vehicle behind C (the
follower, or lag vehicle) and L the nearest vehicle ahead (the leader), both identified at t_x, the instant C's
box centre crosses the line. "In the target lane" means: associated (womdcut.laneassoc, offline) with the lane
that C's projection lies on, or with a lane up to MAX_HOPS successor / predecessor links away from it, within
MAX_DIST metres along the lanes. Positions along the lanes are arc lengths of box centres.

Path distance. The reference point is C's projection on the target-lane corridor. A vehicle on lane X at arc
length s_V is behind it by  up[X] - s_V  when X is the reference lane or one of its ancestors (up[X] = arc
length from the start of X to the reference point along the lanes), and ahead of it by  down[X] + s_V  when X
is the reference lane or a descendant. Where lanes merge or split, the shortest such distance is used.

Gap definitions for a pair (rear vehicle R, front vehicle Q), all in metres:
    gap_path     bumper to bumper along the lanes: centre path distance minus the half extents of the two
                 boxes projected on the lane direction, (length / 2) |cos dpsi| + (width / 2) |sin dpsi|, dpsi =
                 vehicle heading minus lane heading at its position. The main definition.
    gap_center   centre path distance minus half the two box lengths (ignores the yaw of the boxes)
    gap_frame    straight-line version used by map-free detectors: offset of Q's centre from R's centre along
                 R's heading, minus half the two box lengths
    dist_center  Euclidean distance of the two box centres
    dist_box     smallest distance between the two boxes (0 when they overlap)
A path gap is negative when the boxes overlap along the lane, which happens before t_x while C is still beside
the follower. Derived quantities for the pair: v_rear, v_front (speed components along the lane, m/s),
closing = v_rear - v_front (m/s, positive when the gap shrinks), thw = gap_path / v_rear (s, time headway of the
rear vehicle; NaN below V_MIN), inv_ttc = closing / gap_path (1/s, signed; NaN unless gap_path > 0) and
drac = closing^2 / (2 gap_path) (m/s^2; 0 when not closing).

Times between two steps are handled by evaluating both steps and interpolating linearly.
"""
from __future__ import annotations

import numpy as np

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.scenario import ScenarioArrays, wrap_angle

MAX_HOPS = 4        # lane links followed up- and downstream of the reference lane
MAX_DIST = 150.0    # m, vehicles farther than this along the lanes are not considered
V_MIN = 0.5         # m/s, below this no time headway is given
PAIR_KEYS = ("gap_path", "gap_center", "gap_frame", "dist_center", "dist_box", "v_rear", "v_front", "closing",
             "thw", "inv_ttc", "drac")


def reach(g: lg.LaneGraph, lane: int, s: float, max_dist: float = MAX_DIST,
          max_hops: int = MAX_HOPS) -> tuple[dict[int, float], dict[int, float]]:
    """(up, down) offsets of the lanes around the point at arc length s of `lane` (see the module docstring)."""
    up = {lane: float(s)}
    frontier = [lane]
    for _ in range(max_hops):
        nxt = []
        for x in frontier:
            if up[x] > max_dist:
                continue
            for p in g.pred[x]:
                p = int(p)
                val = up[x] + float(g.length[p])
                if val < up.get(p, np.inf):
                    up[p] = val
                    nxt.append(p)
        frontier = nxt
    down = {lane: -float(s)}
    frontier = [lane]
    for _ in range(max_hops):
        nxt = []
        for x in frontier:
            start_next = down[x] + float(g.length[x])
            if start_next > max_dist:
                continue
            for q in g.succ[x]:
                q = int(q)
                if start_next < down.get(q, np.inf):
                    down[q] = start_next
                    nxt.append(q)
        frontier = nxt
    return up, down


def corridor_reference(a: la.LaneAssoc, track: int, lanes: set[int], n_steps: int) -> dict[str, np.ndarray]:
    """Projection of a track on the corridor `lanes` at every step: lane (-1 where none), s, d, heading.
    Per step the candidate with the least overshoot past a lane end, then the least |d|."""
    rows = np.flatnonzero((a.cand_track == track) & np.isin(a.cand.lane, list(lanes)))
    out = {"lane": np.full(n_steps, -1, dtype=np.int64), "s": np.full(n_steps, np.nan),
           "d": np.full(n_steps, np.nan), "heading": np.full(n_steps, np.nan)}
    if rows.size:
        key = a.cand.over[rows] * 10.0 + np.abs(a.cand.d[rows])
        rows = rows[np.lexsort((key, a.cand_step[rows]))]
        steps = a.cand_step[rows]
        first = np.ones(rows.size, dtype=bool)
        first[1:] = steps[1:] != steps[:-1]
        r, u = rows[first], steps[first]
        out["lane"][u], out["s"][u], out["d"][u], out["heading"][u] = a.cand.lane[r], a.cand.s[r], a.cand.d[r], \
            a.cand.heading[r]
    return out


def box_corners(xy: np.ndarray, heading: float, length: float, width: float) -> np.ndarray:
    """Corners [4, 2] of a box, counter-clockwise from the front left."""
    c, s = np.cos(heading), np.sin(heading)
    lx = 0.5 * length * np.array([1.0, -1.0, -1.0, 1.0])
    ly = 0.5 * width * np.array([1.0, 1.0, -1.0, -1.0])
    return np.stack([xy[0] + c * lx - s * ly, xy[1] + s * lx + c * ly], axis=-1)


def box_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Smallest distance between two convex quadrilaterals given by their corners [4, 2]; 0 if they overlap."""
    for poly in (p, q):                                  # separating-axis test
        edges = np.roll(poly, -1, axis=0) - poly
        normals = np.stack([-edges[:, 1], edges[:, 0]], axis=-1)
        a, b = p @ normals.T, q @ normals.T
        if ((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))).any():
            break
    else:
        return 0.0
    best = np.inf
    for pts, poly in ((p, q), (q, p)):
        a0 = poly
        ab = np.roll(poly, -1, axis=0) - poly
        w = pts[:, None, :] - a0[None, :, :]
        u = np.clip((w * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
        foot = a0[None, :, :] + u[..., None] * ab[None, :, :]
        best = min(best, float(np.hypot(*(pts[:, None, :] - foot).transpose(2, 0, 1)).min()))
    return best


class EventGeometry:
    """Positions of the vehicles of one scenario relative to the target-lane corridor of one lane change."""

    def __init__(self, s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, cutter: int,
                 lane_to: int):
        self.s, self.g, self.k, self.a, self.cutter = s, g, k, a, int(cutter)
        self.t = s.timestamps.astype(np.float64)
        self.n_steps = self.t.shape[0]
        self.ref = corridor_reference(a, self.cutter, lc.corridor(g, lane_to), self.n_steps)
        self._reach: dict[int, tuple[dict, dict]] = {}

    def _offsets(self, u: int) -> tuple[dict, dict] | None:
        if self.ref["lane"][u] < 0:
            return None
        if u not in self._reach:
            self._reach[u] = reach(self.g, int(self.ref["lane"][u]), float(self.ref["s"][u]))
        return self._reach[u]

    def signed_distance(self, j: int, u: int) -> float:
        """Path distance (m) from vehicle j to the cutter's reference point at step u: positive when j is behind
        it, negative when ahead; NaN when j is not on the corridor (or either is not estimated)."""
        off = self._offsets(u)
        lane = int(self.a.lane[j, u])
        if off is None or lane < 0:
            return float("nan")
        up, down = off
        sv = float(self.a.s[j, u])
        behind = up[lane] - sv if lane in up else np.nan
        ahead = down[lane] + sv if lane in down else np.nan
        if np.isfinite(behind) and behind >= 0.0 and (not np.isfinite(ahead) or ahead < 0.0 or behind <= ahead):
            return float(behind)
        if np.isfinite(ahead) and ahead >= 0.0:
            return float(-ahead)
        return float("nan")

    def neighbours(self, u: int) -> tuple[int, int]:
        """Track indices (lag, lead) of the nearest vehicles behind and ahead of the cutter's reference point at
        step u; -1 where there is none within MAX_DIST."""
        off = self._offsets(u)
        if off is None:
            return -1, -1
        lag = lead = -1
        d_lag = d_lead = MAX_DIST
        ok = self.s.is_vehicle & self.k.ok[:, u] & (self.a.lane[:, u] >= 0)
        for j in np.flatnonzero(ok):
            if j == self.cutter:
                continue
            d = self.signed_distance(int(j), u)
            if not np.isfinite(d):
                continue
            if d > 0.0 and d < d_lag:
                lag, d_lag = int(j), d
            elif d < 0.0 and -d < d_lead:
                lead, d_lead = int(j), -d
        return lag, lead

    def _half_extent(self, j: int, u: int, lane_heading: float) -> float:
        dpsi = wrap_angle(self.k.heading[j, u] - lane_heading)
        return 0.5 * self.k.length[j] * abs(np.cos(dpsi)) + 0.5 * self.k.width[j] * abs(np.sin(dpsi))

    def pair_at_step(self, other: int, u: int, other_is_rear: bool) -> dict[str, float]:
        """Gaps and speeds between the cutter and vehicle `other` at step u (keys PAIR_KEYS; NaN if undefined).
        other_is_rear=True: `other` is the follower (rear) and the cutter the front vehicle; False: the cutter
        is the rear vehicle and `other` the leader."""
        nan = float("nan")
        out = dict.fromkeys(PAIR_KEYS, nan)
        k, c = self.k, self.cutter
        if other < 0 or not (k.ok[other, u] and k.ok[c, u]):
            return out
        rear, front = (other, c) if other_is_rear else (c, other)
        p_r, p_f = k.pos[rear, u], k.pos[front, u]
        out["dist_center"] = float(np.hypot(*(p_f - p_r)))
        out["dist_box"] = box_distance(box_corners(p_r, k.heading[rear, u], k.length[rear], k.width[rear]),
                                       box_corners(p_f, k.heading[front, u], k.length[front], k.width[front]))
        h_r = k.heading[rear, u]
        along = float((p_f - p_r) @ np.array([np.cos(h_r), np.sin(h_r)]))
        out["gap_frame"] = along - 0.5 * (k.length[rear] + k.length[front])
        d = self.signed_distance(other, u)
        if not np.isfinite(d):
            return out
        centre = d if other_is_rear else -d                 # distance of the front centre ahead of the rear centre
        h_c, h_o = float(self.ref["heading"][u]), float(self.a.lane_heading[other, u])
        e_c, e_o = self._half_extent(c, u, h_c), self._half_extent(other, u, h_o)
        gap = centre - e_c - e_o
        v_c = float(k.vel[c, u] @ np.array([np.cos(h_c), np.sin(h_c)]))
        v_o = float(k.vel[other, u] @ np.array([np.cos(h_o), np.sin(h_o)]))
        v_rear, v_front = (v_o, v_c) if other_is_rear else (v_c, v_o)
        closing = v_rear - v_front
        out.update(gap_path=gap, gap_center=centre - 0.5 * (k.length[c] + k.length[other]), v_rear=v_rear,
                   v_front=v_front, closing=closing)
        if v_rear >= V_MIN:
            out["thw"] = gap / v_rear
        if gap > 0.0:
            out["inv_ttc"] = closing / gap
            out["drac"] = closing * closing / (2.0 * gap) if closing > 0.0 else 0.0
        return out

    def pair_at_time(self, other: int, time: float, other_is_rear: bool) -> dict[str, float]:
        """pair_at_step interpolated linearly between the two steps around `time` (the nearer one alone when the
        other is undefined; NaN outside the scenario)."""
        if not np.isfinite(time) or time < self.t[0] - 1e-9 or time > self.t[-1] + 1e-9:
            return dict.fromkeys(PAIR_KEYS, float("nan"))
        u1 = int(np.clip(np.searchsorted(self.t, time), 1, self.n_steps - 1))
        u0 = u1 - 1
        w = float(np.clip((time - self.t[u0]) / max(self.t[u1] - self.t[u0], 1e-9), 0.0, 1.0))
        a0, a1 = self.pair_at_step(other, u0, other_is_rear), self.pair_at_step(other, u1, other_is_rear)
        out = {}
        for key in PAIR_KEYS:
            x0, x1 = a0[key], a1[key]
            if np.isfinite(x0) and np.isfinite(x1):
                out[key] = (1.0 - w) * x0 + w * x1
            else:
                out[key] = x1 if (np.isfinite(x1) and w >= 0.5) else (x0 if (np.isfinite(x0) and w < 0.5) else float("nan"))
        return out

    def nearest_step(self, time: float) -> int:
        """Step nearest to `time` at which the cutter has a reference point (searching up to 3 steps away), or -1."""
        if not np.isfinite(time):
            return -1
        u = int(np.argmin(np.abs(self.t - time)))
        for du in (0, 1, -1, 2, -2, 3, -3):
            if 0 <= u + du < self.n_steps and self.ref["lane"][u + du] >= 0 and self.k.ok[self.cutter, u + du]:
                return u + du
        return -1


def measure(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, ev: dict,
            anchors: tuple[str, ...] = ("t_on", "t_touch", "t_x", "t_full")) -> dict:
    """Followers, leaders and gaps of the lane change `ev` (a dict of womdcut.lanechange.detect).

    F and L are identified at t_x and kept for every anchor; `lag_*_<anchor>` and `lead_*_<anchor>` hold the
    PAIR_KEYS quantities of (F, C) and (C, L) at the anchor times (suffixes on, touch, x, full). Also returned:
    lag_track, lag_id, lag_is_sdc, lead_track, lead_id, lead_is_sdc (track -1 / id -1 when there is none),
    lag_id_on and lead_id_on (the nearest vehicles identified at t_on instead), and the cutter's own speed
    along the target lane at each anchor (`cutter_v_<anchor>`).
    """
    geo = EventGeometry(s, g, k, a, ev["track_index"], ev["lane_to_index"])
    out: dict = {}
    u_x = geo.nearest_step(ev["t_x"])
    lag, lead = geo.neighbours(u_x) if u_x >= 0 else (-1, -1)
    sdc = s.sdc_track_index
    for role, j in (("lag", lag), ("lead", lead)):
        out[f"{role}_track"] = j
        out[f"{role}_id"] = int(s.object_id[j]) if j >= 0 else -1
        out[f"{role}_is_sdc"] = bool(j >= 0 and j == sdc)
    u_on = geo.nearest_step(ev["t_on"])
    lag_on, lead_on = geo.neighbours(u_on) if u_on >= 0 else (-1, -1)
    out["lag_id_on"] = int(s.object_id[lag_on]) if lag_on >= 0 else -1
    out["lead_id_on"] = int(s.object_id[lead_on]) if lead_on >= 0 else -1
    for name in anchors:
        suffix = name[2:]
        time = ev[name]
        for role, j, rear in (("lag", lag, True), ("lead", lead, False)):
            pair = geo.pair_at_time(j, time, rear) if j >= 0 else dict.fromkeys(PAIR_KEYS, float("nan"))
            for key, val in pair.items():
                out[f"{role}_{key}_{suffix}"] = float(val)
        u = geo.nearest_step(time)
        if u >= 0:
            h = float(geo.ref["heading"][u])
            out[f"cutter_v_{suffix}"] = float(k.vel[geo.cutter, u] @ np.array([np.cos(h), np.sin(h)]))
        else:
            out[f"cutter_v_{suffix}"] = float("nan")
    return out
