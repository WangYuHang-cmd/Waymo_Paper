"""Lane-change events: every switch of the offline lane association to a lateral neighbour, with its timing.

Source. A lane change is a step of the offline lane sequence (womdcut.laneassoc) from lane A to lane B where B
is a lateral neighbour of A, possibly across a lane joint (REL_NB or REL_NB_NEXT). Every such switch is an
event; `valid` marks the ones that meet the criteria below. Merges (a lane that ends in its successor) are not
lane changes: no lane line is crossed.

Geometry. Around the switch, the vehicle is located against the corridor of each lane (the lane, its
successors and predecessors up to two links away): d_A and d_B are its signed lateral offsets (positive to the
left) from the two centrelines. The line between the lanes is taken as their midline, so the distance of the
box centre beyond it, positive on B's side, is
    delta = side * (d_A + d_B) / 2,      side = +1 for a change to the left, -1 to the right
(the midline is used even where a painted boundary exists, because 6.5% of surface-street lanes have none).
The box extends e = (L / 2) |sin(dpsi)| + (W / 2) |cos(dpsi)| across the lane, dpsi = vehicle heading minus
lane heading, L and W the track's median box size; the leading corner is at delta + e, the trailing one at
delta - e. Times are interpolated linearly between steps on the real timestamps:
    t_x         box centre crosses the line (the crossing of delta nearest to the switch)
    t_touch     leading corner reaches the line: last upward crossing of delta + e before t_x
    t_full      trailing corner passes the line: first upward crossing of delta - e after t_x
    t_on        start of the lateral motion: last time before t_x at which the lateral velocity towards B was
                at most V_ON (crossing interpolated)
    t_complete  end of the lateral motion: first time after t_x at which it is at most V_ON again
The lateral velocity is the component of the wide-kernel velocity (Kinematics.vel_wide, whose noise is about a
third of the standard one) across the direction of the lane the vehicle is associated with at that step (A's
chain before the switch, B's after it). All times are searched inside the vehicle's stay in A's corridor
before the switch and in B's after it, so another lane change or a turn cannot leak in. On the synthetic lane
changes (3.7 m in about
4 s) t_on is 0.05-0.2 s after the true start and t_complete 0.05-0.2 s before the true end; see the tests. A
time that cannot be found inside the track (or within SEARCH_S of t_x) is NaN and
its `*_censored` flag is set: the vehicle was already moving sideways when its track began, or still was when
it ended.

Kinds of events. `came_from` tells what preceded the vehicle's stay in A's corridor: "lane" (another lane),
"off" (no lane: a driveway, a parking lot, an unmapped junction path) or "none" (the track starts there).
On real data a third of the switches are vehicles that enter the road and sweep across the first lane into
the second with a lateral speed of 2-3 m/s: their onset is censored (`t_on_censored`), because they never
drove along lane A. An established lane change is one whose onset was observed.

Criteria for `valid`: t_x found; at least DWELL_S seconds in A's corridor right before the switch and in B's
corridor right after it; lateral displacement between t_on and t_complete (or the ends of those stays, when a
time is censored) of at least MIN_SHIFT; not reversing at t_x.
"""
from __future__ import annotations

import numpy as np

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut.scenario import SIDE_LEFT, ScenarioArrays, wrap_angle

V_ON = 0.15        # m/s, lateral velocity below which the vehicle is not moving sideways
SEARCH_S = 8.0     # s, how far from t_x onset and completion are searched
DWELL_S = 1.0      # s, minimum time in each lane before and after the switch
MIN_SHIFT = 2.0    # m, minimum lateral displacement of a valid lane change
LANE_END_S = 200.0  # m, how far ahead the end of the origin lane is looked for


def corridor(g: lg.LaneGraph, lane: int, hops: int = 2) -> set[int]:
    """The lane with its successors and predecessors up to `hops` links away."""
    out, front, back = {lane}, {lane}, {lane}
    for _ in range(hops):
        front = {int(x) for f in front for x in g.succ[f]} - out
        out |= front
        back = {int(x) for b in back for x in g.pred[b]} - out
        out |= back
    return out


def distance_to_lane_end(g: lg.LaneGraph, lane: int, s: float, limit: float = LANE_END_S) -> float:
    """Distance (m) from arc length s on `lane` to the end of the longest chain of successors, or inf beyond
    `limit`."""
    best = -np.inf
    stack = [(lane, g.length[lane] - s)]
    seen = 0
    while stack and seen < 200:
        cur, dist = stack.pop()
        seen += 1
        if dist > limit:
            return np.inf
        nxt = g.succ[cur]
        if nxt.size == 0:
            best = max(best, dist)
        for x in nxt:
            stack.append((int(x), dist + g.length[int(x)]))
    return float(best) if np.isfinite(best) else np.inf


def _crossings(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upward zero crossings of y(t): interpolated times and the index of the sample after each crossing."""
    ok = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    up = ok & (y[:-1] < 0.0) & (y[1:] >= 0.0)
    j = np.flatnonzero(up)
    frac = -y[j] / (y[j + 1] - y[j])
    return t[j] + frac * (t[j + 1] - t[j]), j + 1


def _track_offsets(a: la.LaneAssoc, track: int, lanes: set[int], n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Lateral offset d and lane heading [T] of the track relative to the corridor `lanes` (NaN where the track
    has no candidate on it); per step the candidate with the least overshoot, then the least |d|."""
    rows = np.flatnonzero((a.cand_track == track) & np.isin(a.cand.lane, list(lanes)))
    d = np.full(n_steps, np.nan)
    h = np.full(n_steps, np.nan)
    if rows.size:
        key = a.cand.over[rows] * 10.0 + np.abs(a.cand.d[rows])
        order = np.lexsort((key, a.cand_step[rows]))
        rows = rows[order]
        steps = a.cand_step[rows]
        first = np.ones(rows.size, dtype=bool)
        first[1:] = steps[1:] != steps[:-1]
        d[steps[first]] = a.cand.d[rows[first]]
        h[steps[first]] = a.cand.heading[rows[first]]
    return d, h


def _run_length(seq: np.ndarray, start: int, step: int, members: set[int]) -> int:
    """Number of consecutive estimated entries of seq in `members`, from index start going by `step` (+-1).
    Steps that were not estimated are skipped (they neither count nor break the run)."""
    n = 0
    i = start
    while 0 <= i < seq.size:
        v = seq[i]
        if v == la.NOT_ESTIMATED:
            i += step
            continue
        if v not in members:
            break
        n += 1
        i += step
    return n


def detect(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc) -> list[dict]:
    """Every lane change of every vehicle of `s` (see the module docstring), in (track, time) order."""
    t = s.timestamps.astype(np.float64)
    n_steps = t.shape[0]
    dt = float(np.median(np.diff(t))) if n_steps > 1 else 0.1
    events = []
    for i in np.flatnonzero(s.is_vehicle):
        seq = a.lane[i]
        est = np.flatnonzero(seq != la.NOT_ESTIMATED)
        if est.size < 2:
            continue
        prev, cur = seq[est[:-1]], seq[est[1:]]
        sw = np.flatnonzero((prev >= 0) & (cur >= 0) & (prev != cur))
        for j in sw:
            lane_a, lane_b = int(prev[j]), int(cur[j])
            rel = int(g.rel[lane_a, lane_b])
            if rel not in (lg.REL_NB, lg.REL_NB_NEXT):
                continue
            u_switch = int(est[j + 1])                      # first step in B
            ev = _measure(s, g, k, a, i, lane_a, lane_b, rel, u_switch, t, dt)
            events.append(ev)
    return events


def _run_bounds(seq: np.ndarray, u_switch: int, corr_a: set[int], corr_b: set[int]) -> tuple[int, int, int, int]:
    """(first step of the run in A's corridor before the switch, last step of the run in B's corridor after it,
    number of estimated steps in each run). Steps that were not estimated are skipped."""
    n_a = _run_length(seq, u_switch - 1, -1, corr_a)
    n_b = _run_length(seq, u_switch, 1, corr_b)
    first, left = u_switch, n_a
    j = u_switch - 1
    while left > 0 and j >= 0:
        if seq[j] != la.NOT_ESTIMATED:
            left -= 1
            first = j
        j -= 1
    last, left = u_switch, n_b
    j = u_switch
    while left > 0 and j < seq.size:
        if seq[j] != la.NOT_ESTIMATED:
            left -= 1
            last = j
        j += 1
    return first, last, n_a, n_b


def _beyond(seq: np.ndarray, u: int, step: int) -> str:
    """State of the first estimated step beyond step u in direction `step`: "lane", "off", or "none" when the
    track has no estimated step there (it starts or ends)."""
    j = u + step
    while 0 <= j < seq.size:
        if seq[j] != la.NOT_ESTIMATED:
            return "off" if seq[j] == la.OFF else "lane"
        j += step
    return "none"


def _measure(s, g, k, a, i, lane_a, lane_b, rel, u_switch, t, dt) -> dict:
    n_steps = t.shape[0]
    nan = float("nan")
    corr_a, corr_b = corridor(g, lane_a), corridor(g, lane_b)
    first, last, n_a, n_b = _run_bounds(a.lane[i], u_switch, corr_a, corr_b)
    lo = max(first, int(u_switch - round(SEARCH_S / dt)))
    hi = min(last, int(u_switch + round(SEARCH_S / dt))) + 1          # steps lo .. hi-1: A's run, then B's run
    tw = t[lo:hi]

    # the line between the lanes, from the candidates on both corridors (needed near the switch only)
    d_a, h_a = _track_offsets(a, i, corr_a, n_steps)
    d_b, _ = _track_offsets(a, i, corr_b, n_steps)
    side_code = lg.side_of(g, lane_a, lane_b)
    if side_code is None:                                   # across a joint: the side from the geometry
        near = (d_a - d_b)[max(0, u_switch - 5):u_switch + 5]
        side = 1.0 if np.isfinite(near).any() and np.nanmean(near) > 0 else -1.0
    else:
        side = 1.0 if side_code == SIDE_LEFT else -1.0
    delta = side * 0.5 * (d_a + d_b)
    dpsi = wrap_angle(k.heading[i] - h_a)
    e = 0.5 * k.length[i] * np.abs(np.sin(dpsi)) + 0.5 * k.width[i] * np.abs(np.cos(dpsi))

    # lateral velocity towards B across the direction of the lane the vehicle is on (its own lane sequence)
    h_own = a.lane_heading[i]
    v_lat = side * (k.vel_wide[i] * np.stack([-np.sin(h_own), np.cos(h_own)], axis=-1)).sum(-1)

    out: dict = {"track_index": int(i), "object_id": int(s.object_id[i]), "is_sdc": bool(i == s.sdc_track_index),
                 "lane_from": int(g.lane_id[lane_a]), "lane_to": int(g.lane_id[lane_b]),
                 "lane_from_index": lane_a, "lane_to_index": lane_b, "via_joint": rel == lg.REL_NB_NEXT,
                 "side": "left" if side > 0 else "right", "step_switch": int(u_switch), "t_switch": float(t[u_switch])}
    times = {"t_on": nan, "t_touch": nan, "t_x": nan, "t_full": nan, "t_complete": nan}
    cens = {"t_on_censored": True, "t_touch_censored": True, "t_full_censored": True, "t_complete_censored": True}
    tx_all, ux_all = _crossings(tw, delta[lo:hi])
    if tx_all.size:
        c = int(np.argmin(np.abs(tx_all - t[u_switch])))
        t_x = float(tx_all[c])
        if abs(t_x - t[u_switch]) <= 2.0:
            times["t_x"] = t_x
            ux = lo + int(ux_all[c])                         # first step after the crossing
            tt, _ = _crossings(tw, (delta + e)[lo:hi])       # leading corner: last upward crossing before t_x
            tt = tt[tt <= t_x + 1e-9]
            if tt.size:
                times["t_touch"], cens["t_touch_censored"] = float(tt[-1]), False
            tf, _ = _crossings(tw, (delta - e)[lo:hi])       # trailing corner: first upward crossing after t_x
            tf = tf[tf >= t_x - 1e-9]
            if tf.size:
                times["t_full"], cens["t_full_censored"] = float(tf[0]), False
            before = np.arange(lo, ux)                       # onset: last time before t_x with v_lat <= V_ON
            vb = v_lat[before]
            below = np.flatnonzero(np.isfinite(vb) & (vb <= V_ON))
            if below.size:
                p = before[below[-1]]
                if p + 1 < n_steps and np.isfinite(v_lat[p + 1]) and v_lat[p + 1] > V_ON:
                    frac = (V_ON - v_lat[p]) / (v_lat[p + 1] - v_lat[p])
                    times["t_on"] = float(t[p] + frac * (t[p + 1] - t[p]))
                else:
                    times["t_on"] = float(t[p])
                cens["t_on_censored"] = False
            after = np.arange(ux, hi)                        # completion: first time after t_x with v_lat <= V_ON
            va = v_lat[after]
            below = np.flatnonzero(np.isfinite(va) & (va <= V_ON))
            if below.size:
                p = after[below[0]]
                if p - 1 >= 0 and np.isfinite(v_lat[p - 1]) and v_lat[p - 1] > V_ON:
                    frac = (v_lat[p - 1] - V_ON) / (v_lat[p - 1] - v_lat[p])
                    times["t_complete"] = float(t[p - 1] + frac * (t[p] - t[p - 1]))
                else:
                    times["t_complete"] = float(t[p])
                cens["t_complete_censored"] = False
    out.update(times)
    out.update(cens)

    def at(arr: np.ndarray, time: float, a0: int = 0, a1: int | None = None) -> float:
        """arr at `time`, interpolated over its finite samples of steps a0 .. a1-1."""
        if not np.isfinite(time):
            return nan
        sl = slice(a0, n_steps if a1 is None else a1)
        ok = np.isfinite(arr[sl])
        if ok.sum() < 2:
            return nan
        return float(np.interp(time, t[sl][ok], arr[sl][ok]))

    tx = times["t_x"]
    width = abs(at(d_a - d_b, tx))
    out["lane_width_x"] = width
    # lateral displacement from t_on (or the start of A's run) to t_complete (or the end of B's run), on the
    # vehicle's own lane sequence: offset from A's centreline before the switch, from B's plus the lane width after
    y = side * a.d[i]
    y = np.where(np.arange(n_steps) >= u_switch, y + width, y)
    t0 = times["t_on"] if np.isfinite(times["t_on"]) else float(t[lo])
    t1 = times["t_complete"] if np.isfinite(times["t_complete"]) else float(t[hi - 1])
    y0 = at(y, t0, lo, u_switch) if t0 < t[u_switch] else at(y, t0, u_switch, hi)
    y1 = at(y, t1, u_switch, hi) if t1 >= t[u_switch] else at(y, t1, lo, u_switch)
    out["shift_m"] = y1 - y0
    if np.isfinite(tx):                                      # peak between the corner crossings (else t_x -+ 2 s)
        w0 = times["t_touch"] if np.isfinite(times["t_touch"]) else tx - 2.0
        w1 = times["t_full"] if np.isfinite(times["t_full"]) else tx + 2.0
        seg = v_lat[lo:hi][(tw >= w0) & (tw <= w1)]
        out["peak_v_lat"] = float(np.nanmax(seg)) if np.isfinite(seg).any() else nan
    else:
        out["peak_v_lat"] = nan
    ux_near = int(np.argmin(np.abs(t - tx))) if np.isfinite(tx) else u_switch
    out["speed_x"] = at(k.speed[i], tx)
    out["reversing_x"] = bool(k.reversing[i, ux_near])
    out["dwell_before_s"] = n_a * dt
    out["dwell_after_s"] = n_b * dt
    out["came_from"] = _beyond(a.lane[i], first, -1)       # what precedes the stay in A's corridor
    out["went_to"] = _beyond(a.lane[i], last, 1)           # what follows the stay in B's corridor
    out["lane_type_from"], out["lane_type_to"] = int(g.lane_type[lane_a]), int(g.lane_type[lane_b])
    out["speed_limit_mph"] = float(g.speed_limit_mph[lane_b])
    out["junction"] = bool(g.interpolating[lane_a] or g.interpolating[lane_b])
    s_a = a.s[i, u_switch - 1] if u_switch > 0 else nan
    out["lane_end_ahead_m"] = distance_to_lane_end(g, lane_a, float(s_a)) if np.isfinite(s_a) else nan
    out["valid"] = bool(np.isfinite(tx) and out["dwell_before_s"] >= DWELL_S - 1e-9
                        and out["dwell_after_s"] >= DWELL_S - 1e-9 and np.isfinite(out["shift_m"])
                        and out["shift_m"] >= MIN_SHIFT and not out["reversing_x"])
    return out
