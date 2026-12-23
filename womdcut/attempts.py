"""Lane-change attempts: every move of a vehicle C from its lane A up to or over the line to a lateral neighbour B,
completed or not; and a record of every vehicle (its box and the stretches of time in which it was tracked).

Geometry (as in womdcut.lanechange, offline lane association). The line between A and B is the midline of the two
centrelines; delta(t) = side * (d_A + d_B) / 2 is how far C's box centre is beyond it towards B (side = +1 for a move
to the left, -1 to the right; d_A, d_B the signed offsets from A and B), e(t) the half extent of the box across the
lane, and the reach r(t) = delta + e how far the leading corner is beyond the line. The offsets are those from the
lanes themselves, and from their corridors (womdcut.lanechange.corridor) only where C is past an end of the lane: the
corridor of B also holds the turning lanes that feed it, and those can cross A. Before a crossing, A is the lane C is
on and B its lateral neighbour on that side at C's position (the LaneNeighbor index range, widened by 2 points, as in
womdcut.opportunity; where the map lists several, the one listed along the longest stretch of A), step by step. For a
lane change of womdcut.lanechange.detect, A and B are its lanes, and the geometry is detect's from the switch on (and
before it where no lane of B's corridor is listed beside C).

Stay in A: a maximal run of estimated steps on lanes linked end to end (each next lane in the corridor of the one
before it, no lateral switch); steps without an estimate neither count nor break it. It is detect's stay in A's
corridor when the lanes are long, and longer over many short links. B is followed in the same way within a stay: over
consecutive steps whose neighbour lanes are linked end to end; where the map lists none over at most JOINT_M between two
linked neighbours (a lane joint), the earlier one is kept.

Excursion: a maximal run of steps beside one B so followed with r >= 0, plus the crossing itself; runs less than JOIN_S
apart are one. Its onset is the last time before its first step, inside the stay and within SEARCH_S, at which the lateral
velocity towards B (Kinematics.vel_wide across the direction of C's own lane) was at most V_ON, interpolated between
steps as in lanechange; it is censored when there is no such time. An attempt is an excursion whose onset was observed
and in which C's centre moved at least MIN_MOVE towards B (the change of side * d_A) between the onset and the peak of
r, or the crossing. Excursions of C to one side with the same onset are one move, and one attempt: the lane beside C
changed to an unlinked one on the way. The lane change ends the move; without one, the last of them says how it ended.

Outcome of an excursion:
    completed      the centre crosses to B: a lane change of detect that is valid;
    crossed_lost   the centre crosses to B, and that lane change misses only the dwell in B, because C's record ends
                   less than DWELL_S after the switch (went_to "none");
    crossed_other  the centre crosses and the lane change is not valid for another reason (it came back, moved less than
                   MIN_SHIFT, was reversing, had been in A for less than DWELL_S, or left B too soon); also when the
                   centre crosses the line and comes back while the lane association stays on A (event -1);
    returned       r falls below 0 without the centre crossing and stays below for JOIN_S;
    unresolved     none of these can be told: C's record, its stay in A, or the lane B beside it ends first.
Times: t_reach the first r >= 0 (interpolated), t_peak the step of the largest r (reach_max), t_end the return (r falls
below 0, interpolated), the crossing t_x (the switch when no crossing was found), or the last step with r >= 0.

The midline is a lane line only where A and B run side by side. Where they part or join (forks, merges, turning paths
through a junction, all of which the map lists as neighbours) their centrelines come together and every vehicle is "over
the line". Two fields describe this and are no part of the definition: `sep_min`, the least distance between the two
centrelines during the excursion (side * (d_A - d_B); negative where they have crossed), and `junction`, whether A or B
was a junction lane (LaneGraph.interpolating) at any time in it.
Side by side too, a corner over the line is often a car that cuts a bend or drifts within its lane: in pictures of 39
`returned` attempts of the development subset (20 drawn from all of them, 20 from those side by side with reach_max >=
0.3 m, one in both) none was clearly a lane change given up. `returned` is where the corner came back, not a count of
cut-ins that were refused.

Vehicle records (vehicle_records): median box length and width of every vehicle track and the runs of its valid states,
gaps shorter than GAP_S (time between the states on either side) bridged, with the segment's last time; and at the
instants of womdcut.opportunity whether the vehicle drives with the SDC (headings less than WITH_SDC apart) and how far
from the SDC it would be AHEAD_S later if both kept their velocities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.opportunity import STEP_EVERY
from womdcut.scenario import SIDE_LEFT, ScenarioArrays, wrap_angle

MIN_MOVE = 0.5      # m, least displacement of C's centre towards B in an attempt
JOIN_S = 0.5        # s, excursions closer than this are one; r below 0 for this long is a return
GAP_S = 1.0         # s, vehicle records: shorter gaps between valid states are bridged
WITH_SDC = np.radians(30.0)     # rad, vehicle records: a vehicle whose heading is closer to the SDC's drives with it
AHEAD_S = 3.5       # s, vehicle records: about the median time from an opportunity to the end of its cut-in (record_loss)
TOL = 0.02          # s, tolerance on time differences (timestamps jitter by a few ms)
WIDEN = 2           # points added to both ends of a LaneNeighbor range, as in womdcut.opportunity
JOINT_M = 10.0      # m travelled, longest stretch without a listed neighbour that a joint of B can explain
SIDES = (SIDE_LEFT, 1 - SIDE_LEFT)              # column j of the per-side arrays is side SIDES[j]
SIDE_NAMES = {SIDE_LEFT: "left", 1 - SIDE_LEFT: "right"}
SIGN = {"left": 1.0, "right": -1.0}
OUTCOMES = ("completed", "crossed_lost", "crossed_other", "returned", "unresolved")


@dataclass
class Beside:
    """Every vehicle against the line to the lane beside its own: arrays [N, T], or [N, T, 2] per side (0 left, 1
    right). NaN / -1 where the vehicle is on no lane or no neighbour lane runs beside it."""

    lane_b: np.ndarray      # int32 [N, T, 2]  neighbour lane B on each side
    d_a: np.ndarray         # float64 [N, T]   offset from the corridor of the vehicle's own lane, m, left positive
    delta: np.ndarray       # float64 [N, T, 2]  centre beyond the line towards B, m
    reach: np.ndarray       # float64 [N, T, 2]  leading corner beyond the line, m
    sep: np.ndarray         # float64 [N, T, 2]  distance from A's to B's centreline towards B, m
    v_left: np.ndarray      # float64 [N, T]   velocity to the left across the own lane (wide kernel), m/s
    stay: np.ndarray        # int64 [N, T]     number of the stay in A; -1 where on no lane
    chain: np.ndarray       # int64 [N, T, 2]  number of the stretch beside one B; -1 where no neighbour lane is


def neighbour_table(g: lg.LaneGraph, widen: int = WIDEN) -> np.ndarray:
    """int32 [P, 2]: at each lane point the neighbour lane on the left and on the right whose LaneNeighbor range covers
    it, -1 where none does. The ranges are widened by `widen` points as in womdcut.opportunity. Where several cover the
    point: those whose range proper does go first, then the longest range, then the one listed first."""
    out = np.full((g.xy.shape[0], 2), -1, dtype=np.int32)
    last = g.n_pts - 1
    order = np.lexsort((-np.arange(g.nb_lane.shape[0]), g.nb_self_end - g.nb_self_start))
    for w in (widen, 0):                                    # what goes first is written last
        for r in order.tolist():
            ln = int(g.nb_lane[r])
            lo, hi = max(int(g.nb_self_start[r]) - w, 0), min(int(g.nb_self_end[r]) + w, int(last[ln]))
            if hi >= lo:
                p0 = int(g.pt_start[ln])
                out[p0 + lo:p0 + hi + 1, SIDES.index(int(g.nb_side[r]))] = int(g.nb_other[r])
    return out


def lane_point(g: lg.LaneGraph, lane: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Row (in the lane point arrays) of the last polyline point before arc length s on `lane`, clipped to the lane:
    the index womdcut.opportunity tests against the LaneNeighbor ranges."""
    big = float(g.length.max()) + 1.0 if g.n_lanes else 1.0
    row = np.searchsorted(g.s + g.lane_of_pt * big, s + lane * big, side="left") - 1
    return np.clip(row, g.pt_start[lane], g.pt_start[lane] + g.n_pts[lane] - 1)


def _corridors(g: lg.LaneGraph, lanes: np.ndarray) -> np.ndarray:
    """bool [L, L]: row l is lanechange.corridor(l), for the lanes listed (other rows False)."""
    out = np.zeros((g.n_lanes, g.n_lanes), dtype=bool)
    for ln in np.unique(lanes[lanes >= 0]):
        out[ln, sorted(lc.corridor(g, int(ln)))] = True
    return out


def _best(a: la.LaneAssoc, order: np.ndarray, member: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(d, heading) [N, T] of each vehicle's candidate with the least overshoot, then the least |d|, among its
    candidates at the step where `member` is True (as lanechange._track_offsets); `order` sorts the candidates by
    track, step and that key."""
    rows = order[member[order]]
    out = np.full(shape, np.nan), np.full(shape, np.nan)
    if rows.size:
        tr, st = a.cand_track[rows], a.cand_step[rows]
        first = np.ones(rows.size, dtype=bool)
        first[1:] = (tr[1:] != tr[:-1]) | (st[1:] != st[:-1])
        r, i, u = rows[first], tr[first], st[first]
        out[0][i, u], out[1][i, u] = a.cand.d[r], a.cand.heading[r]
    return out


def _stays(a: la.LaneAssoc, g: lg.LaneGraph, corr: np.ndarray) -> np.ndarray:
    """int64 [N, T]: number of the stay in A of every step on a lane (module docstring), -1 elsewhere."""
    out = np.full(a.lane.shape, -1, dtype=np.int64)
    tr, st = np.nonzero(a.lane != la.NOT_ESTIMATED)
    if tr.size == 0:
        return out
    ln = a.lane[tr, st].astype(np.int64)
    p, q = ln[:-1], ln[1:]
    on = (p >= 0) & (q >= 0) & (tr[1:] == tr[:-1])
    pp, qq = np.where(on, p, 0), np.where(on, q, 0)
    lateral = np.isin(g.rel[pp, qq], (lg.REL_NB, lg.REL_NB_NEXT)) if g.n_lanes else np.zeros(p.size, dtype=bool)
    linked = on & (corr[pp, qq] if g.n_lanes else False) & ~lateral
    number = np.concatenate([[0], np.cumsum(~linked)])
    keep = ln >= 0
    out[tr[keep], st[keep]] = number[keep]
    return out


def _keep_neighbour_over_joints(lane_b: np.ndarray, stay: np.ndarray, corr: np.ndarray, pos: np.ndarray) -> None:
    """In place: where no neighbour is listed over at most JOINT_M of a stay between two neighbours of which the later is
    in the corridor of the earlier, the earlier one (a gap of the map's ranges at a lane joint). pos [N, T, 2]."""
    for i, j in zip(*np.nonzero(((lane_b >= 0).any(axis=1)) & (stay >= 0).any(axis=1)[:, None]), strict=True):
        b, on = lane_b[i, :, j], stay[i] >= 0
        known = np.flatnonzero(on & (b >= 0))
        gaps = np.flatnonzero(np.diff(known) > 1)
        for u0, u1 in zip(known[gaps], known[gaps + 1], strict=True):
            between = np.arange(u0 + 1, u1)[on[u0 + 1:u1]]
            if (between.size and stay[i, u0] == stay[i, u1] and corr[b[u0], b[u1]]
                    and np.hypot(*(pos[i, u1] - pos[i, u0])) <= JOINT_M):
                b[between] = b[u0]


def _chains(lane_b: np.ndarray, stay: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """int64 [N, T, 2]: number of the stretch beside one B (module docstring) of every step with a neighbour lane."""
    out = np.full(lane_b.shape, -1, dtype=np.int64)
    tr, st = np.nonzero(stay >= 0)
    for j in range(2):
        b, where = lane_b[tr, st, j].astype(np.int64), stay[tr, st]
        on = (b[:-1] >= 0) & (b[1:] >= 0) & (where[1:] == where[:-1])
        linked = on.copy()
        linked[on] = corr[b[:-1][on], b[1:][on]]
        number = np.concatenate([[0], np.cumsum(~linked)])[:b.size]
        out[tr[b >= 0], st[b >= 0], j] = number[b >= 0]
    return out


def beside(g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc) -> Beside:
    """Position of every vehicle against the line to its neighbour lanes at every step (module docstring)."""
    shape = a.lane.shape
    lane_b = np.full((*shape, 2), -1, dtype=np.int32)
    on = a.lane >= 0
    if on.any():
        ln = a.lane[on].astype(np.int64)
        lane_b[on] = neighbour_table(g)[lane_point(g, ln, a.s[on])]
    corr = _corridors(g, np.concatenate([a.lane[on].ravel(), lane_b[on].ravel()]).astype(np.int64))
    stay = _stays(a, g, corr)
    _keep_neighbour_over_joints(lane_b, stay, corr, k.pos)

    key = a.cand.over * 10.0 + np.abs(a.cand.d)
    order = np.lexsort((key, a.cand_step, a.cand_track))
    own = np.where(on, a.lane, 0)[a.cand_track, a.cand_step]
    with_lane = on[a.cand_track, a.cand_step]
    d_a, h_a = _best(a, order, with_lane & corr[own, a.cand.lane], shape)
    inside = on & (a.over <= 0)
    d_a, h_a = np.where(inside, a.d, d_a), np.where(inside, a.lane_heading, h_a)
    dpsi = wrap_angle(k.heading - h_a)
    e = 0.5 * k.length[:, None] * np.abs(np.sin(dpsi)) + 0.5 * k.width[:, None] * np.abs(np.cos(dpsi))
    delta, sep = np.full((*shape, 2), np.nan), np.full((*shape, 2), np.nan)
    for j, side in enumerate(SIDES):
        nb = lane_b[..., j][a.cand_track, a.cand_step]
        d_b, _ = _best(a, order, with_lane & (nb >= 0) & corr[np.maximum(nb, 0), a.cand.lane], shape)
        itself, _ = _best(a, order, with_lane & (a.cand.lane == nb) & (a.cand.over <= 0), shape)
        d_b = np.where(np.isfinite(itself), itself, d_b)
        delta[..., j] = SIGN[SIDE_NAMES[side]] * 0.5 * (d_a + d_b)
        sep[..., j] = SIGN[SIDE_NAMES[side]] * (d_a - d_b)
    h_own = a.lane_heading
    v_left = (k.vel_wide * np.stack([-np.sin(h_own), np.cos(h_own)], axis=-1)).sum(-1)
    return Beside(lane_b=lane_b, d_a=d_a, delta=delta, reach=delta + e[..., None], sep=sep, v_left=v_left, stay=stay,
                  chain=_chains(lane_b, stay, corr))


# ---- excursions --------------------------------------------------------------------------------

def _runs(t: np.ndarray, over: np.ndarray, gap: float) -> list[tuple[int, int]]:
    """(first, last) index of each maximal run of True entries of `over`, runs closer than `gap` s joined."""
    idx = np.flatnonzero(over)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(t[idx]) >= gap - TOL)
    return [(int(idx[p]), int(idx[q])) for p, q in zip(np.r_[0, cut + 1], np.r_[cut, idx.size - 1], strict=True)]


def _onset(t: np.ndarray, v: np.ndarray, steps: np.ndarray, u_first: int) -> float:
    """Last time before step u_first, among the stay's `steps` within SEARCH_S of it, at which the lateral velocity v
    towards B was at most V_ON, interpolated as in lanechange; NaN (censored) when there is none."""
    before = steps[(steps < u_first) & (t[steps] >= t[u_first] - lc.SEARCH_S - TOL)]
    below = np.flatnonzero(np.isfinite(v[before]) & (v[before] <= lc.V_ON))
    if below.size == 0:
        return float("nan")
    p = int(before[below[-1]])
    if p + 1 < t.size and np.isfinite(v[p + 1]) and v[p + 1] > lc.V_ON:
        return float(t[p] + (lc.V_ON - v[p]) / (v[p + 1] - v[p]) * (t[p + 1] - t[p]))
    return float(t[p])


def _at(t: np.ndarray, y: np.ndarray, steps: np.ndarray, time: float) -> float:
    """y at `time`, interpolated over its finite samples among `steps` (NaN without two of them)."""
    ok = steps[np.isfinite(y[steps])]
    return float(np.interp(time, t[ok], y[ok])) if np.isfinite(time) and ok.size >= 2 else float("nan")


def _zero(t: np.ndarray, r: np.ndarray, u: int, w: int) -> float:
    """Time at which r passes 0 between steps u and w (interpolated; the step with r >= 0 when the other has no r)."""
    if np.isfinite(r[u]) and np.isfinite(r[w]) and (r[u] >= 0) != (r[w] >= 0):
        return float(t[u] - r[u] / (r[w] - r[u]) * (t[w] - t[u]))
    return float(t[u] if r[u] >= 0 else t[w])


def event_outcome(ev: dict) -> str:
    """Outcome of a crossing from its lane change (a dict of lanechange.detect): completed, crossed_lost or
    crossed_other (module docstring)."""
    if ev["valid"]:
        return "completed"
    rest = (np.isfinite(ev["t_x"]) and ev["dwell_before_s"] >= lc.DWELL_S - 1e-9 and not ev["reversing_x"]
            and np.isfinite(ev["shift_m"]) and ev["shift_m"] >= lc.MIN_SHIFT)
    lost = ev["went_to"] == "none" and ev["dwell_after_s"] < lc.DWELL_S - 1e-9
    return "crossed_lost" if rest and lost else "crossed_other"


def _describe(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, i: int, side: str, lane_a: int, lane_b: int,
              t: np.ndarray, r: np.ndarray, d_a: np.ndarray, sep: np.ndarray, v: np.ndarray, on_junction: np.ndarray,
              stay: np.ndarray, steps_b: np.ndarray, run: np.ndarray, t_move: float | None, **rest) -> dict:
    """The fields of one excursion: `stay` the steps of C's stay in A, `steps_b` those beside B, `run` the excursion's
    steps (its first and last have r >= 0), t_move the time up to which C's displacement counts (None: the peak of r)."""
    u0 = int(run[0])
    prev = steps_b[steps_b < u0]
    peak = int(run[np.nanargmax(r[run])])
    t_on = _onset(t, v, stay, u0)
    sign = SIGN[side]
    steps = np.union1d(stay, run)
    move = sign * (_at(t, d_a, steps, float(t[peak]) if t_move is None else t_move) - _at(t, d_a, stay, t_on))
    return {"cutter_track": int(i), "cutter_id": int(s.object_id[i]), "cutter_is_sdc": bool(i == s.sdc_track_index),
            "side": side, "lane_a": int(g.lane_id[lane_a]), "lane_b": int(g.lane_id[lane_b]),
            "corridor_b": sorted(int(g.lane_id[x]) for x in lc.corridor(g, lane_b)), "t_on": t_on,
            "t_reach": _zero(t, r, int(prev[-1]), u0) if prev.size and u0 - prev[-1] == 1 else float(t[u0]),
            "t_peak": float(t[peak]), "reach_max": float(r[peak]), "move": float(move),
            "sep_min": float(np.nanmin(sep[run])), "junction": bool(on_junction[run].any() or g.interpolating[lane_b]),
            "v_c": _at(t, k.speed[i], stay, t_on), **rest}


def excursions(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, events: list[dict],
               b: Beside | None = None) -> list[dict]:
    """Every excursion of every vehicle of `s` over the line to a neighbour lane (module docstring), attempts or not, in
    (track, first step) order. `events`: the list lanechange.detect returns for the scenario, all of it (`event` is the
    index in this list). An excursion without an observed onset has NaN t_on, move and v_c."""
    b = beside(g, k, a) if b is None else b
    t = s.timestamps.astype(np.float64)
    out: list[tuple[int, int, dict]] = []
    taken: dict[tuple[int, str], list[tuple[int, int]]] = {}         # (track, side) -> steps of its crossings
    for n, ev in enumerate(events):
        found = _crossing(s, g, k, a, b, ev, t)
        if found is None:
            continue
        u0, u1, row = found
        taken.setdefault((row["cutter_track"], row["side"]), []).append((u0, u1))
        out.append((row["cutter_track"], u0, {**row, "outcome": event_outcome(ev), "event": n}))
    over = b.reach >= 0                                               # NaN: False
    for i in np.flatnonzero(over.any(axis=(1, 2))):
        for j, side_code in enumerate(SIDES):
            side = SIDE_NAMES[side_code]
            if not over[i, :, j].any():
                continue
            r, delta, v = b.reach[i, :, j], b.delta[i, :, j], SIGN[side] * b.v_left[i]
            on_junction = _on_junction(g, a.lane[i], b.lane_b[i, :, j])
            for number in np.unique(b.chain[i, over[i, :, j], j]):
                steps = np.flatnonzero(b.chain[i, :, j] == number)
                stay = np.flatnonzero(b.stay[i] == b.stay[i, steps[0]])
                for p, q in _runs(t[steps], over[i, steps, j], JOIN_S):
                    u0, u1 = int(steps[p]), int(steps[q])
                    if any(u0 <= e1 and u1 >= e0 for e0, e1 in taken.get((int(i), side), [])):
                        continue                                      # the way to a crossing, already listed
                    run = steps[p:q + 1][np.isfinite(r[steps[p:q + 1]])]
                    outcome, t_end = _end(t, r, delta, steps, run)
                    row = _describe(s, g, k, int(i), side, int(a.lane[i, u0]), int(b.lane_b[i, u0, j]), t, r, b.d_a[i],
                                    b.sep[i, :, j], v, on_junction, stay, steps, run, None, t_end=t_end)
                    out.append((int(i), u0, {**row, "outcome": outcome, "event": -1}))
    return [row for _, _, row in sorted(out, key=lambda x: (x[0], x[1]))]


def _on_junction(g: lg.LaneGraph, lane: np.ndarray, lane_b: np.ndarray) -> np.ndarray:
    """bool [T]: the vehicle's lane or the lane beside it is a junction lane."""
    j = np.asarray(g.interpolating, dtype=bool)
    return ((lane >= 0) & j[np.maximum(lane, 0)]) | ((lane_b >= 0) & j[np.maximum(lane_b, 0)])


def _crossing(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, b: Beside, ev: dict,
              t: np.ndarray) -> tuple[int, int, dict] | None:
    """The excursion of the lane change `ev`: (first step, step of the crossing, its fields), or None when the leading
    corner was not over the line at the switch and no crossing was found."""
    i, u_switch = int(ev["track_index"]), int(ev["step_switch"])
    lane_a, lane_b, side = int(ev["lane_from_index"]), int(ev["lane_to_index"]), ev["side"]
    before = np.flatnonzero(a.lane[i, :u_switch] != la.NOT_ESTIMATED)
    stay = np.flatnonzero(b.stay[i, :u_switch] == b.stay[i, before[-1]])
    crossed = np.isfinite(ev["t_x"])
    u_end = int(np.searchsorted(t, ev["t_x"])) if crossed else u_switch       # first step after the crossing
    d_a, h_a = lc._track_offsets(a, i, lc.corridor(g, lane_a), t.size)            # detect's geometry
    d_b, _ = lc._track_offsets(a, i, lc.corridor(g, lane_b), t.size)
    dpsi = wrap_angle(k.heading[i] - h_a)
    r = (SIGN[side] * 0.5 * (d_a + d_b) + 0.5 * k.length[i] * np.abs(np.sin(dpsi))
         + 0.5 * k.width[i] * np.abs(np.cos(dpsi)))
    sep, j = SIGN[side] * (d_a - d_b), 0 if side == "left" else 1
    listed = ((np.arange(t.size) < u_switch) & np.isfinite(b.reach[i, :, j])     # before the switch: as every excursion
              & np.isin(b.lane_b[i, :, j], list(lc.corridor(g, lane_b))))
    r, d_a, sep = (np.where(listed, x, y) for x, y in ((b.reach[i, :, j], r), (b.d_a[i], d_a), (b.sep[i, :, j], sep)))
    after = np.arange(before[-1] + 1, u_end + 1)
    steps = np.concatenate([stay[stay <= u_end], after[a.lane[i, after] != la.NOT_ESTIMATED]])
    runs = _runs(t[steps], r[steps] >= 0, JOIN_S)
    if not runs or t[u_end] - t[steps[runs[-1][1]]] >= JOIN_S - TOL:
        return None
    run = steps[runs[-1][0]:runs[-1][1] + 1]
    run = run[np.isfinite(r[run])]
    t_end = float(ev["t_x"]) if crossed else float(t[u_switch])
    on_junction = _on_junction(g, np.where(np.arange(t.size) < u_switch, a.lane[i], lane_a), np.full(t.size, lane_b))
    row = _describe(s, g, k, i, side, lane_a, lane_b, t, r, d_a, sep, SIGN[side] * b.v_left[i], on_junction, stay, stay,
                    run, t_end, t_end=t_end)
    return int(run[0]), max(u_end, int(run[-1])), row


def _end(t: np.ndarray, r: np.ndarray, delta: np.ndarray, steps_b: np.ndarray, run: np.ndarray) -> tuple[str, float]:
    """(outcome, t_end) of an excursion that no lane change ends; `steps_b`: the steps beside B."""
    u1 = int(run[-1])
    after = steps_b[steps_b > u1]
    soon = after[t[after] < t[u1] + JOIN_S - TOL]
    back = (after.size > 0 and t[after[-1]] >= t[u1] + JOIN_S - TOL and soon.size > 0
            and t[soon[0]] - t[u1] < JOIN_S - TOL and bool((r[soon] < 0).all()))
    if not back:
        return "unresolved", float(t[u1])
    outcome = "crossed_other" if np.nanmax(delta[run]) >= 0 else "returned"
    return outcome, _zero(t, r, u1, int(soon[0]))


def one_per_move(rows: list[dict]) -> list[dict]:
    """The excursions `rows` (in order of their first step, onsets observed) with those of one vehicle to one side that share
    their onset made one. A lane change (event >= 0) ends the move: what follows it, while the lane association still
    lags on A, is dropped. The fields are those of the last one (lanes, outcome, event, t_end), with t_reach of the
    first, the peak of the one that reached furthest and the displacement up to it (up to the crossing when the last one
    is a lane change), the least sep_min, any junction, and every lane of the corridors of the lanes B in corridor_b."""
    moves: dict[tuple, list[dict]] = {}
    for x in rows:
        moves.setdefault((x["cutter_track"], x["side"], round(x["t_on"], 6)), []).append(x)
    out = []
    for parts in moves.values():
        parts = parts[:next((n for n, x in enumerate(parts) if x["event"] >= 0), len(parts)) + 1]
        last, top = parts[-1], max(parts, key=lambda x: x["reach_max"])
        out.append({**last, "t_reach": parts[0]["t_reach"], "t_peak": top["t_peak"], "reach_max": top["reach_max"],
                    "move": last["move"] if last["event"] >= 0 else top["move"], "sep_min": min(x["sep_min"] for x in parts),
                    "junction": any(x["junction"] for x in parts),
                    "corridor_b": sorted(set().union(*(x["corridor_b"] for x in parts)))})
    return out


def attempts(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, events: list[dict]) -> list[dict]:
    """Every lane-change attempt of every vehicle of `s` (module docstring), in (track, first step) order: the moves with
    an observed onset and a displacement of at least MIN_MOVE. `events` as for excursions()."""
    moves = one_per_move([x for x in excursions(s, g, k, a, events) if np.isfinite(x["t_on"])])
    return [x for x in moves if x["move"] >= MIN_MOVE]


# ---- vehicle records ---------------------------------------------------------------------------

def vehicle_records(s: ScenarioArrays, k: km.Kinematics) -> list[dict]:
    """One row per vehicle track with a valid state: median box length and width (m) and the runs of its valid states
    with gaps shorter than GAP_S bridged (run_start, run_end: times of their first and last valid state, s), with the
    segment's last time; at the opportunity instants grid_t (s, every STEP_EVERY steps) with_sdc is 1 where the vehicle
    drives with the SDC (WITH_SDC), 0 where it does not, -1 where either has no valid state; place_lon and place_lat (m) are
    the place of its centre from the SDC's, along the SDC's heading and to its left, and expected_dist (m) its distance from
    the SDC AHEAD_S later at the present velocities of both, all three NaN where either is not estimated."""
    t = s.timestamps.astype(np.float64)
    grid = np.arange(0, t.size, STEP_EVERY)
    e = s.sdc_track_index
    heading = s.heading[:, grid].astype(np.float64)
    both = s.valid[:, grid] & s.valid[e, grid]
    aligned = np.abs(wrap_angle(np.where(both, heading - heading[e], 0.0))) < WITH_SDC
    with_sdc = np.where(both, aligned, -1).astype(np.int8)
    later = k.pos[:, grid] + AHEAD_S * k.vel[:, grid]
    expected = np.hypot(*np.moveaxis(later - later[e], -1, 0)).astype(np.float32)
    (dx, dy), c, sn = np.moveaxis(k.pos[:, grid] - k.pos[e, grid], -1, 0), np.cos(heading[e]), np.sin(heading[e])
    lon, lat = (dx * c + dy * sn).astype(np.float32), (dy * c - dx * sn).astype(np.float32)
    out = []
    for i in np.flatnonzero(s.is_vehicle):
        v = np.flatnonzero(s.valid[i])
        if v.size == 0:
            continue
        cut = np.flatnonzero(np.diff(t[v]) >= GAP_S - TOL)
        out.append({"track": int(i), "object_id": int(s.object_id[i]), "is_sdc": bool(i == s.sdc_track_index),
                    "length": float(k.length[i]), "width": float(k.width[i]), "n_valid": int(v.size),
                    "run_start": t[v[np.r_[0, cut + 1]]].tolist(), "run_end": t[v[np.r_[cut, v.size - 1]]].tolist(),
                    "t_last": float(t[-1]), "grid_t": t[grid].tolist(), "with_sdc": with_sdc[i].tolist(),
                    "expected_dist": expected[i].tolist(), "place_lon": lon[i].tolist(), "place_lat": lat[i].tolist()})
    return out
