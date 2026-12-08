"""Lane association: the lane of every vehicle at every step, offline (whole track) and causal (past only).

Model: one hidden Markov model per vehicle track. The states of a step are the candidate lanes of its smoothed
position (womdcut.lanegraph.LaneGraph.project) plus OFF (on no lane: parking lots, kerbside parking, driveways).
- Emission of lane l, as a log-likelihood:
      -0.5 (d / SIGMA_D)^2 - 0.5 (dpsi / SIGMA_PSI)^2 - 0.5 (over / SIGMA_OVER)^2
  with d the lateral offset from l's centreline, dpsi the difference between the vehicle heading
  (womdcut.kinematics: direction of motion, or the box when slow or reversing) and the lane direction, and
  `over` the distance before l's first or past its last point. A lane is not a state when the box bottom is
  more than DZ_GATE above or below it (overpasses) or when |dpsi| > PSI_GATE (opposite direction, crossing roads).
  OFF has the constant log-likelihood -0.5 (D_OFF / SIGMA_D)^2: a vehicle whose best lane is farther than
  about D_OFF goes OFF.
- Transition log-probabilities between consecutive estimated steps (validity gaps are bridged), by the
  relation of the two lanes (womdcut.lanegraph.REL_*): TRANSITION; lane <-> OFF: T_OFF; OFF -> OFF: 0.
- Offline estimate: the Viterbi (max-product) path. Causal estimate: at each step, the state with the best
  max-product score over paths ending there, which uses that step and earlier ones only.
Parameters are starting values; they are to be checked on the development split (see docs/STATUS.md).

Coding of the result arrays [N, T]: lane index >= 0; OFF = -1; NOT_ESTIMATED = -2 (not a vehicle, or no
kinematics estimate at that step). s, d, lane_heading and over describe the position on the chosen lane
(NaN unless a lane was chosen).
"""
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

from womdcut import kinematics as km
from womdcut import lanegraph as lg
from womdcut.scenario import ScenarioArrays, wrap_angle

SIGMA_D = 1.0              # m
SIGMA_PSI = 0.35           # rad
SIGMA_OVER = 1.0           # m
DZ_GATE = 1.5              # m (pilot: 99% of |dz| below 0.42 m; overpasses are 6 m or more apart)
PSI_GATE = 0.5 * np.pi     # rad
D_OFF = 2.2                # m
TRANSITION = {             # log-probability by lane relation
    lg.REL_SAME: 0.0,
    lg.REL_NEXT: -0.2,
    lg.REL_NEXT2: -1.5,
    lg.REL_NB: -5.0,
    lg.REL_NB_NEXT: -5.5,
    lg.REL_PREV: -6.0,
    lg.REL_OTHER: -10.0,
}
T_OFF = -4.0
OFF, NOT_ESTIMATED = -1, -2


@dataclass
class LaneAssoc:
    """Lane association of the tracks of one scenario (coding in the module docstring)."""

    lane: np.ndarray          # int32 [N, T]  offline
    s: np.ndarray             # float64 [N, T]
    d: np.ndarray             # float64 [N, T]
    lane_heading: np.ndarray  # float64 [N, T]
    over: np.ndarray          # float64 [N, T]
    lane_c: np.ndarray        # int32 [N, T]  causal
    d_c: np.ndarray           # float64 [N, T]
    s_c: np.ndarray           # float64 [N, T]
    cand: lg.Candidates       # gated candidates of every estimated vehicle state
    cand_track: np.ndarray    # int64 [M]  track index of each candidate row
    cand_step: np.ndarray     # int64 [M]  step of each candidate row
    cand_emis: np.ndarray     # float64 [M] emission log-likelihood


@numba.njit(cache=True)
def _viterbi(track_ptr, q_ptr, lane, emis, rel, trans, t_off, path, causal):  # pragma: no cover - compiled
    """Max-product decoding of every track. States of query q are rows q_ptr[q]:q_ptr[q+1] (lane -1 = OFF)."""
    n_rows = lane.shape[0]
    score = np.empty(n_rows)
    back = np.full(n_rows, -1, dtype=np.int64)
    for tr in range(track_ptr.shape[0] - 1):
        q0, q1 = track_ptr[tr], track_ptr[tr + 1]
        if q1 <= q0:
            continue
        best = -1e300
        arg = -1
        for r in range(q_ptr[q0], q_ptr[q0 + 1]):
            score[r] = emis[r]
            if score[r] > best:
                best = score[r]
                arg = r
        causal[q0] = arg
        for q in range(q0 + 1, q1):
            best_q = -1e300
            arg_q = -1
            for r in range(q_ptr[q], q_ptr[q + 1]):
                lr = lane[r]
                best = -1e300
                arg = -1
                for p in range(q_ptr[q - 1], q_ptr[q]):
                    lp = lane[p]
                    if lp < 0 and lr < 0:
                        c = 0.0
                    elif lp < 0 or lr < 0:
                        c = t_off
                    else:
                        c = trans[rel[lp, lr]]
                    v = score[p] + c
                    if v > best:
                        best = v
                        arg = p
                score[r] = best + emis[r]
                back[r] = arg
                if score[r] > best_q:
                    best_q = score[r]
                    arg_q = r
            causal[q] = arg_q
        best = -1e300
        r = -1
        for x in range(q_ptr[q1 - 1], q_ptr[q1]):
            if score[x] > best:
                best = score[x]
                r = x
        for q in range(q1 - 1, q0 - 1, -1):
            path[q] = r
            r = back[r]


def associate(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics | None = None) -> LaneAssoc:
    """Lane association of every vehicle of `s` on the lane graph `g` (kinematics computed if not given)."""
    k = km.smooth(s) if k is None else k
    n, n_steps = s.valid.shape
    est = k.ok & s.is_vehicle[:, None]
    track, step = np.nonzero(est)                       # queries in (track, step) order
    n_q = track.shape[0]
    zb = s.xyz[track, step, 2].astype(np.float64) - 0.5 * s.size[track, step, 2].astype(np.float64)
    c = g.project(k.pos[track, step], zb)
    dpsi = wrap_angle(k.heading[track, step][c.q] - c.heading)
    keep = (np.abs(dpsi) <= PSI_GATE) & ~(np.abs(c.dz) > DZ_GATE)          # NaN dz passes
    c = lg.Candidates(*(getattr(c, f)[keep] for f in ("q", "lane", "s", "d", "heading", "dz", "beyond", "over", "seg")))
    dpsi = dpsi[keep]
    emis = -0.5 * ((c.d / SIGMA_D) ** 2 + (dpsi / SIGMA_PSI) ** 2 + (c.over / SIGMA_OVER) ** 2)

    # states per query: its gated candidates (already sorted by query) followed by OFF
    per_q = np.bincount(c.q, minlength=n_q)
    q_ptr = np.zeros(n_q + 1, dtype=np.int64)
    q_ptr[1:] = np.cumsum(per_q + 1)
    rows = np.arange(c.q.shape[0]) + c.q                # each earlier query adds one OFF row before these
    off_rows = q_ptr[1:] - 1
    ext_lane = np.full(q_ptr[-1], OFF, dtype=np.int64)
    ext_lane[rows] = c.lane
    ext_emis = np.full(q_ptr[-1], -0.5 * (D_OFF / SIGMA_D) ** 2)
    ext_emis[rows] = emis
    ext_src = np.full(q_ptr[-1], -1, dtype=np.int64)
    ext_src[rows] = np.arange(c.q.shape[0])
    assert (ext_lane[off_rows] == OFF).all()

    track_ptr = np.searchsorted(track, np.arange(n + 1)).astype(np.int64)
    trans = np.array([TRANSITION[r] for r in range(7)], dtype=np.float64)
    path = np.full(n_q, -1, dtype=np.int64)
    causal = np.full(n_q, -1, dtype=np.int64)
    if n_q:
        rel = g.rel if g.n_lanes else np.zeros((1, 1), dtype=np.int8)
        _viterbi(track_ptr, q_ptr, ext_lane, ext_emis, rel, trans, T_OFF, path, causal)

    def fill(rows_chosen: np.ndarray) -> tuple[np.ndarray, ...]:
        lane = np.full((n, n_steps), NOT_ESTIMATED, dtype=np.int32)
        out = [np.full((n, n_steps), np.nan) for _ in range(4)]
        lane[track, step] = ext_lane[rows_chosen]
        src = ext_src[rows_chosen]
        on = src >= 0
        for arr, val in zip(out, (c.s, c.d, c.heading, c.over), strict=True):
            arr[track[on], step[on]] = val[src[on]]
        return (lane, *out)

    lane, s_off, d_off, head, over = fill(path)
    lane_c, s_c, d_c, _, _ = fill(causal)
    return LaneAssoc(lane=lane, s=s_off, d=d_off, lane_heading=head, over=over, lane_c=lane_c, d_c=d_c, s_c=s_c,
                     cand=c, cand_track=track[c.q], cand_step=step[c.q], cand_emis=emis)
