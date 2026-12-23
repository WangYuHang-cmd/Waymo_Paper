"""How repeatable are WOMD's vehicle tracks? The same vehicles in two overlapping 20 s segments (development pairs only).

    python qc/womd_repeatability.py [--out results/external/womd_repeatability.json] [--draws 1000]

Purpose. prereg/EXTERNAL_PLAN.md, section 4, degrades the TGSIM scenes "the way an SDC sees them" and takes the size
of the errors from the repeatability of WOMD's own tracks. This script measures that repeatability and derives a
proposal for the error model. Input: pairs of development segments of training_20s that share instants (deviation D2,
womdcut/drives.py). It counts and compares measurements of the same vehicles; it computes no rate, no response and
nothing by follower type, and the SDC is left out everywhere except as the origin of the distance bands.

What the numbers can and cannot say
- The two segments of a pair are cut from one drive, so both label sets rest on THE SAME SENSOR DATA. An error that
  comes from the sensors (few lidar points at range, a hidden far side, occlusion, the SDC's localisation) is the
  same in both and cancels in the difference. The differences measure how far the labelling repeats itself: a LOWER
  bound of the error of a track, not its size.
- They are not two independent labellings either, as deviation D2 assumed. In about two thirds of the pairs many box
  centres agree to a fraction of a millimetre ("same" pairs, see Kinds of pairs): one labelling method run on two cuts
  of the drive, with differences where the cuts matter. Only the "separate" pairs, without common boxes, show the noise
  of the labelling; they are the basis of the error model.
- In all pairs the two label sets hold the same vehicles at the same steps, down to the gaps of single frames
  (presence_patterns). A vehicle that the labelling misses is missing from both and does not show here. Hence the share
  of vehicle-steps present in one segment only is NOT the probability that a vehicle is missed. Visibility also differs
  at the segment ends, and most one-sided steps lie there (presence.one_sided_near_an_end).
- A parked vehicle has one constant box per segment (the auto-labeller gives a static object a single box), so its
  differences are constant in time and its 100 steps are one observation. The error model uses moving vehicles.

Pairs and shared steps. Two development segments form a pair when they share at least MIN_SHARED instants: equal,
non-zero SDC-position fingerprints (`fp_sdc`), each occurring once in its segment. Steps are aligned one by one through
the fingerprint, not by a constant offset, because a frame can be missing from one of the two segments. Segments with
FLAG_LEN_MISMATCH are left out (their states are misaligned with their timestamps). In a pair, a is the segment that
starts earlier and b the later one; every difference is b minus a, and times are on a's clock.

Matching rule. Objects are matched by position in the common global frame at the shared steps, never by id (ids differ
between the segments). Eligible are tracks typed vehicle, the SDC excluded. A track i of a and a track j of b are
candidates when the MEDIAN distance of their box centres over the steps at which both are valid is at most GATE. The
candidates are taken in order of increasing median distance (then of more common steps); each claims the common steps
at which neither track is matched yet. So the matching is one-to-one at every step, a track that is broken into
several in the other segment (a change of id) stays matched piece by piece, and since the gate applies to the median
only, large differences at single steps stay in the sample instead of being cut off at the gate. A "vehicle" is a
connected set of matched tracks. gate_sensitivity repeats the matching with the gates GATES.

Differences at a matched step (keys of the tables)
  along_m, across_m   raw box centre, along and across (positive to the left) the raw box heading (mean of the two;
                      a's where they differ by more than 90 degrees)
  heading_rad         raw box heading; steps with a difference above 90 degrees are counted (flip_share), not averaged
  length_m            raw box length
  speed_mps           speed after our smoothing (womdcut.kinematics.smooth of each whole segment)
  acc_long_mps2       longitudinal acceleration, Kinematics.acc along Kinematics.vel (both speeds >= V_HEADING)
  v_across_mps        across component of Kinematics.vel_wide, the velocity that sets the onset of a lane change
Bands: distance of the vehicle's box centre from the SDC's (mean of the two boxes; upper end excluded; the farthest
vehicles of WOMD are about 80 m away). Motion: moving = mean smoothed speed of the two >= MOVING, fast >= FAST;
moving_full_window = moving, and all states of the widest smoothing window (+-1.2 s) are valid in both, so that the
smoothed quantities are not extrapolated at the end of a track, where their errors are several times larger.
Per table and band:
  steps, vehicles, pairs, equal_share (box centres equal up to storage and rounding, i.e. within SAME_TOL), flip_share,
  and per difference n, mean, and as [estimate, lower, upper]: sd (about the mean), robust_sd (1.4826 MAD), p95_abs
  (95th percentile of the absolute difference), lag1s_autocorr (correlation of the difference with its value 1 s later
  on the same pair of tracks; the first step decides the band) and lag1s_autocorr_clipped (the same after clipping at
  +-CLIP robust SD around the median: single jumps dominate the plain one). The intervals are 95% percentile intervals
  of a bootstrap that draws PAIRS of segments with replacement; steps of one track are far from independent.

Kinds of pairs. "same": at least SAME_SHARE of the matched vehicle-steps have equal boxes; "separate": fewer. The
shares fall into two groups with nothing in between (pairs.equal_share_sorted).

Presence. One-sided = a vehicle-step at a shared step that has no match in the other segment. Per band:
share_one_sided = one-sided / (matched + one-sided) and p_absent = one-sided / (2 matched + one-sided), the chance that a
vehicle-step present in one segment is absent from the other; split by the time to the nearest end of either segment
(interior: at least EDGE_S) and into tracks never matched and tracks matched at other steps.

Lane changes. Valid events (womdcut.events) of vehicles other than the SDC whose crossing t_x lies in the shared time.
found: the matched track(s) in the other segment have a switch to the same side with t_x within EVENT_TOL; found_valid:
that switch is valid too. An event closer than about 1 s to an end of the shared time cannot meet the dwell criterion in
both segments, hence the split by margin. Differences in t_on and t_x (b minus a) are given for events valid in both,
one row per event. THE COUNTS ARE SMALL: they show that events are not lost inside the shared time, not a rate by band.

Within one segment (evidence on errors that both segments share)
  length_drift   moving vehicles that come within NEAR_REF of the SDC: box length minus the track's median length within
                 NEAR_REF, by band, and its autocorrelation (clipped as above). A rigid vehicle has one length, so this
                 is a size error that depends on the view.
  roughness      robust SD of raw minus smoothed position, along and across: all fast noise of a track, whether both
                 segments share it or not (it includes fast true motion, so it is an upper bound).
  gap_share      share of invalid steps inside a track's span (first to last valid step), by band.
label_versions compares the two segments of a pair: see label_versions().

Error model (error_model): a PROPOSAL, to be settled before the plan is frozen; HOW_TO_APPLY and REASONING (also in the
JSON) say how it is meant. Per band and axis the error is a sum of independent parts: white noise, a fast and a slow
first-order autoregressive process (shares and time constants fitted to the autocorrelation of the differences,
fit_time_structure) and a smooth drift. Three levels:
  repeatability  SD of the differences of moving vehicles in the separate pairs / sqrt(2), no drift: the lower bound;
  published      white and fast noise raised to the roughness of single tracks, and a drift that brings the mean centre
                 error to the one published for the auto-labeller against human labels (Ettinger et al. 2021, Fig. 5),
                 spread over the distances like its loss of BEV IoU (Qi et al. 2021, Table 13);
  stress         published with twice the drift.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ellipe

from womdcut import drives, events, paths, splits, store
from womdcut import kinematics as km
from womdcut.scenario import FLAG_LEN_MISMATCH, ScenarioArrays, split_uid, wrap_angle

SPLIT = "training_20s"
MIN_SHARED = drives.MIN_MATCH     # shared instants of a pair (2 s), as deviation D2
GATE = 1.5                        # m, largest median distance of the two box centres of one vehicle
GATES = (0.75, 1.5, 3.0)          # m, gates of the sensitivity check
BANDS = (0.0, 15.0, 30.0, 45.0, 60.0, 80.0)
MOVING = events.MOVING            # m/s
FAST = 10.0                       # m/s
SAME_TOL = 2e-4                   # m, centres closer than this are equal up to the float32 storage
SAME_SHARE = 0.02                 # share of equal boxes that separates the two kinds of pairs
LAG_S, LAG_TOL = 1.0, 0.05        # s
CLIP = 3.0                        # robust SDs
EDGE_S = 2.0                      # s from an end of either segment
EVENT_TOL = 2.0                   # s
MARGINS = (0.0, 1.0, 3.0, np.inf)  # s, distance of t_x from the ends of the shared time
NEAR_REF = 20.0                   # m
DRIFT_S = 5.0                     # s, time constant of the drift of the levels "published" and "stress"
DRIFT_LAGS = (1.0, 3.0, 5.0)      # s
STRESS = 2.0                      # factor on the drift of the level "published"
ACF_LAGS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)   # s
DRAWS, SEED = 1000, 20261221
QUANTITIES = ("along_m", "across_m", "heading_rad", "length_m", "speed_mps", "acc_long_mps2", "v_across_mps")
STATS = ("sd", "robust_sd", "p95_abs", "lag1s_autocorr", "lag1s_autocorr_clipped")

# Published accuracy of the auto-labeller, vehicles, against the human labels of the Waymo Open Dataset (WOD), five
# segments, boxes with at least one lidar point. Fig. 5 of Ettinger et al. (ICCV 2021, arXiv:2104.10133): recall and
# box distance error. Table 13 of Qi et al. (CVPR 2021, arXiv:2103.05073): number of matched boxes and mean BEV IoU by
# distance. Both report the same boxes: 24146 / 25641 = 0.9350 / 0.9929.
PUBLISHED = {
    "sources": ["Ettinger et al. 2021, arXiv:2104.10133, Fig. 5 (recall, box distance error)",
                "Qi et al. 2021, arXiv:2103.05073, Table 13 (matched boxes and mean BEV IoU by distance)"],
    "offboard": {"recall": 0.9350, "mean_error_m": 0.1958, "sd_error_m": 0.2721},
    "human": {"recall": 0.9929, "mean_error_m": 0.1849, "sd_error_m": 0.2342},
    "onboard_baseline": {"recall": 0.8731, "mean_error_m": 0.2738, "sd_error_m": 0.3800},
    "distance_from_m": [0.0, 30.0, 50.0],
    "matched_boxes_human": [11543, 7963, 6135],
    "matched_boxes_auto": [11360, 7448, 5338],
    "bev_miou_auto": [0.9036, 0.8509, 0.8478],
}
_root = Path(__file__).resolve().parents[1]


# ---- pairs of segments --------------------------------------------------------------------------
def unique_steps(fp: np.ndarray) -> np.ndarray:
    """Steps whose fingerprint is non-zero and occurs once in the segment, ascending."""
    _, first, count = np.unique(fp, return_index=True, return_counts=True)
    steps = np.sort(first[count == 1])
    return steps[fp[steps] != 0]


def shared_steps(fp_a: np.ndarray, fp_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(steps of a, steps of b) at which the two segments show the same instant, in the order of a's steps."""
    ua, ub = unique_steps(fp_a), unique_steps(fp_b)
    _, ia, ib = np.intersect1d(fp_a[ua], fp_b[ub], assume_unique=True, return_indices=True)
    order = np.argsort(ua[ia])
    return ua[ia][order], ub[ib][order]


def overlapping(fps: dict[int, np.ndarray], min_shared: int = MIN_SHARED) -> list[tuple[int, int]]:
    """Pairs (smaller uid, larger uid) of segments that share at least `min_shared` instants (see shared_steps)."""
    if not fps:
        return []
    uids = sorted(fps)
    steps = [unique_steps(fps[u]) for u in uids]
    d = pd.DataFrame({"fp": np.concatenate([fps[u][s] for u, s in zip(uids, steps, strict=True)]),
                      "uid": np.repeat(uids, [s.size for s in steps])})
    d = d[d["fp"].duplicated(keep=False)]
    both = d.merge(d, on="fp")
    n = both[both["uid_x"] < both["uid_y"]].groupby(["uid_x", "uid_y"]).size()
    return [(int(a), int(b)) for a, b in n.index[n >= min_shared]]


def is_dev(uid: int) -> bool:
    split, shard, _ = split_uid(uid)
    return splits.is_dev(split, shard)


def dev_pairs() -> tuple[list[tuple[int, int]], int]:
    """The development pairs of training_20s, and the number of pairs dropped because of FLAG_LEN_MISMATCH."""
    fps = {u: f for u, f in drives.fingerprints(SPLIT).items() if is_dev(u)}
    index = store.read_index(SPLIT).select(["uid", "flags"]).to_pandas()
    bad = set(index.loc[(index["flags"] & FLAG_LEN_MISMATCH) != 0, "uid"].astype(int))
    found = overlapping(fps)
    kept = [p for p in found if not bad & set(p)]
    return kept, len(found) - len(kept)


@dataclass
class Segment:
    """One segment with what the comparison needs, for all its tracks and steps."""

    s: ScenarioArrays
    k: km.Kinematics
    t: np.ndarray          # float64 [T]        timestamps, s
    xy: np.ndarray         # float64 [N, T, 2]  raw box centre in the global frame, m
    heading: np.ndarray    # float64 [N, T]     raw box heading, rad
    length: np.ndarray     # float64 [N, T]     raw box length, m
    a_long: np.ndarray     # float64 [N, T]     smoothed acceleration along the smoothed velocity, m/s^2 (NaN when slow)
    full: np.ndarray       # bool [N, T]        all states of the wide smoothing window (+-ACC_WINDOW steps) are valid
    vehicle: np.ndarray    # bool [N]           typed vehicle, the SDC excluded


def full_window(valid: np.ndarray, window: int = km.ACC_WINDOW) -> np.ndarray:
    """True where a state and its `window` neighbours on each side are all valid (never within `window` of an end)."""
    n = 2 * window + 1
    count = np.cumsum(np.pad(valid.astype(np.int64), ((0, 0), (1, 0))), axis=1)
    out = np.zeros(valid.shape, dtype=bool)
    if valid.shape[1] >= n:
        out[:, window:valid.shape[1] - window] = count[:, n:] - count[:, :-n] == n
    return out


def segment(s: ScenarioArrays) -> Segment:
    k = km.smooth(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        a_long = np.where(k.speed >= km.V_HEADING, (k.acc * k.vel).sum(-1) / k.speed, np.nan)
    vehicle = s.is_vehicle.copy()
    vehicle[s.sdc_track_index] = False
    return Segment(s=s, k=k, t=s.timestamps.astype(np.float64), xy=s.xyz[..., :2].astype(np.float64) + s.origin[:2],
                   heading=s.heading.astype(np.float64), length=s.size[..., 0].astype(np.float64), a_long=a_long,
                   full=full_window(s.valid), vehicle=vehicle)


@dataclass
class Overlap:
    """Two segments and their M shared steps; `a` starts first."""

    a: Segment
    b: Segment
    step_a: np.ndarray     # int64 [M]    steps of a, ascending
    step_b: np.ndarray     # int64 [M]    the same instants in b
    t: np.ndarray          # float64 [M]  time on a's clock, s
    offset: float          # a's clock minus b's clock, s (>= 0)
    edge: np.ndarray       # float64 [M]  time to the nearest end of either segment, s


def overlap(x: Segment, y: Segment) -> Overlap:
    step_x, step_y = shared_steps(x.s.fp_sdc, y.s.fp_sdc)
    offset = float(np.median(x.t[step_x] - y.t[step_y]))
    if offset < 0:
        x, y, step_x, step_y, offset = y, x, step_y, step_x, -offset
        order = np.argsort(step_x)
        step_x, step_y = step_x[order], step_y[order]
    ta, tb = x.t[step_x], y.t[step_y]
    edge = np.min([ta - x.t[0], x.t[-1] - ta, tb - y.t[0], y.t[-1] - tb], axis=0)
    return Overlap(a=x, b=y, step_a=step_x, step_b=step_y, t=ta, offset=offset, edge=edge)


def sdc_identity(o: Overlap) -> dict[str, float]:
    """Largest absolute differences of the SDC's stored state at the shared steps."""
    (sa, ia), (sb, ib) = ((g.s, g.s.sdc_track_index) for g in (o.a, o.b))
    za = sa.xyz[ia, o.step_a, 2].astype(np.float64) + sa.origin[2]
    zb = sb.xyz[ib, o.step_b, 2].astype(np.float64) + sb.origin[2]
    return {"xy_m": float(np.abs(o.a.xy[ia, o.step_a] - o.b.xy[ib, o.step_b]).max()),
            "heading_rad": float(np.abs(o.a.heading[ia, o.step_a] - o.b.heading[ib, o.step_b]).max()),
            "z_m": float(np.abs(za - zb).max()),
            "velocity_mps": float(np.abs(sa.vel[ia, o.step_a] - sb.vel[ib, o.step_b]).max()),
            "clock_s": float(np.ptp(o.t - o.b.t[o.step_b]))}


# ---- matching -----------------------------------------------------------------------------------
def match_tracks(xy_a: np.ndarray, ok_a: np.ndarray, xy_b: np.ndarray, ok_b: np.ndarray,
                 gate: float = GATE) -> np.ndarray:
    """One-to-one matching at every shared step (rule in the module docstring).

    xy_a [Na, M, 2], xy_b [Nb, M, 2]: box centres at the M shared steps in one frame; ok_a, ok_b: eligible and valid.
    Returns mate int64 [Na, M]: the track of b matched to track i of a at step m, -1 where there is none.
    """
    cand = []
    for i in np.flatnonzero(ok_a.any(axis=1)):
        both = ok_a[i] & ok_b                                          # [Nb, M]
        d = np.where(both, np.hypot(xy_a[i, :, 0] - xy_b[..., 0], xy_a[i, :, 1] - xy_b[..., 1]), np.inf)
        for j in np.flatnonzero((d <= gate).any(axis=1)):              # a median within the gate needs one such step
            med = float(np.median(d[j, both[j]]))
            if med <= gate:
                cand.append((med, -int(both[j].sum()), int(i), int(j)))
    mate = np.full(ok_a.shape, -1, dtype=np.int64)
    taken = np.zeros(ok_b.shape, dtype=bool)
    for _, _, i, j in sorted(cand):
        steps = ok_a[i] & ok_b[j] & (mate[i] < 0) & ~taken[j]
        mate[i, steps] = j
        taken[j, steps] = True
    return mate


def match(o: Overlap, gate: float = GATE) -> np.ndarray:
    """match_tracks for the vehicles of an overlap: mate [Na, M]."""
    a, b = o.a, o.b
    return match_tracks(a.xy[:, o.step_a], a.s.valid[:, o.step_a] & a.vehicle[:, None],
                        b.xy[:, o.step_b], b.s.valid[:, o.step_b] & b.vehicle[:, None], gate)


def vehicle_ids(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Label of the connected set of matched tracks each matched step (track i of a, track j of b) belongs to."""
    if i.size == 0:
        return np.zeros(0, dtype=np.int64)
    na, nb = int(i.max()) + 1, int(j.max()) + 1
    graph = coo_matrix((np.ones(i.size), (i, na + j)), shape=(na + nb, na + nb))
    return connected_components(graph, directed=False)[1][i].astype(np.int64)


# ---- differences and presence -------------------------------------------------------------------
def differences(o: Overlap, mate: np.ndarray) -> pd.DataFrame:
    """One row per matched vehicle-step: the differences b - a of the module docstring and their context (i, j tracks;
    vehicle; t, edge; dist, los = cosine between the heading and the line from the SDC to the vehicle; speed = mean of
    the two; flip, equal; full = full_window of both; track_length_m = difference of the tracks' median box lengths, the
    length womdcut uses; rough_* = raw minus smoothed position of each version)."""
    a, b = o.a, o.b
    i, m = np.nonzero(mate >= 0)
    j, ta, tb = mate[i, m], o.step_a[m], o.step_b[m]
    dh = wrap_angle(b.heading[j, tb] - a.heading[i, ta])
    flip = np.abs(dh) > 0.5 * np.pi
    axis = a.heading[i, ta] + np.where(flip, 0.0, 0.5 * dh)
    e, n = np.stack([np.cos(axis), np.sin(axis)], -1), np.stack([-np.sin(axis), np.cos(axis)], -1)

    def on(v: np.ndarray, u: np.ndarray) -> np.ndarray:
        return (v * u).sum(-1)

    pa, pb = a.xy[i, ta], b.xy[j, tb]
    d = pb - pa
    los = 0.5 * (pa + pb) - a.xy[a.s.sdc_track_index][ta]
    dist = np.hypot(los[:, 0], los[:, 1])
    ra = pa - a.s.origin[:2] - a.k.pos[i, ta]
    rb = pb - b.s.origin[:2] - b.k.pos[j, tb]
    dl = b.length[j, tb] - a.length[i, ta]
    return pd.DataFrame({
        "i": i, "j": j, "vehicle": vehicle_ids(i, j), "t": o.t[m], "edge": o.edge[m], "dist": dist,
        "los": on(los, e) / dist, "speed": 0.5 * (a.k.speed[i, ta] + b.k.speed[j, tb]), "flip": flip,
        "equal": np.hypot(d[:, 0], d[:, 1]) <= SAME_TOL, "full": a.full[i, ta] & b.full[j, tb],
        "track_length_m": b.k.length[j] - a.k.length[i],
        "along_m": on(d, e), "across_m": on(d, n), "heading_rad": np.where(flip, np.nan, dh), "length_m": dl,
        "speed_mps": b.k.speed[j, tb] - a.k.speed[i, ta], "acc_long_mps2": b.a_long[j, tb] - a.a_long[i, ta],
        "v_across_mps": on(b.k.vel_wide[j, tb] - a.k.vel_wide[i, ta], n),
        "rough_a_along": on(ra, e), "rough_b_along": on(rb, e), "rough_a_across": on(ra, n),
        "rough_b_across": on(rb, n)})


def one_sided(o: Overlap, mate: np.ndarray) -> pd.DataFrame:
    """One row per vehicle-step at a shared step without a match: side ("a" or "b", where it is present), track, dist,
    speed (smoothed), edge, ever (its track is matched at another shared step), other_type (an object that is not a
    vehicle lies within GATE of it in the other segment)."""
    a, b = o.a, o.b
    back = np.zeros((b.s.n_tracks, o.t.size), dtype=bool)
    i, m = np.nonzero(mate >= 0)
    back[mate[i, m], m] = True
    sdc = a.xy[a.s.sdc_track_index][o.step_a]
    out = []
    for side, g, steps, matched, h, other in (("a", a, o.step_a, mate >= 0, b, o.step_b),
                                              ("b", b, o.step_b, back, a, o.step_a)):
        k, u = np.nonzero(g.s.valid[:, steps] & g.vehicle[:, None] & ~matched)
        p = g.xy[k, steps[u]]
        strange = h.s.valid & ~h.s.is_vehicle[:, None]
        near = np.zeros(k.size, dtype=bool)
        for r in range(k.size):
            q = np.flatnonzero(strange[:, other[u[r]]])
            near[r] = bool(q.size and np.hypot(*(h.xy[q, other[u[r]]] - p[r]).T).min() <= GATE)
        out.append(pd.DataFrame({"side": side, "track": k, "dist": np.hypot(*(p - sdc[u]).T),
                                 "speed": g.k.speed[k, steps[u]], "edge": o.edge[u], "ever": matched.any(axis=1)[k],
                                 "other_type": near}))
    return pd.concat(out, ignore_index=True)


def presence_patterns(o: Overlap, mate: np.ndarray) -> dict[str, int]:
    """How alike the validity of the matched tracks is: tracks with a gap between their first and last common step, those
    whose gaps are the same steps in both; tracks that begin (end) more than 1 s inside the shared time in both, and
    those that do so at the same step. Per matched pair of tracks."""
    out = dict.fromkeys(("track_pairs", "with_gap", "same_gaps", "start_inside", "same_start", "end_inside",
                         "same_end"), 0)
    lag = round(1.0 / 0.1)
    for i in np.flatnonzero((mate >= 0).any(axis=1)):
        for j in np.unique(mate[i][mate[i] >= 0]):
            va, vb = o.a.s.valid[i, o.step_a], o.b.s.valid[j, o.step_b]
            both = np.flatnonzero(va & vb)
            ga, gb = ~va[both[0]:both[-1] + 1], ~vb[both[0]:both[-1] + 1]
            out["track_pairs"] += 1
            if ga.any() or gb.any():
                out["with_gap"] += 1
                out["same_gaps"] += int(np.array_equal(ga, gb))
            (sa, ea), (sb, eb) = ((int(np.flatnonzero(v)[0]), int(np.flatnonzero(v)[-1])) for v in (va, vb))
            if min(sa, sb) >= lag:
                out["start_inside"] += 1
                out["same_start"] += int(sa == sb)
            if max(ea, eb) < o.t.size - lag:
                out["end_inside"] += 1
                out["same_end"] += int(ea == eb)
    return out


# ---- statistics ---------------------------------------------------------------------------------
def robust_sd(x: np.ndarray) -> float:
    """1.4826 times the median absolute deviation from the median (NaN for no data)."""
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def clip_robust(x: np.ndarray, median: float, sd: float) -> np.ndarray:
    return np.clip(x, median - CLIP * sd, median + CLIP * sd)


def spread(x: np.ndarray, first: np.ndarray, later: np.ndarray) -> np.ndarray:
    """STATS of the differences x; first, later: the values of the steps that have a successor LAG_S later and of those
    successors."""
    if x.size < 3:
        return np.full(len(STATS), np.nan)
    med, rsd = float(np.median(x)), robust_sd(x)
    clipped = correlation(clip_robust(first, med, rsd), clip_robust(later, med, rsd)) if rsd > 0 else float("nan")
    return np.array([x.std(), rsd, np.quantile(np.abs(x), 0.95), correlation(first, later), clipped])


def lagged(track: np.ndarray, t: np.ndarray, lag: float = LAG_S, tol: float = LAG_TOL) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (first, later) of every two rows of one track whose times differ by `lag` within `tol`."""
    if track.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    code = np.unique(track, return_inverse=True)[1].astype(np.float64)
    span = float(np.ptp(t)) + 10.0 * (lag + 1.0)                       # keeps the tracks apart on one axis
    key = code * span + (t - t.min())
    order = np.argsort(key)
    key = key[order]
    at = np.searchsorted(key, key + lag - tol)
    ok = at < key.size
    ok[ok] = key[at[ok]] - key[ok] <= lag + tol
    return order[ok], order[at[ok]]


def cluster_draws(n: int, draws: int, seed: int = SEED) -> np.ndarray:
    """[draws, n] cluster indices drawn with replacement: the same draws for every statistic of one set of pairs."""
    return np.random.default_rng([seed, n]).integers(0, n, size=(draws, n))


def with_intervals(stat: Callable[..., np.ndarray], sets: Sequence[tuple[Sequence[np.ndarray], np.ndarray]],
                   draws: np.ndarray) -> np.ndarray:
    """[estimate, lower, upper] (rows) of the statistics (columns) that `stat` returns for the columns of all `sets`, with
    95% percentile intervals over the cluster draws. A set is (columns of equal length, cluster code 0..n-1 of their
    rows); different sets may have different lengths."""
    n = draws.shape[1]
    est = np.asarray(stat(*(c for cols, _ in sets for c in cols)), dtype=np.float64)
    split = []
    for cols, code in sets:
        order = np.argsort(code, kind="stable")
        cut = np.searchsorted(code[order], np.arange(n + 1))
        for c in cols:
            v = c[order]
            split.append([v[cut[q]:cut[q + 1]] for q in range(n)])
    boot = np.array([stat(*(np.concatenate([part[q] for q in draw]) for part in split)) for draw in draws],
                    dtype=np.float64).reshape(len(draws), est.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # a statistic that no draw defines
        lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return np.stack([est, lo, hi])


def table_cell(d: pd.DataFrame, col: str, draws: np.ndarray) -> dict:
    """STATS of one difference over the rows of `d` (columns pair = cluster code, track, t and `col`)."""
    d = d[np.isfinite(d[col].to_numpy())]
    x, pair = d[col].to_numpy(), d["pair"].to_numpy()
    first, later = lagged(d["track"].to_numpy(), d["t"].to_numpy())
    if x.size < 3:
        return {"n": int(x.size)}
    r = with_intervals(spread, [((x,), pair), ((x[first], x[later]), pair[first])], draws)
    return {"n": int(x.size), "mean": float(x.mean()), **{s: r[:, k].tolist() for k, s in enumerate(STATS)}}


def band_of(dist: np.ndarray) -> np.ndarray:
    """Index of the distance band, len(BANDS) - 1 beyond the last."""
    return np.digitize(dist, BANDS[1:])


def band_name(b: int) -> str:
    return f"{BANDS[b]:g}-{BANDS[b + 1]:g} m"


def difference_table(d: pd.DataFrame, n_pairs: int, draws: int, quantities: Sequence[str] = QUANTITIES) -> dict:
    """The table of the module docstring, by band. d["pair"]: 0..n_pairs-1, the clusters of the bootstrap."""
    out = {}
    index = cluster_draws(n_pairs, draws)
    band = band_of(d["dist"].to_numpy())
    for b in range(len(BANDS) - 1):
        g = d[band == b]
        out[band_name(b)] = {
            "steps": len(g), "vehicles": int(g[["pair", "vehicle"]].drop_duplicates().shape[0]),
            "pairs": int(g["pair"].nunique()), "equal_share": float(g["equal"].mean()) if len(g) else None,
            "flip_share": float(g["flip"].mean()) if len(g) else None,
            **{q: table_cell(g, q, index) for q in quantities}}
    return out


def presence_table(d: pd.DataFrame, alone: pd.DataFrame, n_pairs: int, draws: int) -> dict:
    """Matched and one-sided vehicle-steps by band (module docstring), from the rows of differences and one_sided."""
    index = cluster_draws(n_pairs, draws)
    band_m, band_o = band_of(d["dist"].to_numpy()), band_of(alone["dist"].to_numpy())

    def shares(m: np.ndarray, o: np.ndarray) -> np.ndarray:
        nm, no = float(m.sum()), float(o.sum())
        return np.array([no / (nm + no), no / (2.0 * nm + no)]) if nm + no else np.full(2, np.nan)

    out = {}
    for b in range(len(BANDS) - 1):
        g, o = d[band_m == b], alone[band_o == b]
        if len(g) + len(o) == 0:
            continue
        r = with_intervals(shares, [((np.ones(len(g)),), g["pair"].to_numpy()), ((np.ones(len(o)),), o["pair"].to_numpy())],
                           index)
        out[band_name(b)] = {"matched": len(g), "one_sided_earlier": int((o["side"] == "a").sum()),
                             "one_sided_later": int((o["side"] == "b").sum()),
                             "one_sided_track_never_matched": int((~o["ever"].astype(bool)).sum()),
                             "one_sided_other_type_there": int(o["other_type"].sum()),
                             "share_one_sided": r[:, 0].tolist(), "p_absent": r[:, 1].tolist()}
    return out


def by_time_from_end(d: pd.DataFrame, alone: pd.DataFrame) -> dict:
    """One-sided share and spread of the position differences by the time to the nearest end of either segment."""
    cuts = (0.0, 0.5, 1.0, 2.0, 5.0, np.inf)
    out = {}
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        g = d[(d["edge"] >= lo) & (d["edge"] < hi)]
        o = int(((alone["edge"] >= lo) & (alone["edge"] < hi)).sum())
        if len(g):
            out[f"{lo:g}-{hi:g} s"] = {
                "matched": len(g), "share_one_sided": o / (len(g) + o), "equal_share": float(g["equal"].mean()),
                "along_sd": float(g["along_m"].std(ddof=0)), "along_robust_sd": robust_sd(g["along_m"].to_numpy()),
                "across_sd": float(g["across_m"].std(ddof=0)), "across_robust_sd": robust_sd(g["across_m"].to_numpy())}
    return out


# ---- lane changes -------------------------------------------------------------------------------
def compare_events(o: Overlap, mate: np.ndarray, ev_a: list[dict], ev_b: list[dict]) -> pd.DataFrame:
    """One row per valid lane change of a matched or unmatched vehicle (not the SDC) whose t_x lies in the shared time, for
    each segment it is valid in: side ("a" / "b"), margin (s from t_x to the nearer end of the shared time), dist (m from
    the SDC), found, found_valid (module docstring), dt_x and dt_on = other segment minus this one (s; dt_on is NaN when
    either onset is censored, because t_on is NaN then)."""
    partners: dict[str, dict[int, set[int]]] = {"a": {}, "b": {}}
    i, m = np.nonzero(mate >= 0)
    for x, y in np.unique(np.stack([i, mate[i, m]], axis=1), axis=0) if i.size else ():
        partners["a"].setdefault(int(x), set()).add(int(y))
        partners["b"].setdefault(int(y), set()).add(int(x))
    lo, hi = float(o.t[0]), float(o.t[-1])
    shift = {"a": 0.0, "b": o.offset}                                 # adds up to a's clock
    rows = []
    for side, own, other, far in (("a", ev_a, ev_b, "b"), ("b", ev_b, ev_a, "a")):
        for e in own:
            t_x = e["t_x"] + shift[side]
            if not e["valid"] or e["is_sdc"] or not lo <= t_x <= hi:
                continue
            tracks = partners[side].get(int(e["track_index"]), set())
            near = [(abs(f["t_x"] + shift[far] - t_x), n) for n, f in enumerate(other)
                    if f["track_index"] in tracks and f["side"] == e["side"] and np.isfinite(f["t_x"])]
            near = [c for c in near if c[0] <= EVENT_TOL]
            f = other[min(near)[1]] if near else None
            rows.append({"side": side, "margin": min(t_x - lo, hi - t_x), "dist": e["sdc_dist_cutter_x"],
                         "found": f is not None, "found_valid": f is not None and bool(f["valid"]),
                         "dt_x": f["t_x"] + shift[far] - t_x if f is not None else np.nan,
                         "dt_on": f["t_on"] + shift[far] - e["t_on"] - shift[side] if f is not None else np.nan})
    return pd.DataFrame(rows, columns=["side", "margin", "dist", "found", "found_valid", "dt_x", "dt_on"])


def event_summary(e: pd.DataFrame) -> dict:
    """Counts by margin and by band, and the timing differences of the events valid in both segments."""
    def counts(g: pd.DataFrame) -> dict:
        return {"events": len(g), "pairs": int(g["pair"].nunique()), "found": int(g["found"].sum()),
                "found_valid": int(g["found_valid"].sum())}

    def timing(x: np.ndarray) -> dict:
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {"n": 0}
        return {"n": int(x.size), "mean_s": float(x.mean()), "sd_s": float(x.std()), "robust_sd_s": robust_sd(x),
                "median_abs_s": float(np.median(np.abs(x))), "max_abs_s": float(np.abs(x).max())}

    both = e[(e["side"] == "a") & e["found_valid"]]
    inside = e[e["margin"] >= MARGINS[1]]
    band = band_of(inside["dist"].to_numpy())
    return {"note": "small counts, clustered in few pairs: they show whether events are lost, not a rate; events are counted "
                    "once per segment in which they are valid; timing: one row per event valid in both",
            "all": counts(e), "distinct_events": len(e) - len(both),
            "by_margin": {f"{lo:g}-{hi:g} s": counts(e[(e["margin"] >= lo) & (e["margin"] < hi)])
                          for lo, hi in zip(MARGINS[:-1], MARGINS[1:], strict=True)},
            "by_band_margin_1s": {band_name(b): counts(inside[band == b]) for b in range(len(BANDS) - 1)},
            "t_x": timing(both["dt_x"].to_numpy()), "t_on": timing(both["dt_on"].to_numpy())}


# ---- evidence from single segments --------------------------------------------------------------
def length_drift(g: Segment) -> pd.DataFrame:
    """Box length minus the track's median length within NEAR_REF of the SDC, for every estimated step of the moving
    vehicles that have at least 5 steps there: track, t (s), dist, drift."""
    sdc = g.xy[g.s.sdc_track_index]
    rows = []
    for i in np.flatnonzero(g.vehicle):
        ok = g.s.valid[i] & g.k.ok[i]
        if ok.sum() < 20 or np.median(g.k.speed[i, ok]) < MOVING:
            continue
        dist = np.hypot(*(g.xy[i, ok] - sdc[ok]).T)
        length = g.length[i, ok]
        if (dist <= NEAR_REF).sum() >= 5:
            rows.append(pd.DataFrame({"track": i, "t": g.t[ok], "dist": dist,
                                      "drift": length - np.median(length[dist <= NEAR_REF])}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame({"track": [], "t": [], "dist": [], "drift": []})


def gap_steps(g: Segment) -> pd.DataFrame:
    """Every step between the first and the last valid step of every vehicle: dist (interpolated over gaps), missing."""
    sdc = g.xy[g.s.sdc_track_index]
    rows = []
    for i in np.flatnonzero(g.vehicle & g.s.valid.any(axis=1)):
        v = np.flatnonzero(g.s.valid[i])
        span = np.arange(v[0], v[-1] + 1)
        dist = np.hypot(*(g.xy[i, v] - sdc[v]).T)
        rows.append(pd.DataFrame({"dist": np.interp(span, v, dist), "missing": ~g.s.valid[i, span]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame({"dist": [], "missing": []})


def drift_summary(x: pd.DataFrame) -> dict | None:
    """Spread of the rows of length_drift of one band (columns seg, track, t, drift) and its autocorrelation, clipped at
    +-CLIP robust SD, at DRIFT_LAGS."""
    v = x["drift"].to_numpy()
    if v.size < 3:
        return None
    code = x.groupby(["seg", "track"]).ngroup().to_numpy()
    y = clip_robust(v, float(np.median(v)), robust_sd(v))
    at = [lagged(code, x["t"].to_numpy(), lag) for lag in DRIFT_LAGS]
    return {"steps": int(v.size), "vehicles": int(np.unique(code).size), "median_m": float(np.median(v)), "sd_m": float(v.std()),
            "robust_sd_m": robust_sd(v), "p95_abs_m": float(np.quantile(np.abs(v), 0.95)),
            "autocorr_clipped": {f"{lag:g} s": correlation(y[i], y[j]) for lag, (i, j) in zip(DRIFT_LAGS, at, strict=True)}}


def track_roughness(d: pd.DataFrame, axis: str) -> float:
    """Robust SD of raw minus smoothed position of single tracks along `axis`, both versions pooled."""
    return robust_sd(np.concatenate([d[f"rough_{v}_{axis}"].dropna().to_numpy() for v in "ab"]))


def within_segment_table(drift: pd.DataFrame, gaps: pd.DataFrame, d: pd.DataFrame) -> dict:
    """length_drift, gap_share and roughness of the module docstring, by band. d: rows of differences of moving vehicles."""
    out = {}
    bd, bg, bm = (band_of(x["dist"].to_numpy()) for x in (drift, gaps, d))
    for b in range(len(BANDS) - 1):
        out[band_name(b)] = {"length_drift": drift_summary(drift[bd == b]),
                             "gap_share": float(gaps.loc[bg == b, "missing"].mean()) if (bg == b).any() else None,
                             **{f"roughness_{ax}_m": track_roughness(d[bm == b], ax) for ax in ("along", "across")}}
    return out


def box_ends(d: pd.DataFrame) -> dict:
    """Robust SD of the difference in the position, along the vehicle, of the box end facing the SDC, of the centre and of
    the far end, for vehicles seen from behind or in front (|los| > 0.9): which end is the repeatable one."""
    g = d[(np.abs(d["los"]) > 0.9) & ~d["flip"]]
    band, sign = band_of(g["dist"].to_numpy()), np.sign(g["los"].to_numpy())
    along, half = g["along_m"].to_numpy(), 0.5 * g["length_m"].to_numpy()
    out = {}
    for b in range(len(BANDS) - 1):
        s = band == b
        away = sign[s] * along[s]
        out[band_name(b)] = {"steps": int(s.sum()), "near_end_m": robust_sd(along[s] - sign[s] * half[s]),
                             "centre_m": robust_sd(along[s]), "far_end_m": robust_sd(along[s] + sign[s] * half[s]),
                             "corr_centre_shift_away_half_length": correlation(
                                 clip_robust(away, np.median(away), robust_sd(away)) if away.size else away,
                                 clip_robust(half[s], np.median(half[s]), robust_sd(half[s])) if away.size else away)}
    return out


# ---- error model --------------------------------------------------------------------------------
def pooled_acf(d: pd.DataFrame, col: str, lags: Sequence[float] = ACF_LAGS) -> np.ndarray:
    """Autocorrelation of a difference at `lags` (s), pooled over the bands after dividing by each band's robust SD and
    clipping at +-CLIP."""
    d = d[np.isfinite(d[col].to_numpy())]
    band = band_of(d["dist"].to_numpy())
    x = d[col].to_numpy().copy()
    for b in np.unique(band):
        s = band == b
        x[s] = np.clip((x[s] - np.median(x[s])) / robust_sd(x[s]), -CLIP, CLIP)
    track, t = d["track"].to_numpy(), d["t"].to_numpy()
    out = []
    for lag in lags:
        first, later = lagged(track, t, lag)
        out.append(correlation(x[first], x[later]))
    return np.array(out)


def time_structure(p: Sequence[float], tau: np.ndarray) -> np.ndarray:
    """Autocorrelation at tau (s) of white noise (share 1 - fast - slow) plus two exponentials; p = (fast, t_fast, slow,
    t_slow)."""
    fast, t_fast, slow, t_slow = p
    tau = np.abs(np.asarray(tau, dtype=np.float64))
    return np.where(tau == 0.0, 1.0, fast * np.exp(-tau / t_fast) + slow * np.exp(-tau / t_slow))


def fit_time_structure(lags: Sequence[float], acf: Sequence[float]) -> dict[str, float]:
    """Least-squares fit of time_structure to an autocorrelation function: shares of the variance and time constants (s).
    The time constant of the slow part is bounded by 20 s, the length of a segment."""
    lags, acf = np.asarray(lags, dtype=np.float64), np.asarray(acf, dtype=np.float64)
    fit = least_squares(lambda p: time_structure(p, lags) - acf, [0.4, 0.4, 0.4, 8.0],
                        bounds=([0.0, 0.05, 0.0, 2.0], [1.0, 2.0, 1.0, 20.0]))
    fast, t_fast, slow, t_slow = (float(v) for v in fit.x)
    return {"white": max(0.0, 1.0 - fast - slow), "fast": fast, "t_fast_s": t_fast, "slow": slow, "t_slow_s": t_slow,
            "rms_misfit": float(np.sqrt(np.mean(fit.fun ** 2)))}


def filter_weights(bandwidth: float, window: int, order: int) -> np.ndarray:
    """Weights [2 window + 1] with which womdcut.kinematics.local_quadratic forms the value (order 0), the first (1) or the
    second derivative (2) at the middle of a regular 0.1 s grid: its answers to unit impulses."""
    n = 2 * window + 1
    t = 0.1 * np.arange(n)
    c = km.local_quadratic(t, np.eye(n)[..., None], np.ones((n, n), dtype=bool), bandwidth, window)[order]
    return c[:, window, 0] * (2.0 if order == 2 else 1.0)


def smoothing_filters() -> dict[str, np.ndarray]:
    """The linear filters behind the smoothed quantities: speed_mps (Kinematics.vel), acc_long_mps2 (.acc),
    v_across_mps (.vel_wide) and roughness_m (raw minus smoothed position)."""
    rough = -filter_weights(km.BANDWIDTH, km.WINDOW, 0)
    rough[km.WINDOW] += 1.0
    return {"speed_mps": filter_weights(km.BANDWIDTH, km.WINDOW, 1),
            "acc_long_mps2": filter_weights(km.ACC_BANDWIDTH, km.ACC_WINDOW, 2),
            "v_across_mps": filter_weights(km.ACC_BANDWIDTH, km.ACC_WINDOW, 1), "roughness_m": rough}


def part_acfs(structure: dict[str, float]) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Autocorrelation functions of the parts of an error: white; fast and slow, first-order autoregressive; drift, two
    first-order filters in series with time constant DRIFT_S (smooth, so it adds no fast noise)."""
    return {"white": lambda tau: (tau == 0.0).astype(np.float64),
            "fast": lambda tau: np.exp(-tau / structure["t_fast_s"]),
            "slow": lambda tau: np.exp(-tau / structure["t_slow_s"]),
            "drift": lambda tau: (1.0 + tau / DRIFT_S) * np.exp(-tau / DRIFT_S)}


def propagate(sd: dict[str, float], acfs: dict[str, Callable[[np.ndarray], np.ndarray]], weights: np.ndarray) -> float:
    """SD of the output of the filter `weights` for a position error that is the sum of independent parts with the given
    SDs and autocorrelation functions, on the 0.1 s grid."""
    n = weights.size
    lag = 0.1 * np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return float(np.sqrt(sum(v * v * (weights @ acfs[k](lag) @ weights) for k, v in sd.items())))


def mean_length_of_error(ratio: float) -> float:
    """Mean of sqrt(x^2 + y^2) for independent normal x with SD 1 and y with SD `ratio` <= 1."""
    return float(np.sqrt(2.0 / np.pi) * ellipe(1.0 - ratio * ratio))


def published_by_band() -> list[dict]:
    """Per band: the published mean centre error (m), scaled with distance like the loss of BEV IoU, and the bounds of the
    share of vehicle boxes the auto-labeller misses. A band that spans two published distance classes gets their mean
    weighted by the length it covers of each.

    Misses: of the labelled boxes, `human` were matched by a human re-labelling and `auto` by the auto-labeller, by
    distance; the total number of labelled boxes follows from the overall recall (human / 0.9929). The boxes humans missed
    may lie in any distance class, so the recall of a class lies between auto / (human + all missed) and auto / human."""
    human, auto = (np.array(PUBLISHED[f"matched_boxes_{k}"], dtype=np.float64) for k in ("human", "auto"))
    loss = 1.0 - np.array(PUBLISHED["bev_miou_auto"])
    error = PUBLISHED["offboard"]["mean_error_m"] * loss / np.average(loss, weights=auto)
    missed = human.sum() / PUBLISHED["human"]["recall"] - human.sum()
    low, high = 1.0 - auto / human, 1.0 - auto / (human + missed)
    edges = [*PUBLISHED["distance_from_m"], BANDS[-1]]
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        w = np.array([max(0.0, min(hi, e1) - max(lo, e0)) for e0, e1 in zip(edges[:-1], edges[1:], strict=True)])
        w /= w.sum()
        out.append({"mean_error_m": float(w @ error), "p_missed": [float(w @ low), float(w @ high)]})
    return out


def rate_profile() -> dict | None:
    """The odds ratios of a cut-in onset by distance band against 0-30 m (human followers, development subset) that
    scripts/s46_dev_cutin_checks.py has written, or None. Read, not recomputed."""
    path = _root / "results" / "dev" / "cutin_checks.json"
    if not path.exists():
        return None
    g = json.loads(path.read_text())["gradient"]
    return {k: g[k]["odds_ratio_vs_0_30"] for k in ("30-60 m", "60-100 m")}


def error_parts(sd: float, structure: dict[str, float], fast_scale: float = 1.0, total: float = 0.0) -> dict[str, float]:
    """SDs (m) of the parts of an error: `sd` split by the shares of `structure`, the white and the fast part times
    `fast_scale`, and a drift that brings the whole up to `total` (0 when it is there already)."""
    parts = {"white": fast_scale * sd * np.sqrt(structure["white"]), "fast": fast_scale * sd * np.sqrt(structure["fast"]),
             "slow": sd * np.sqrt(structure["slow"])}
    missing = total * total - sum(v * v for v in parts.values())
    return {k: float(v) for k, v in {**parts, "drift": np.sqrt(max(0.0, missing))}.items()}


def vehicle_lengths(d: pd.DataFrame) -> dict:
    """Spread of the difference in the tracks' median box length, one value per matched pair of tracks, by the band of its
    median distance."""
    g = d.groupby("track").agg(dist=("dist", "median"), diff=("track_length_m", "first"))
    band = band_of(g["dist"].to_numpy())
    out = {}
    for b in range(len(BANDS) - 1):
        x = g.loc[band == b, "diff"].to_numpy()
        out[band_name(b)] = {"tracks": int(x.size), "sd_m": float(x.std()) if x.size else None, "robust_sd_m": robust_sd(x)}
    return out


def fast_noise_scale(d: pd.DataFrame, axis: str) -> float:
    """How much rougher the single tracks are than the repeatability shows: robust SD of raw minus smoothed position of
    single tracks / (that of the difference between the versions / sqrt(2)), at least 1. Fast noise that both versions
    share cancels in the difference."""
    diff = (d[f"rough_b_{axis}"] - d[f"rough_a_{axis}"]).dropna().to_numpy()
    return max(1.0, track_roughness(d, axis) * np.sqrt(2.0) / robust_sd(diff))


def correlation_time(rho: float) -> float | None:
    """Time constant (s) of a first-order autoregressive process with the autocorrelation rho at LAG_S."""
    return float(-LAG_S / np.log(rho)) if 0.0 < rho < 1.0 else None


def upper_miss(b: int, profile: dict | None) -> float | None:
    """1 - the odds ratio of the rate profile for band b (0 within 30 m, its reference), the plan's upper bound of the
    share of lane changes missed."""
    if profile is None:
        return None
    if BANDS[b + 1] <= 30.0:
        return 0.0
    return 1.0 - profile["30-60 m" if BANDS[b + 1] <= 60.0 else "60-100 m"]


def smoothed_errors(parts: dict[str, dict[str, float]], acfs: dict) -> dict[str, float]:
    """SDs of the errors of the smoothed speed, longitudinal acceleration and lateral velocity that follow from the
    position errors parts["along"] and parts["across"] (SDs by part) through womdcut.kinematics."""
    f = smoothing_filters()
    return {q: propagate(parts[ax], acfs[ax], f[q]) for q, ax in SMOOTHED.items()}


def band_model(cell: dict, full: dict, d: pd.DataFrame, published: dict, structure: dict, acfs: dict) -> dict:
    """The three levels of one band and the check of its time structure. cell, full: the band in the tables of all moving
    steps and of those with full smoothing windows; d: the rows behind `cell`; published: published_by_band() of the band."""
    low = {ax: np.array(cell[f"{ax}_m"]["sd"]) / np.sqrt(2.0) for ax in structure}
    scale = {ax: fast_noise_scale(d, ax) for ax in structure}
    ratio = min(1.0, float(low["across"][0] / low["along"][0]))
    along = published["mean_error_m"] / mean_length_of_error(ratio)
    total = {"along": along, "across": ratio * along}
    base = {ax: error_parts(float(low[ax][0]), structure[ax]) for ax in structure}
    high = {ax: error_parts(float(low[ax][0]), structure[ax], scale[ax], total[ax]) for ax in structure}
    levels = {"repeatability": base, "published": high,
              "stress": {ax: {**v, "drift": STRESS * v["drift"]} for ax, v in high.items()}}
    out = {}
    for level, parts in levels.items():
        sd = {ax: float(np.sqrt(sum(v * v for v in x.values()))) for ax, x in parts.items()}
        out[level] = {**{f"sd_{ax}_m": v for ax, v in sd.items()}, "rms_centre_error_m": float(np.hypot(*sd.values())),
                      "lag1s_autocorr": {ax: sum(v * v * float(acfs[ax][k](np.array(LAG_S))) for k, v in x.items()) / sd[ax] ** 2
                                         for ax, x in parts.items()},
                      "parts_sd_m": parts, "smoothed_error_sd": smoothed_errors(parts, acfs)}
    out["repeatability"]["interval_sd_m"] = {ax: v[1:].tolist() for ax, v in low.items()}
    out["repeatability"]["robust_sd_m"] = {ax: cell[f"{ax}_m"]["robust_sd"][0] / np.sqrt(2.0) for ax in structure}
    out["fast_noise_scale"] = scale
    out["correlation_time_s"] = {ax: correlation_time(cell[f"{ax}_m"]["lag1s_autocorr_clipped"][0]) for ax in structure}
    same = {ax: error_parts(full[f"{ax}_m"]["sd"][0] / np.sqrt(2.0), structure[ax]) for ax in structure}
    model = smoothed_errors(same, acfs)
    out["check_full_window"] = {q: {"model": model[q], "observed": full[q]["sd"][0] / np.sqrt(2.0)} for q in SMOOTHED}
    return out


def single_process(acf: np.ndarray, structure: dict[str, float], axis: str) -> dict | None:
    """What a simpler model costs: SDs of the smoothed quantities of `axis` when its error is ONE first-order
    autoregressive process with the autocorrelation at LAG_S, relative to those of the sum of parts; and its time constant."""
    t = correlation_time(float(np.interp(LAG_S, ACF_LAGS, acf)))
    if t is None:
        return None
    unit, acfs, f = error_parts(1.0, structure), part_acfs(structure), smoothing_filters()
    return {"correlation_time_s": t, **{q: propagate({"one": 1.0}, {"one": lambda tau: np.exp(-tau / t)}, f[q])
                                        / propagate(unit, acfs, f[q]) for q, ax in SMOOTHED.items() if ax == axis}}


def error_model(table: dict, full: dict, moving: pd.DataFrame, presence: dict, single: dict) -> dict:
    """The proposal for the TGSIM bench. table: difference_table of the moving vehicles of the separate pairs; full: the
    same for their steps with full smoothing windows; moving: the rows behind `table`; presence: presence_table of the
    interior steps of the separate pairs; single: within_segment_table."""
    acf = {ax: pooled_acf(moving, f"{ax}_m") for ax in ("along", "across")}
    structure = {ax: fit_time_structure(ACF_LAGS, v) for ax, v in acf.items()}
    acfs = {ax: part_acfs(v) for ax, v in structure.items()}
    published, profile, lengths = published_by_band(), rate_profile(), vehicle_lengths(moving)
    band = band_of(moving["dist"].to_numpy())
    rows = {}
    for b in range(len(BANDS) - 1):
        name, d = band_name(b), moving[band == b]
        if not all("sd" in x[name][q] for x in (table, full) for q in ("along_m", *SMOOTHED)):
            continue                                                   # a band with fewer than 3 steps has no model
        rows[name] = {"mean_distance_m": float(d["dist"].mean()),
                      **band_model(table[name], full[name], d, published[b], structure, acfs)}
        drift = single[name]["length_drift"]
        rows[name]["repeatability"].update(sd_length_m=lengths[name]["robust_sd_m"] / np.sqrt(2.0),
                                           p_absent=presence.get(name, {}).get("p_absent"))
        for level in ("published", "stress"):
            rows[name][level].update(sd_length_m=drift["robust_sd_m"] if drift else None,
                                     p_absent_bounds=published[b]["p_missed"])
        rows[name]["published"]["mean_centre_error_m"] = published[b]["mean_error_m"]
        rows[name]["p_lane_change_missed_upper"] = upper_miss(b, profile)
    return {"status": "proposal for prereg/EXTERNAL_PLAN.md section 4; to be settled by the authors before the freeze",
            "bands": rows, "time_structure": structure, "drift_time_constant_s": DRIFT_S,
            "acf": {"lags_s": list(ACF_LAGS), **{ax: v.tolist() for ax, v in acf.items()}},
            "single_process_error_over_model": {ax: single_process(v, structure[ax], ax) for ax, v in acf.items()},
            "vehicle_length_difference": lengths, "published_accuracy": PUBLISHED,
            "cut_in_onset_odds_ratio_vs_0_30_m": profile, "how_to_apply": HOW_TO_APPLY, "reasoning": REASONING}


SMOOTHED = {"speed_mps": "along", "acc_long_mps2": "along", "v_across_mps": "across"}   # quantity: axis of its error

HOW_TO_APPLY = [
    "womdcut/vantage.py applies the level published (V1, V2 and V3b of its docstring); tests/test_vantage.py compares it with "
    "the numbers of this file. Use it rather than the table by hand.",
    "The errors go on every vehicle except the pseudo-SDC, which keeps its exact pose; draws are independent between "
    "vehicles. They are added to the raw positions, before womdcut.kinematics: the errors of speed, acceleration, lateral "
    "velocity and lane association then follow. smoothed_error_sd gives their size inside a track; in its first and last "
    "three steps they are two to four times larger.",
    "Along and across the heading, the parts of parts_sd_m are summed: white noise; fast and slow, first-order "
    "autoregressive with t_fast_s and t_slow_s; drift, white noise through two first-order filters in series, "
    "autocorrelation (1 + tau/T) exp(-tau/T) with T = drift_time_constant_s. Every part has unit variance from the first "
    "step on (a drift that starts at zero has 28% of its SD after 2.5 s) and is multiplied by its SD, interpolated linearly "
    "in the true distance to the pseudo-SDC between the mean_distance_m of the bands, constant beyond the first and last.",
    "Box length: one draw per vehicle times sd_length_m. The centre stays: parts_sd_m holds the whole error of the position. "
    "Heading, width and height are left without errors.",
    "Absence: p_absent_bounds is a share of time, interpolated like the SDs. How long an absence lasts is not published; "
    "vantage.ABSENT_MEAN_S follows from the gaps in WOMD's tracks. An absent follower hands its place to the next vehicle; "
    "the pseudo-SDC is never absent. Vehicles farther than tgsim.RECORD_M (78 m) are not seen.",
    "The level published reproduces the published mean error, not its spread (SD 0.14 m against 0.27 m); the level stress "
    "covers the spread. Under repeatability alone a statement on what measurement can explain would be too easy to reach.",
    "p_lane_change_missed_upper is an upper bound for lane changes missed although the vehicle is present. The overlapping "
    "segments give no support for such misses (lane_changes); the bench does not use it.",
]
REASONING = [
    "The plan takes the errors from vehicles 'tracked independently in two overlapping WOMD segments'. The pairs do not "
    "offer that: all rest on the same sensor data, most even on the same labelling, and the two label sets agree on the "
    "presence of the vehicles frame by frame. The repeatability is therefore a lower bound for the position error and "
    "says nothing about missed vehicles.",
    "SDs of differences are divided by sqrt(2), as if both versions had the same error. The plain SD is used, not the robust "
    "one, so that the heavy tails count; a normal model still lacks the rare large jumps.",
    "The autocorrelation of the differences is not that of one process: it falls to about 0.7 within 0.1 s and is still "
    "about 0.2 after 5 s. Fast noise drives the errors of speed and acceleration, slow error those of gaps, so both parts "
    "are modelled. The time constant of the slow part is weakly determined (tracks are shorter than 20 s). "
    "check_full_window compares the resulting errors of the smoothed quantities with the observed ones.",
    "Fast noise common to both versions cancels in the difference but is visible in single tracks; the levels published and "
    "stress therefore scale the white and the fast part to the roughness of single tracks (fast_noise_scale), which also "
    "contains real motion.",
    "Total error: the paper that introduces WOMD gives the distance error of the auto-labeller's vehicle boxes against human "
    "labels (published_accuracy: mean and SD). It contains the error of the human labels and possibly the height, and two "
    "human labellings differ by almost as much, so it is an upper estimate of the typical error; but the published errors "
    "have a heavier tail than a normal model with the same mean, which the level stress covers. The errors of the TGSIM "
    "positions themselves are part of the clean run and concern all vehicles alike.",
    "By distance only the loss of BEV IoU is published; the mean error is spread in proportion to it. The split between along "
    "and across follows the repeatability.",
    "The missing error is given to a smooth drift, because fast noise of that size would show in the tracks. That errors of "
    "the view persist for seconds is seen in the box length, which drifts away from its near-range value with distance "
    "(within_segment_moving.length_drift). A longer time constant means smaller errors of speed and the same errors of gaps.",
    "p_absent_bounds: share of human-labelled vehicle boxes with at least one lidar point that the auto-labeller misses, "
    "derived from the matched boxes by distance; bounds, because the distances of the boxes missed by humans are not "
    "published. Vehicles without any lidar point are not counted there. How long an absence lasts is not published.",
    "p_lane_change_missed_upper: 1 - odds ratio of a cut-in onset by distance from the SDC among human drivers (development "
    "subset, scripts/s46_dev_cutin_checks.py); it mixes detection with behaviour and traffic near the SDC.",
]


# ---- run ----------------------------------------------------------------------------------------
def provenance() -> dict:
    """scripts/s23_stitch_validation.provenance() plus the sha256 of this file."""
    spec = importlib.util.spec_from_file_location("s23", _root / "scripts" / "s23_stitch_validation.py")
    s23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s23)
    p = s23.provenance()
    me = Path(__file__).resolve()
    p["sha256"][me.relative_to(_root).as_posix()] = hashlib.sha256(me.read_bytes()).hexdigest()
    return p


def rounded(x, digits: int = 4):
    """`x` with every float rounded to `digits` significant digits (NaN and infinities become None)."""
    if isinstance(x, dict):
        return {str(k): rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [rounded(v, digits) for v in x]
    if isinstance(x, bool | np.bool_):
        return bool(x)
    if isinstance(x, int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        return float(f"{x:.{digits}g}") if np.isfinite(x) else None
    return x


def to_json(x: dict) -> str:
    """JSON of the rounded result, indented by 1, with innermost lists of numbers on one line."""
    text = json.dumps(rounded(x), indent=1)
    return re.sub(r"\[\n\s+([-0-9.eEnul,\s]+?)\n\s*\]", lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text) + "\n"


@dataclass
class Tables:
    """What the pairs contribute, one row per item; `pair` numbers the pairs in the order of dev_pairs()."""

    pairs: list[dict]          # one per pair: uids, shared steps, clock offset, sdc_identity, presence_patterns
    d: pd.DataFrame            # differences(), with pair and track (one code per matched pair of tracks)
    alone: pd.DataFrame        # one_sided()
    events: pd.DataFrame       # compare_events()
    drift: pd.DataFrame        # length_drift(), with seg (uid); every segment once
    gaps: pd.DataFrame         # gap_steps(); every segment once
    gates: list[dict]          # per pair and gate of GATES: matched and one-sided steps, along_m of the moving vehicles


def stack(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The rows of all frames; frames without rows are skipped, so that they do not change the types of the columns."""
    return pd.concat([f for f in frames if len(f)] or frames[:1], ignore_index=True)


def collect(pairs: Sequence[tuple[int, int]], load: Callable[[int], ScenarioArrays]) -> Tables:
    """Compare the segments of every pair; `load(uid)` returns the scenario with its map."""
    out: dict[str, list] = {k: [] for k in ("pairs", "d", "alone", "events", "drift", "gaps", "gates")}
    seen: set[int] = set()
    for n, (x, y) in enumerate(pairs):
        o = overlap(segment(load(x)), segment(load(y)))
        mate = match(o)
        out["d"].append(differences(o, mate).assign(pair=n))
        out["alone"].append(one_sided(o, mate).assign(pair=n))
        found = [events.scenario_events(g.s)[0] for g in (o.a, o.b)]
        out["events"].append(compare_events(o, mate, *found).assign(pair=n))
        for gate in GATES:
            m = match(o, gate)
            out["gates"].append({"pair": n, "gate_m": gate, "matched": int((m >= 0).sum()), "one_sided": len(one_sided(o, m)),
                                 "along": at_least(differences(o, m), MOVING)["along_m"].to_numpy()})
        for g in (o.a, o.b):
            if g.s.uid not in seen:
                seen.add(g.s.uid)
                out["drift"].append(length_drift(g).assign(seg=g.s.uid))
                out["gaps"].append(gap_steps(g))
        out["pairs"].append({"uid_earlier": int(o.a.s.uid), "uid_later": int(o.b.s.uid), "shared_steps": int(o.t.size),
                             "clock_offset_s": o.offset, "sdc_identity": sdc_identity(o),
                             "patterns": presence_patterns(o, mate),
                             "max_id_per_track": [float(g.s.object_id.max() / g.s.n_tracks) for g in (o.a, o.b)]})
    d = stack(out["d"])
    d["track"] = d.groupby(["pair", "i", "j"]).ngroup()
    return Tables(pairs=out["pairs"], d=d, gates=out["gates"],
                  **{k: stack(out[k]) for k in ("alone", "events", "drift", "gaps")})


def kinds(d: pd.DataFrame, n_pairs: int) -> np.ndarray:
    """"same" or "separate" for every pair (Kinds of pairs in the module docstring)."""
    share = d.groupby("pair")["equal"].mean().reindex(range(n_pairs), fill_value=0.0).to_numpy()
    return np.where(share >= SAME_SHARE, "same", "separate")


def subset(x: pd.DataFrame, members: np.ndarray) -> pd.DataFrame:
    """The rows of the pairs `members` (ascending), with the pairs renumbered 0..len(members)-1."""
    code = np.full(int(max(members.max(initial=-1), x["pair"].max() if len(x) else -1)) + 1, -1)
    code[members] = np.arange(members.size)
    new = code[x["pair"].to_numpy(dtype=np.int64)]
    return x[new >= 0].assign(pair=new[new >= 0])


def label_versions(t: Tables, kind: np.ndarray) -> dict:
    """Signs that the two segments of a separate pair were labelled by different versions of the pipeline: the roughness
    of the moving vehicles' tracks (robust SD of raw minus smoothed position along the vehicle) in the two segments, and
    the largest object id divided by the number of tracks (near 1 when ids were counted from the start of the segment,
    large when they were counted over a longer drive). Pairs with fewer than 100 moving steps are left out."""
    moving = t.d[t.d["speed"] >= MOVING]
    out = {}
    for k in ("same", "separate"):
        agree, ratio, ids, n = 0, [], [], 0
        for q in np.flatnonzero(kind == k):
            g = moving[moving["pair"] == q]
            ra, rb = (robust_sd(g[f"rough_{v}_along"].dropna().to_numpy()) for v in "ab")
            ia, ib = t.pairs[q]["max_id_per_track"]
            if len(g) < 100 or not (ra > 0 and rb > 0):
                continue
            n += 1
            low, high = (ra, rb) if ia < ib else (rb, ra)
            agree += int(low > high)
            ratio.append(low / high)
            ids.append((min(ia, ib), max(ia, ib)))
        out[k] = {"pairs": n, "median_id_ratio_smaller_and_larger": np.median(ids, axis=0).tolist() if ids else None,
                  "segment_with_the_smaller_id_ratio_is_rougher": agree,
                  "median_roughness_ratio_smaller_over_larger_id_ratio": float(np.median(ratio)) if ratio else None}
    return out


def at_least(x: pd.DataFrame, speed: float) -> pd.DataFrame:
    return x[x["speed"] >= speed]


def describe_pairs(t: Tables, kind: np.ndarray) -> dict:
    """The pairs: counts by kind, overlap, shares of equal boxes, the identity of the SDC, and one entry per pair."""
    share = t.d.groupby("pair")["equal"].mean().reindex(range(len(t.pairs))).to_numpy()
    steps = [p["shared_steps"] for p in t.pairs]
    return {"n": len(t.pairs), "kinds": {k: int((kind == k).sum()) for k in ("separate", "same")},
            "segments": len({u for p in t.pairs for u in (p["uid_earlier"], p["uid_later"])}),
            "shared_steps_quantiles_0_25_50_75_100": np.quantile(steps, [0, .25, .5, .75, 1]).tolist(),
            "equal_share_sorted": np.sort(share).tolist(),
            "sdc_largest_difference": {k: max(p["sdc_identity"][k] for p in t.pairs) for k in t.pairs[0]["sdc_identity"]},
            "list": [{**{k: v for k, v in p.items() if k not in ("sdc_identity", "patterns")}, "kind": str(kind[q]),
                      "equal_share": float(share[q]), "matched_steps": int((t.d["pair"] == q).sum())}
                     for q, p in enumerate(t.pairs)]}


def describe_matching(t: Tables, kind: np.ndarray) -> dict:
    """Size of the matching, median distance of the matched pairs of tracks, and the results under other gates."""
    distance = pd.Series(np.hypot(t.d["along_m"], t.d["across_m"])).groupby(t.d["track"]).median()
    gates = {}
    for gate in GATES:
        rows = [g for g in t.gates if g["gate_m"] == gate]
        x = np.concatenate([np.zeros(0), *(g["along"] for g in rows if kind[g["pair"]] == "separate")])
        gates[f"{gate:g} m"] = {"matched": sum(g["matched"] for g in rows), "one_sided": sum(g["one_sided"] for g in rows),
                                "separate_moving_along_sd_m": float(x.std()) if x.size else None}
    return {"gate_m": GATE, "steps": len(t.d), "steps_beyond_the_last_band": int((t.d["dist"] >= BANDS[-1]).sum()),
            "pairs_of_tracks": int(t.d["track"].nunique()),
            "vehicles": int(t.d[["pair", "vehicle"]].drop_duplicates().shape[0]),
            "median_distance_m_quantiles_50_90_99_100": distance.quantile([.5, .9, .99, 1]).tolist(), "gate_sensitivity": gates}


def report(t: Tables, draws: int) -> dict:
    """Everything the JSON holds except the settings and the provenance."""
    kind = kinds(t.d, len(t.pairs))
    sets = {"all_pairs": np.arange(kind.size), "separate_pairs": np.flatnonzero(kind == "separate"),
            "same_pairs": np.flatnonzero(kind == "same")}
    diff: dict[str, dict] = {}
    presence: dict[str, dict] = {"one_sided_near_an_end": {f"within {s:g} s": float((t.alone["edge"] < s).mean())
                                                           for s in (1.0, 2.0)} if len(t.alone) else None}
    ends, patterns, lane_changes = {}, {}, {}
    for name, members in sets.items():
        n, d, alone = members.size, subset(t.d, members), subset(t.alone, members)
        if n == 0:
            continue
        diff[name] = {"all_vehicles": difference_table(d, n, draws), "moving": difference_table(at_least(d, MOVING), n, draws)}
        presence[name] = {"all_steps": presence_table(d, alone, n, draws),
                          "interior": presence_table(d[d["edge"] >= EDGE_S], alone[alone["edge"] >= EDGE_S], n, draws),
                          "moving": presence_table(at_least(d, MOVING), at_least(alone, MOVING), n, draws)}
        ends[name] = by_time_from_end(at_least(d, MOVING), at_least(alone, MOVING))
        patterns[name] = {k: int(sum(t.pairs[q]["patterns"][k] for q in members)) for k in t.pairs[0]["patterns"]}
        lane_changes[name] = event_summary(subset(t.events, members))
    single = within_segment_table(t.drift, t.gaps, at_least(t.d, MOVING))
    out = {"note": "development pairs of overlapping segments of training_20s; definitions in qc/womd_repeatability.py; "
                   "[estimate, lower, upper] = 95% bootstrap interval over pairs of segments",
           "pairs": describe_pairs(t, kind), "matching": describe_matching(t, kind),
           "distance_from_sdc_m_quantiles_50_90_99_100": np.quantile(
               t.gaps.loc[~t.gaps["missing"].astype(bool), "dist"], [.5, .9, .99, 1]).tolist(),
           "differences": diff, "presence": presence, "presence_patterns": patterns,
           "by_time_from_segment_end_moving": ends, "label_versions": label_versions(t, kind), "lane_changes": lane_changes,
           "within_segment_moving": single}
    if "separate_pairs" in diff:
        n, d = sets["separate_pairs"].size, at_least(subset(t.d, sets["separate_pairs"]), MOVING)
        full = difference_table(d[d["full"]], n, draws, ("along_m", "across_m", *SMOOTHED))
        diff["separate_pairs"].update(fast=difference_table(at_least(d, FAST), n, draws), moving_full_window=full)
        out["box_ends_separate_moving"] = box_ends(d)
        out["error_model"] = error_model(diff["separate_pairs"]["moving"], full, d, presence["separate_pairs"]["interior"],
                                         single)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "external" / "womd_repeatability.json")
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args(argv)
    prov = provenance()
    pairs, dropped = dev_pairs()
    index = store.read_index(SPLIT)
    t = collect(pairs, lambda uid: store.load_scenario(uid, index=index))
    res = report(t, a.draws)
    res["pairs"]["dropped_len_mismatch"] = dropped
    res["settings"] = {"min_shared_steps": MIN_SHARED, "bands_m": BANDS, "moving_mps": MOVING, "fast_mps": FAST,
                       "same_share": SAME_SHARE, "edge_s": EDGE_S, "event_tol_s": EVENT_TOL, "near_ref_m": NEAR_REF,
                       "draws": a.draws, "seed": SEED}
    res["provenance"] = prov
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(to_json(res))
    print(to_json({k: res[k] for k in ("matching", "presence_patterns", "label_versions", "lane_changes", "error_model")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
