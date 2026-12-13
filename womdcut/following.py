"""Car-following episodes: who follows whom in the same lane, with gaps and time headways.

Standard extraction for car-following studies on Waymo data (Wen et al., ITSC 2022 and IEEE T-IV 2024; FollowNet,
2023; Zhang et al., arXiv:2509.03515): leader and follower in the same lane, the same leader throughout, neither
vehicle changing lanes, a maximum spacing and a minimum duration and speed. Here:

- Leader of vehicle F at step u: the nearest vehicle ahead of F along the lanes of the offline lane association
  (womdcut.laneassoc), on F's lane or on a lane up to MAX_HOPS successor links downstream, with a centre-to-centre
  path distance of at most max_spacing.
- Gap: bumper to bumper along the lanes, each box projected on the direction of its lane,
  (length / 2) |cos dpsi| + (width / 2) |sin dpsi| (as in womdcut.gaps). Speeds are components along the lane.
  Time headway thw = gap / v_F; closing = v_F - v_L (positive when F gains on L).
- Episode: a maximal run of steps with the same leader in which both vehicles are on a lane, both move at
  min_speed or faster, the spacing is at most max_spacing, and neither changes lanes (consecutive lanes of each
  vehicle are the same lane or a successor, never a neighbour). Steps where the pair is not measured (a track gap
  of either vehicle, as object ids persist across gaps) are bridged when at most MAX_BRIDGE steps long; they do
  not enter the statistics. Kept if it lasts at least min_duration.

Primary parameters (PRIMARY): 10 s, 85 m, 5 m/s. Variants are passed to `episodes`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut.scenario import ScenarioArrays, wrap_angle

MAX_HOPS = 2
MAX_BRIDGE = 3                        # steps (0.3 s) of missing pair state bridged inside an episode
PRIMARY = {"min_duration": 10.0, "max_spacing": 85.0, "min_speed": 5.0}
SAME_LANE = (lg.REL_SAME, lg.REL_NEXT, lg.REL_NEXT2)
THW_LEVELS = (0.5, 1.0, 2.0)          # s, shares of time below these headways


@dataclass
class Following:
    """Leader of every vehicle at every step (-1 when none) and the pair quantities, [N, T] arrays."""

    leader: np.ndarray      # int64
    spacing: np.ndarray     # float64, centre-to-centre path distance, m
    gap: np.ndarray         # float64, bumper to bumper, m
    v_f: np.ndarray         # float64, follower speed along its lane, m/s
    v_l: np.ndarray         # float64, leader speed along its lane, m/s
    a_f: np.ndarray         # float64, follower acceleration along its lane, m/s^2
    a_l: np.ndarray         # float64, leader acceleration along its lane, m/s^2


def _along(k: km.Kinematics, a: la.LaneAssoc, j: np.ndarray, u: np.ndarray, vec: np.ndarray) -> np.ndarray:
    h = a.lane_heading[j, u]
    return vec[j, u, 0] * np.cos(h) + vec[j, u, 1] * np.sin(h)


def leaders(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc,
            max_spacing: float = PRIMARY["max_spacing"], max_hops: int = MAX_HOPS) -> Following:
    """Leader of every vehicle at every step and the gap, speeds and accelerations of the pair."""
    n, n_steps = s.valid.shape
    lead = np.full((n, n_steps), -1, dtype=np.int64)
    spacing = np.full((n, n_steps), np.nan)
    on_lane = s.is_vehicle[:, None] & k.ok & (a.lane >= 0)
    for u in range(n_steps):
        idx = np.flatnonzero(on_lane[:, u])
        if idx.size < 2:
            continue
        lanes, pos = a.lane[idx, u], a.s[idx, u]
        order = np.lexsort((pos, lanes))
        idx, lanes, pos = idx[order], lanes[order], pos[order]
        first: dict[int, int] = {}
        for i, ln in enumerate(lanes.tolist()):
            first.setdefault(ln, i)
        for i in range(idx.size):
            if i + 1 < idx.size and lanes[i + 1] == lanes[i]:
                d = pos[i + 1] - pos[i]
                if d <= max_spacing:
                    lead[idx[i], u], spacing[idx[i], u] = idx[i + 1], d
                continue
            # nothing ahead on this lane: the first vehicle on a downstream lane, breadth first
            best, best_d = -1, np.inf
            frontier = [(int(lanes[i]), float(g.length[lanes[i]] - pos[i]))]
            for _ in range(max_hops):
                nxt = []
                for ln, base in frontier:
                    if base > max_spacing:
                        continue
                    for m in g.succ[ln]:
                        m = int(m)
                        j = first.get(m)
                        if j is not None:
                            d = base + pos[j]
                            if d < best_d:
                                best, best_d = j, d
                        else:
                            nxt.append((m, base + float(g.length[m])))
                frontier = nxt
            if best >= 0 and best_d <= max_spacing:
                lead[idx[i], u], spacing[idx[i], u] = idx[best], best_d
    gap = np.full((n, n_steps), np.nan)
    v_f, v_l, a_f, a_l = (np.full((n, n_steps), np.nan) for _ in range(4))
    f, u = np.nonzero(lead >= 0)
    if f.size:
        l_ = lead[f, u]

        def half(j: np.ndarray) -> np.ndarray:
            dpsi = wrap_angle(k.heading[j, u] - a.lane_heading[j, u])
            return 0.5 * k.length[j] * np.abs(np.cos(dpsi)) + 0.5 * k.width[j] * np.abs(np.sin(dpsi))

        gap[f, u] = spacing[f, u] - half(f) - half(l_)
        v_f[f, u], v_l[f, u] = _along(k, a, f, u, k.vel), _along(k, a, l_, u, k.vel)
        acc = np.where(np.isfinite(k.acc), k.acc, np.nan)
        a_f[f, u], a_l[f, u] = _along(k, a, f, u, acc), _along(k, a, l_, u, acc)
    return Following(leader=lead, spacing=spacing, gap=gap, v_f=v_f, v_l=v_l, a_f=a_f, a_l=a_l)


def episodes(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, fol: Following | None = None,
             min_duration: float = PRIMARY["min_duration"], max_spacing: float = PRIMARY["max_spacing"],
             min_speed: float = PRIMARY["min_speed"]) -> list[dict]:
    """Car-following episodes of one scenario (see the module docstring), one dict per episode."""
    fol = leaders(s, g, k, a, max_spacing) if fol is None else fol
    t = s.timestamps.astype(np.float64)
    n, n_steps = fol.leader.shape
    dt = np.gradient(t) if n_steps > 1 else np.full(n_steps, 0.1)
    ok = (fol.leader >= 0) & (fol.spacing <= max_spacing) & (fol.v_f >= min_speed) & (fol.v_l >= min_speed)
    sdc = int(s.sdc_track_index)
    ooi = set(int(x) for x in s.objects_of_interest)
    out = []
    for f in np.flatnonzero(ok.any(axis=1)):
        u = 0
        while u < n_steps:
            if not ok[f, u]:
                u += 1
                continue
            lead_id = int(fol.leader[f, u])
            steps, v = [u], u
            while True:
                w = next((x for x in range(v + 1, min(n_steps, v + 2 + MAX_BRIDGE)) if ok[f, x]), None)
                if (w is None or fol.leader[f, w] != lead_id
                        or g.rel[a.lane[f, v], a.lane[f, w]] not in SAME_LANE
                        or g.rel[a.lane[lead_id, v], a.lane[lead_id, w]] not in SAME_LANE):
                    break
                steps.append(w)
                v = w
            if float(t[v] - t[u]) >= min_duration - 1e-9:
                rec = _summary(s, k, a, g, fol, f, lead_id, np.array(steps), t, dt, sdc, ooi)
                rec["end_reason"] = _end_reason(s, k, a, g, fol, f, lead_id, v, max_spacing, min_speed)
                out.append(rec)
            u = v + 1
    return out


def _end_reason(s, k, a, g, fol, f, ld, v, max_spacing, min_speed) -> str:
    """Why the episode of follower f behind leader ld stops after step v."""
    w = v + 1
    if w >= s.n_steps:
        return "segment_end"
    if a.lane[f, w] < 0 or not k.ok[f, w]:
        return "follower_lost"                       # track gap, or follower off every lane
    if g.rel[a.lane[f, v], a.lane[f, w]] not in SAME_LANE:
        return "follower_lane_change"
    if a.lane[ld, w] < 0 or not k.ok[ld, w]:
        return "leader_lost"
    if g.rel[a.lane[ld, v], a.lane[ld, w]] not in SAME_LANE:
        return "leader_lane_change"
    if fol.leader[f, w] != ld:
        return "new_leader" if fol.leader[f, w] >= 0 else "no_leader"
    if not (fol.v_f[f, w] >= min_speed and fol.v_l[f, w] >= min_speed):
        return "slow"
    return "spacing"


def _summary(s, k, a, g, fol, f, ld, steps, t, dt, sdc, ooi) -> dict:
    sl = steps
    u0, u1 = int(steps[0]), int(steps[-1])
    w = dt[sl] / dt[sl].sum()
    gap, vf, vl = fol.gap[f, sl], fol.v_f[f, sl], fol.v_l[f, sl]
    thw = gap / vf
    closing = vf - vl
    lanes = a.lane[f, sl]
    rec = {
        "follower_track": int(f), "follower_id": int(s.object_id[f]), "leader_track": int(ld),
        "leader_id": int(s.object_id[ld]), "follower_is_sdc": f == sdc, "leader_is_sdc": ld == sdc,
        "t_start": float(t[u0]), "t_end": float(t[u1]), "duration": float(t[u1] - t[u0]), "n_steps": int(len(steps)),
        "n_bridged": int(u1 - u0 + 1 - len(steps)),
        "v_f_mean": float(np.sum(w * vf)), "v_l_mean": float(np.sum(w * vl)),
        "closing_mean": float(np.sum(w * closing)), "closing_sd": float(np.sqrt(np.sum(w * (closing - np.sum(w * closing)) ** 2))),
        "gap_mean": float(np.sum(w * gap)), "gap_median": float(np.median(gap)), "gap_min": float(gap.min()),
        "spacing_mean": float(np.sum(w * fol.spacing[f, sl])),
        "thw_mean": float(np.sum(w * thw)), "thw_median": float(np.median(thw)), "thw_min": float(thw.min()),
        "thw_p10": float(np.percentile(thw, 10)),
        "a_l_min": float(np.nanmin(fol.a_l[f, sl])) if np.isfinite(fol.a_l[f, sl]).any() else float("nan"),
        "a_l_mean": float(np.nanmean(fol.a_l[f, sl])) if np.isfinite(fol.a_l[f, sl]).any() else float("nan"),
        "a_f_min": float(np.nanmin(fol.a_f[f, sl])) if np.isfinite(fol.a_f[f, sl]).any() else float("nan"),
        "lane_type": int(g.lane_type[lanes[0]]), "speed_limit_mph": float(np.nanmedian(g.speed_limit_mph[lanes])),
        "junction_share": float(np.mean(g.interpolating[lanes])),
        "follower_in_ooi": int(s.object_id[f]) in ooi, "leader_in_ooi": int(s.object_id[ld]) in ooi,
        "follower_length": float(k.length[f]), "follower_width": float(k.width[f]),
        "leader_length": float(k.length[ld]), "leader_width": float(k.width[ld]),
        "follower_length_iqr": float(k.length_iqr[f]), "leader_length_iqr": float(k.length_iqr[ld]),
    }
    for lev in (0.5, 1.0, 2.0):
        rec[f"share_thw_lt_{lev:g}"] = float(np.sum(w * (thw < lev)))
    if 0 <= sdc < s.n_tracks:
        d_f = np.hypot(*(k.pos[f, sl] - k.pos[sdc, sl]).T)
        rec["sdc_dist_mean"] = 0.0 if f == sdc else float(np.nanmean(d_f)) if np.isfinite(d_f).any() else float("nan")
        v_sdc = k.speed[sdc, sl]
        rec["sdc_speed_mean"] = float(np.nanmean(v_sdc)) if np.isfinite(v_sdc).any() else float("nan")
    else:
        rec["sdc_dist_mean"] = rec["sdc_speed_mean"] = float("nan")
    return rec
