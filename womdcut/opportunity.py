"""Opportunity (risk-set) table for cut-ins: who could cut in front of whom, every 0.5 s, and who did.

Unit: (candidate cutter C, side, decision instant t, target-lane follower F) on a grid of STEP_EVERY steps (0.5 s);
the stored rows are per target lane B and are reduced to this unit, with one credit per lane change, by
one_row_per_opportunity. Eligibility uses
information up to t only: C's lane A and position come from the causal lane association (womdcut.laneassoc,
lane_c / s_c); C moves at MIN_SPEED or faster; A has a same-direction neighbour lane B on that side at C's position
(the LaneNeighbor index range of A covers C's polyline index); C projects onto B (a candidate within the search
radius); a vehicle F is behind C's projection on B, on B or up to two predecessor links upstream, within MAX_BEHIND
metres (centre to centre along the lanes). C is not in the middle of a lane change (no valid lane change of C with
t_on <= t <= t_x + 1 s; without an observed onset, t_x - 2.5 s stands for it).

Covariates at t: lag and lead centre distances and gaps (centre distance minus half the two box lengths) on B, the
speeds and accelerations of C, F and the leader L on B, closing speeds (v_F - v_C, v_C - v_L), C's own leader on A
(gap and time headway), distance to the end of A's chain of successors (a mandatory lane change), lane types,
junction lanes, the speed limit, mining flags, and the SDC's role (F, L or C).

Outcomes: y_on = C starts a valid lane change from A's corridor into B's corridor within [t, t + 0.5 s) (its onset
t_on was observed); y_x = its crossing t_x falls in that interval. For outcome rows, `ev_lag_is_f` says whether the
follower identified at the crossing is F.

Sampling: rows whose F is the SDC and rows with an outcome are all kept (weight 1); other rows are kept with
probability KEEP_OTHER (weight 1 / KEEP_OTHER), drawn with a generator seeded by the scenario uid.
"""
from __future__ import annotations

import numpy as np

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.scenario import SIDE_LEFT, ScenarioArrays

STEP_EVERY = 5          # steps (0.5 s at 10 Hz)
MIN_SPEED = 3.0         # m/s, candidate cutters
MAX_BEHIND = 60.0       # m, the target-lane follower must be this close (centres, along the lanes)
MAX_AHEAD = 100.0       # m, leaders on B and on A
KEEP_OTHER = 0.25
CHAIN_CAP = 300           # m, longest successor chain counted for lane_end_ahead
HORIZON = 0.5           # s


class _Occupancy:
    """Vehicles on each lane at one step (causal association), sorted by arc length."""

    def __init__(self, lanes: np.ndarray, pos: np.ndarray, tracks: np.ndarray):
        order = np.lexsort((pos, lanes))
        self.lanes, self.pos, self.tracks = lanes[order], pos[order], tracks[order]
        self.bounds: dict[int, tuple[int, int]] = {}
        for i, ln in enumerate(self.lanes.tolist()):
            lo, hi = self.bounds.get(ln, (i, i))
            self.bounds[ln] = (lo, i + 1)

    def behind(self, g: lg.LaneGraph, lane: int, s: float, limit: float, skip: int) -> tuple[int, float]:
        """Nearest vehicle behind arc length s on `lane` or on its predecessors (2 links): (track, distance)."""
        lo, hi = self.bounds.get(lane, (0, 0))
        j = lo + int(np.searchsorted(self.pos[lo:hi], s)) - 1
        while j >= lo and self.tracks[j] == skip:
            j -= 1
        if j >= lo:
            d = s - self.pos[j]
            return (int(self.tracks[j]), float(d)) if d <= limit else (-1, np.inf)
        best, best_d = -1, np.inf
        frontier = [(lane, s)]
        for _ in range(2):
            nxt = []
            for ln, base in frontier:
                if base > limit:
                    continue
                for p in g.pred[ln]:
                    p = int(p)
                    plo, phi = self.bounds.get(p, (0, 0))
                    if phi > plo:
                        k = phi - 1
                        while k >= plo and self.tracks[k] == skip:
                            k -= 1
                        if k >= plo:
                            d = base + float(g.length[p]) - self.pos[k]
                            if d < best_d:
                                best, best_d = int(self.tracks[k]), float(d)
                            continue
                    nxt.append((p, base + float(g.length[p])))
            frontier = nxt
        return (best, best_d) if best_d <= limit else (-1, np.inf)

    def ahead(self, g: lg.LaneGraph, lane: int, s: float, limit: float, skip: int) -> tuple[int, float]:
        """Nearest vehicle ahead of arc length s on `lane` or on its successors (2 links): (track, distance)."""
        lo, hi = self.bounds.get(lane, (0, 0))
        j = lo + int(np.searchsorted(self.pos[lo:hi], s, side="right"))
        while j < hi and self.tracks[j] == skip:
            j += 1
        if j < hi:
            d = self.pos[j] - s
            return (int(self.tracks[j]), float(d)) if d <= limit else (-1, np.inf)
        best, best_d = -1, np.inf
        frontier = [(lane, float(g.length[lane]) - s)]
        for _ in range(2):
            nxt = []
            for ln, base in frontier:
                if base > limit:
                    continue
                for q in g.succ[ln]:
                    q = int(q)
                    qlo, qhi = self.bounds.get(q, (0, 0))
                    k = qlo
                    while k < qhi and self.tracks[k] == skip:
                        k += 1
                    if k < qhi:
                        d = base + self.pos[k]
                        if d < best_d:
                            best, best_d = int(self.tracks[k]), float(d)
                        continue
                    nxt.append((q, base + float(g.length[q])))
            frontier = nxt
        return (best, best_d) if best_d <= limit else (-1, np.inf)


def _chain_after(g: lg.LaneGraph, lane: int, cache: dict, budget: int = CHAIN_CAP) -> float:
    """Length of the longest chain of successors after the end of `lane`, capped at CHAIN_CAP m. A pure function of
    (lane, remaining whole metres), memoised under that key, so the value never depends on the order of the calls
    (the earlier depth-capped memo did: pre-freeze check, 2026-12-14). Every step uses at least 0.5 m of the budget,
    so cycles end."""
    if budget <= 0 or g.succ[lane].size == 0:
        return 0.0
    key = (lane, budget)
    if key in cache:
        return cache[key]
    best = 0.0
    for q in g.succ[lane]:
        ln = float(g.length[int(q)])
        rest = budget - max(ln, 0.5)
        best = max(best, float(budget) if rest <= 0 else ln + _chain_after(g, int(q), cache, int(rest)))
        if best >= budget:
            break
    cache[key] = min(best, float(budget))
    return cache[key]


def rows(s: ScenarioArrays, g: lg.LaneGraph, k: km.Kinematics, a: la.LaneAssoc, changes: list[dict],
         rng: np.random.Generator | None = None, keep_other: float = KEEP_OTHER) -> list[dict]:
    """Opportunity rows of one scenario. `changes`: valid lane changes of womdcut.lanechange.detect, each with a
    `lag_track` key (follower at t_x, -1 if none)."""
    rng = np.random.default_rng(int(s.uid)) if rng is None else rng
    t = s.timestamps.astype(np.float64)
    n, n_steps = s.valid.shape
    sdc = int(s.sdc_track_index)
    ooi = set(int(x) for x in s.objects_of_interest)
    in_ooi = np.array([int(o) in ooi for o in s.object_id])
    veh = s.is_vehicle
    with np.errstate(invalid="ignore", divide="ignore"):
        acc_long = (k.acc[..., 0] * k.vel[..., 0] + k.acc[..., 1] * k.vel[..., 1]) / k.speed
    corr_cache: dict[int, set] = {}

    def corridor(lane: int) -> set:
        if lane not in corr_cache:
            corr_cache[lane] = lc.corridor(g, lane)
        return corr_cache[lane]

    by_cutter: dict[int, list[dict]] = {}
    for ev in changes:
        by_cutter.setdefault(int(ev["track_index"]), []).append(ev)
    chain_cache: dict[tuple[int, int], float] = {}
    out = []
    for u in range(0, n_steps, STEP_EVERY):
        if u + 1 >= n_steps:
            break
        on = veh & k.ok[:, u] & (a.lane_c[:, u] >= 0)
        idx = np.flatnonzero(on)
        if idx.size < 2:
            continue
        occ = _Occupancy(a.lane_c[idx, u].astype(np.int64), a.s_c[idx, u], idx)
        rows_u = np.flatnonzero(a.cand_step == u)
        proj = {(int(a.cand_track[r]), int(a.cand.lane[r])): r for r in rows_u}
        t_u = float(t[u])
        for c in idx:
            if not (k.speed[c, u] >= MIN_SPEED):
                continue
            busy = any((ev["t_on"] if np.isfinite(ev["t_on"]) else ev["t_x"] - 2.5) < t_u <= ev["t_x"] + 1.0
                       for ev in by_cutter.get(int(c), []))
            if busy:
                continue
            lane_a, s_c = int(a.lane_c[c, u]), float(a.s_c[c, u])
            a0, na = int(g.pt_start[lane_a]), int(g.n_pts[lane_a])
            pidx = int(np.clip(np.searchsorted(g.s[a0:a0 + na], s_c) - 1, 0, na - 1))
            lead_a, d_lead_a = occ.ahead(g, lane_a, s_c, MAX_AHEAD, int(c))
            done_b: set[int] = set()
            for r in g.neighbours(lane_a):
                if not (g.nb_self_start[r] - 2 <= pidx <= g.nb_self_end[r] + 2):
                    continue
                lane_b = int(g.nb_other[r])
                if lane_b in done_b:          # the map can list the same neighbour twice along one stretch
                    continue
                done_b.add(lane_b)
                cr = proj.get((int(c), lane_b))
                if cr is None:
                    continue
                s_cb = float(a.cand.s[cr])
                f, d_lag = occ.behind(g, lane_b, s_cb, MAX_BEHIND, int(c))
                if f < 0:
                    continue
                lead_b, d_lead = occ.ahead(g, lane_b, s_cb, MAX_AHEAD, int(c))
                y_on = y_x = False
                ev_lag_is_f = None
                for ev in by_cutter.get(int(c), []):
                    if ev["lane_from_index"] in corridor(lane_a) and ev["lane_to_index"] in corridor(lane_b):
                        hit_on = np.isfinite(ev["t_on"]) and t_u <= ev["t_on"] < t_u + HORIZON
                        hit_x = t_u <= ev["t_x"] < t_u + HORIZON
                        if hit_on or hit_x:
                            y_on, y_x = y_on or hit_on, y_x or hit_x
                            ev_lag_is_f = ev.get("lag_track", -1) == f
                weight = 1.0
                if not (f == sdc or y_on or y_x):
                    if rng.random() >= keep_other:
                        continue
                    weight = 1.0 / keep_other
                half_c, half_f = 0.5 * k.length[c], 0.5 * k.length[f]
                row = {
                    "t": t_u, "cutter_track": int(c), "cutter_id": int(s.object_id[c]), "side": "left" if g.nb_side[r] == SIDE_LEFT else "right",
                    "lane_a": int(g.lane_id[lane_a]), "lane_b": int(g.lane_id[lane_b]),
                    "follower_track": int(f), "follower_id": int(s.object_id[f]),
                    "cutter_is_sdc": c == sdc, "follower_is_sdc": f == sdc, "leader_b_is_sdc": lead_b == sdc and lead_b >= 0,
                    "lag_dist": d_lag, "lag_gap": d_lag - half_c - half_f,
                    "lead_dist": d_lead if lead_b >= 0 else np.nan,
                    "lead_gap": (d_lead - half_c - 0.5 * k.length[lead_b]) if lead_b >= 0 else np.nan,
                    "v_c": float(k.speed[c, u]), "v_f": float(k.speed[f, u]),
                    "v_lead": float(k.speed[lead_b, u]) if lead_b >= 0 else np.nan,
                    "a_c": float(acc_long[c, u]), "a_f": float(acc_long[f, u]),
                    "own_lead_gap": (d_lead_a - half_c - 0.5 * k.length[lead_a]) if lead_a >= 0 else np.nan,
                    "own_lead_v": float(k.speed[lead_a, u]) if lead_a >= 0 else np.nan,
                    "lane_end_ahead": float(g.length[lane_a]) - s_c + _chain_after(g, lane_a, chain_cache),
                    "lane_type_a": int(g.lane_type[lane_a]), "junction": bool(g.interpolating[lane_a] or g.interpolating[lane_b]),
                    "speed_limit_mph": float(g.speed_limit_mph[lane_a]),
                    "cutter_in_ooi": bool(in_ooi[c]), "follower_in_ooi": bool(in_ooi[f]),
                    "sdc_dist": float(np.hypot(*(k.pos[c, u] - k.pos[sdc, u]))) if 0 <= sdc < n and k.ok[sdc, u] else np.nan,
                    "y_on": bool(y_on), "y_x": bool(y_x), "ev_lag_is_f": ev_lag_is_f, "weight": weight,
                }
                row["closing_lag"] = row["v_f"] - row["v_c"]
                row["closing_lead"] = row["v_c"] - row["v_lead"] if lead_b >= 0 else np.nan
                out.append(row)
    return out


OPPORTUNITY = ("uid", "t", "cutter_id", "side", "follower_id")
DECISION = ("uid", "t", "cutter_id", "side")


def one_row_per_opportunity(d, prefer=None):
    """Clean the stored rows of one part (pandas DataFrame) to one row per opportunity and one credit per lane change.

    1. Rows of one opportunity (cutter, side, instant, follower): the map can split the target lane into consecutive
       segments next to the cutter, each giving a row (about 9% of the rows; pre-freeze review, 2026-12-14). One row
       is kept: among the rows marked True in the optional boolean Series `prefer` (the analysis eligibility, which
       does not involve the outcome) the one with the lowest lane_b id; the outcomes are pooled (y_on, y_x = any;
       ev_lag_is_f = True if any outcome row has it).
    2. One credit per lane change: where several followers of one (cutter, side, instant) carry the outcome (target
       lanes whose corridors both match the lane change, mostly at junctions), it stays only on the row whose
       follower is the follower at the crossing (ev_lag_is_f), else the nearest follower (lag_dist), else the lowest
       lane_b; the other rows stay in the risk set without the outcome."""
    d = d.assign(_pref=True if prefer is None else ~prefer.astype(bool))      # False sorts first: preferred rows
    d = d.sort_values([*OPPORTUNITY, "_pref", "lane_b"], kind="stable").reset_index(drop=True)
    keys = [d[k] for k in OPPORTUNITY]
    pooled = {c: d[c].groupby(keys, sort=False).transform("max").astype(bool) for c in ("y_on", "y_x") if c in d}
    if "ev_lag_is_f" in d:
        same = (d["y_on"] & d["ev_lag_is_f"].eq(True)).groupby(keys, sort=False).transform("max")
        pooled["ev_lag_is_f"] = d["ev_lag_is_f"].where(~pooled["y_on"], same.astype(object))
    d = d.assign(**pooled)[~d.duplicated(list(OPPORTUNITY))].drop(columns="_pref").reset_index(drop=True)
    for c in ("y_on", "y_x"):
        if c not in d or not d[c].any():
            continue
        hit = d[d[c]]
        rank = hit.assign(_not_f=~hit["ev_lag_is_f"].eq(True) if "ev_lag_is_f" in hit else True,
                          _dist=hit["lag_dist"] if "lag_dist" in hit else 0.0)
        rank = rank.sort_values([*DECISION, "_not_f", "_dist", "lane_b"], kind="stable")
        extra = rank.index[rank.duplicated(list(DECISION))]
        d.loc[extra, c] = False
    return d
