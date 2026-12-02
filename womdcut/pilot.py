"""Format checks on a small set of real WOMD shards (the "pilot").

The checks answer questions that the public documentation leaves open and that decide how the rest
of the pipeline is built: do overlapping 9.1 s windows share a coordinate frame with the 20 s
segments, are they exact slices of them, how complete is the lane topology, what is the reference
point of the SDC box, how regular are timestamps and validity, and so on.

Each scenario is reduced to a small "probe" (plain numbers and short arrays) so that thousands of
scenarios can be summarised without keeping them in memory.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .scenario import (
    FLAG_LEN_MISMATCH,
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_IRREGULAR,
    FLAG_UNKNOWN_FIELDS,
    KIND_LANE,
    KIND_ROAD_EDGE,
    KIND_ROAD_LINE,
    LANE_BIKE,
    LANE_FREEWAY,
    LANE_SURFACE_STREET,
    LANE_UNDEFINED,
    SIDE_LEFT,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    wrap_angle,
)

DT = 0.1
SPACING_BINS = [0.0, 0.25, 0.45, 0.55, 1.0, 2.0, 5.0, np.inf]
JOINT_BINS = [0.0, 0.1, 0.5, 1.0, 3.0, np.inf]
DT_BINS = [-np.inf, 0.05, 0.095, 0.105, 0.15, 0.25, 0.35, np.inf]
LANE_TYPE_NAMES = {LANE_UNDEFINED: "undefined", LANE_FREEWAY: "freeway", LANE_SURFACE_STREET: "surface_street",
                   LANE_BIKE: "bike_lane"}
FLAG_NAMES = {FLAG_LEN_MISMATCH: "len_mismatch", FLAG_TS_IRREGULAR: "ts_irregular", FLAG_SDC_INVALID: "sdc_invalid",
              FLAG_UNKNOWN_FIELDS: "unknown_fields", FLAG_SDC_GAPS: "sdc_gaps"}


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and lengths of the True runs of a 1-D boolean array."""
    m = np.concatenate(([False], np.asarray(mask, bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    return starts, np.flatnonzero(d == -1) - starts


def longest_run(mask: np.ndarray) -> int:
    _, lens = _runs(mask)
    return int(lens.max()) if lens.size else 0


# -------------------------------------------------------------------------------------------------
# per-scenario probes
# -------------------------------------------------------------------------------------------------
def probe_tracks(s: ScenarioArrays) -> dict:
    n, t_len = s.valid.shape
    veh = s.is_vehicle
    sdc = int(s.sdc_track_index)
    sdc_ok = 0 <= sdc < n and int(s.object_type[sdc]) == TYPE_VEHICLE
    speed = s.speed()
    dt = np.diff(s.timestamps) if t_len > 1 else np.array([DT])
    p: dict = {
        "uid": int(s.uid), "split": s.split, "shard": int(s.shard), "rec": int(s.rec), "T": int(t_len), "N": int(n),
        "n_veh": int(veh.sum()), "cti": int(s.current_time_index), "sdc_idx": sdc, "flags": int(s.flags),
        "sdc_ok": bool(sdc_ok), "n_ooi": int(len(s.objects_of_interest)), "n_ttp": int(len(s.ttp_index)),
        "types": Counter(int(x) for x in s.object_type), "t0": float(s.timestamps[0]) if t_len else float("nan"),
        "dt_median": float(np.median(dt)), "dt_maxdev": float(np.abs(dt - DT).max()),
        "dt_hist": np.histogram(dt, bins=DT_BINS)[0], "duration": float(s.timestamps[-1] - s.timestamps[0]) if t_len else 0.0,
        "fp_sdc": s.fp_sdc.copy(), "fp_dims": s.fp_dims.copy(),
    }
    if sdc_ok:
        v = s.valid[sdc]
        p["sdc_valid_frac"] = float(v.mean())
        sz = s.size[sdc][v]
        p["sdc_size_med"] = [float(x) for x in np.median(sz, axis=0)] if sz.size else [float("nan")] * 3
        p["sdc_size_ptp"] = [float(x) for x in np.ptp(sz, axis=0)] if sz.size else [float("nan")] * 3
        p["sdc_run_ge5"] = longest_run(v & (speed[sdc] >= 5.0))
        p["sdc_mean_speed"] = float(np.nanmean(speed[sdc])) if v.any() else float("nan")
        p["ooi_has_sdc"] = bool(int(s.object_id[sdc]) in set(int(x) for x in s.objects_of_interest))
        p["ttp_has_sdc"] = bool(sdc in set(int(x) for x in s.ttp_index))
        iv = np.flatnonzero(v)
        if iv.size:
            g = s.global_xy(sdc)
            p["sdc_start"] = [float(g[iv[0], 0]), float(g[iv[0], 1]), float(s.heading[sdc, iv[0]])]
            p["sdc_end"] = [float(g[iv[-1], 0]), float(g[iv[-1], 1]), float(s.heading[sdc, iv[-1]])]
    # validity structure of vehicle tracks
    gap_hist: Counter = Counter()
    n_valid = s.valid.sum(axis=1)
    tracks_with_gap = 0
    for i in np.flatnonzero(veh & (n_valid > 0)):
        v = s.valid[i]
        iv = np.flatnonzero(v)
        inner = ~v[iv[0]:iv[-1] + 1]
        if inner.any():
            tracks_with_gap += 1
            _, lens = _runs(inner)
            for L in lens:
                gap_hist[int(min(L, 30))] += 1
    p["veh_tracks"] = int((veh & (n_valid > 0)).sum())
    p["veh_tracks_with_gap"] = tracks_with_gap
    p["gap_hist"] = gap_hist
    p["veh_valid_steps"] = [int(x) for x in n_valid[veh]]
    # box-size stability per vehicle track
    use = veh & (n_valid >= 10)
    if use.any():
        with np.errstate(invalid="ignore"):
            ls = np.nanstd(s.size[use, :, 0], axis=1)
            ws = np.nanstd(s.size[use, :, 1], axis=1)
        is_sdc_row = np.flatnonzero(use) == sdc
        p["len_std_others"] = [float(x) for x in ls[~is_sdc_row]]
        p["wid_std_others"] = [float(x) for x in ws[~is_sdc_row]]
    # reference-point test and velocity consistency, from finite differences of the box centre
    p.update(_kinematic_sums(s, sdc if sdc_ok else -1))
    return p


def _kinematic_sums(s: ScenarioArrays, sdc: int) -> dict:
    """Sums for (a) the regression slip = a * curvature, where slip is the angle between the direction of
    motion of the reported centre and the box heading, and curvature is yaw change per metre travelled.
    For a vehicle that does not side-slip at its rear axle, `a` is the distance from the rear axle to the
    reported point (about 1.3-1.6 m for a box centre, about 0 if the point is the rear axle).
    (b) the difference between the reported velocity and the finite-difference velocity."""
    out = {}
    xy = s.xyz[..., :2].astype(np.float64)
    pair = s.valid[:, 1:] & s.valid[:, :-1] & s.is_vehicle[:, None]
    d = xy[:, 1:] - xy[:, :-1]
    disp = np.hypot(d[..., 0], d[..., 1])
    dh = wrap_angle(s.heading[:, 1:].astype(np.float64) - s.heading[:, :-1])
    h_mid = s.heading[:, :-1].astype(np.float64) + 0.5 * dh
    with np.errstate(invalid="ignore", divide="ignore"):
        course = np.arctan2(d[..., 1], d[..., 0])
        slip = wrap_angle(course - h_mid)
        kappa = dh / disp
        step = np.diff(s.timestamps) if s.n_steps > 1 else np.array([DT])
        v_fd = d / step[None, :, None]
        v_rep = 0.5 * (s.vel[:, 1:].astype(np.float64) + s.vel[:, :-1])
        dv = np.hypot(v_fd[..., 0] - v_rep[..., 0], v_fd[..., 1] - v_rep[..., 1])
    ok = pair & (disp >= 0.3) & (np.abs(dh) >= 0.005) & (np.abs(dh) <= 0.1) & (np.abs(slip) < 0.3)
    okv = pair & np.isfinite(dv)
    rows = np.zeros(s.n_tracks, bool)
    if sdc >= 0:
        rows[sdc] = True
    for name, sel in (("sdc", rows), ("oth", ~rows)):
        m = ok & sel[:, None]
        out[f"ref_{name}_n"] = int(m.sum())
        out[f"ref_{name}_sxy"] = float((kappa[m] * slip[m]).sum())
        out[f"ref_{name}_sxx"] = float((kappa[m] ** 2).sum())
        mv = okv & sel[:, None]
        vals = dv[mv]
        out[f"vel_{name}_n"] = int(vals.size)
        out[f"vel_{name}_ss"] = float((vals ** 2).sum())
        if vals.size > 200:
            vals = np.random.default_rng(int(s.uid)).choice(vals, 200, replace=False)
        out[f"vel_{name}_sample"] = vals.astype(np.float32)
    return out


def probe_map(s: ScenarioArrays, rng: np.random.Generator) -> dict:
    m: MapArrays | None = s.map
    if m is None:
        return {}
    kind, sub = m.kind, m.subtype
    lanes = np.flatnonzero(kind == KIND_LANE)
    idx_of = {int(fid): i for i, fid in enumerate(m.feat_id)}
    p: dict = {"n_features": int(m.n_features), "n_points": int(m.points.shape[0]), "n_lanes": int(lanes.size),
               "kinds": Counter(int(k) for k in kind)}
    lane_n = Counter()
    lane_len = defaultdict(float)
    lane_with_limit = Counter()
    limits = Counter()
    spacing = np.zeros(len(SPACING_BINS) - 1, np.int64)
    short_lanes = 0
    has_left_b = np.zeros(m.n_features, bool)
    has_right_b = np.zeros(m.n_features, bool)
    has_left_b[m.lb_lane[m.lb_side == SIDE_LEFT]] = True
    has_right_b[m.lb_lane[m.lb_side != SIDE_LEFT]] = True
    has_nb = np.zeros(m.n_features, bool)
    has_nb[m.nb_lane] = True
    no_bnd = Counter()
    with_nb = Counter()
    interp = 0
    for i in lanes:
        ty = int(sub[i])
        lane_n[ty] += 1
        pts = m.polyline(int(i))
        if pts.shape[0] < 2:
            short_lanes += 1
        else:
            seg = np.hypot(*(pts[1:, :2] - pts[:-1, :2]).T)
            lane_len[ty] += float(seg.sum())
            spacing += np.histogram(seg, bins=SPACING_BINS)[0]
        lim = float(m.speed_limit_mph[i])
        if np.isfinite(lim) and lim > 0:
            lane_with_limit[ty] += 1
            limits[int(round(lim))] += 1
        if not has_left_b[i] and not has_right_b[i]:
            no_bnd[ty] += 1
        if has_nb[i]:
            with_nb[ty] += 1
        interp += int(bool(m.interpolating[i]))
    p.update(lane_n=lane_n, lane_len=dict(lane_len), lane_with_limit=lane_with_limit, limits=limits,
             spacing=spacing, short_lanes=short_lanes, lanes_no_boundary=no_bnd, lanes_with_neighbor=with_nb,
             lanes_interpolating=interp)
    # neighbour entries
    k = int(m.nb_lane.shape[0])
    nb = Counter(n=k)
    pairs = set()
    for j in range(k):
        a = int(m.nb_lane[j])
        b = idx_of.get(int(m.nb_feat_id[j]))
        if b is None:
            nb["missing_neighbor"] += 1
            continue
        na, nbn = int(m.n_pts[a]), int(m.n_pts[b])
        ss, se, ns, ne = (int(m.nb_self_start[j]), int(m.nb_self_end[j]), int(m.nb_nbr_start[j]),
                          int(m.nb_nbr_end[j]))
        nb["start_gt_end"] += int(ss > se or ns > ne)
        nb["self_end_eq_last"] += int(se == na - 1)
        nb["self_end_eq_n"] += int(se == na)
        nb["self_end_gt_n"] += int(se > na)
        nb["nbr_end_eq_last"] += int(ne == nbn - 1)
        nb["nbr_end_eq_n"] += int(ne == nbn)
        nb["nbr_end_gt_n"] += int(ne > nbn)
        nb["neighbor_not_lane"] += int(int(kind[b]) != KIND_LANE)
        nb["no_boundary_rows"] += int(m.nb_bnd_ptr[j + 1] == m.nb_bnd_ptr[j])
        pairs.add((a, int(m.nb_side[j]), b))
    nb["asymmetric"] = sum(1 for (a, side, b) in pairs if (b, 1 - side, a) not in pairs)
    nb["pairs"] = len(pairs)
    p["nb"] = nb
    # successor joints
    joint = np.zeros(len(JOINT_BINS) - 1, np.int64)
    ex = Counter()
    for i in lanes:
        if int(m.n_pts[i]) < 1:
            continue
        end = m.polyline(int(i))[-1, :2]
        for fid in m.exit_ids[m.exit_ptr[i]:m.exit_ptr[i + 1]]:
            j = idx_of.get(int(fid))
            ex["n"] += 1
            if j is None or int(m.n_pts[j]) < 1:
                ex["missing"] += 1
                continue
            g = float(np.hypot(*(m.polyline(j)[0, :2] - end)))
            joint += np.histogram([g], bins=JOINT_BINS)[0]
    p["exits"] = ex
    p["joint"] = joint
    p["lanes_no_exit"] = int(sum(1 for i in lanes if m.exit_ptr[i + 1] == m.exit_ptr[i]))
    p["lanes_no_entry"] = int(sum(1 for i in lanes if m.entry_ptr[i + 1] == m.entry_ptr[i]))
    # lane-boundary rows
    lb = Counter(n=int(m.lb_lane.shape[0]))
    for j in range(int(m.lb_lane.shape[0])):
        b = idx_of.get(int(m.lb_feat_id[j]))
        if b is None:
            lb["missing_feature"] += 1
        else:
            lb["to_road_line"] += int(int(kind[b]) == KIND_ROAD_LINE)
            lb["to_road_edge"] += int(int(kind[b]) == KIND_ROAD_EDGE)
    p["lb"] = lb
    p["lb_types"] = Counter(int(x) for x in m.lb_type)
    # signals
    p["sig_rows"] = int(m.sig_t.shape[0])
    p["sig_states"] = Counter(int(x) for x in m.sig_state)
    p["sig_lane_missing"] = int(sum(1 for x in np.unique(m.sig_lane) if int(x) not in idx_of))
    # map identity across scenarios: (lane id) -> hash of its absolute first point (cm) and length
    ident = {}
    for i in lanes:
        if int(m.n_pts[i]) >= 1:
            first = m.polyline(int(i))[0, :2].astype(np.float64) + s.origin[:2]
            shape = None
            if int(m.n_pts[i]) >= 30:
                # translation-invariant shape key: point count plus end and mid offsets on a 5 cm grid
                pl = m.polyline(int(i))[:, :2].astype(np.float64)
                e, h = pl[-1] - pl[0], pl[len(pl) // 2] - pl[0]
                shape = (int(m.n_pts[i]), int(round(e[0] * 20)), int(round(e[1] * 20)), int(round(h[0] * 20)),
                         int(round(h[1] * 20)))
            ident[int(m.feat_id[i])] = (int(round(first[0] * 100)), int(round(first[1] * 100)), int(m.n_pts[i]), shape)
    p["lane_ident"] = ident
    # vertical residual between vehicles and the nearest drivable lane point
    drv = lanes[(sub[lanes] == LANE_FREEWAY) | (sub[lanes] == LANE_SURFACE_STREET)]
    if drv.size:
        from scipy.spatial import cKDTree

        pts = np.concatenate([m.polyline(int(i)) for i in drv if int(m.n_pts[i]) > 0])
        tree = cKDTree(pts[:, :2])
        vi, ti = np.nonzero(s.valid & s.is_vehicle[:, None])
        if vi.size:
            pick = rng.choice(vi.size, size=min(300, vi.size), replace=False)
            q = s.xyz[vi[pick], ti[pick]]
            hgt = s.size[vi[pick], ti[pick], 2]
            dist, j = tree.query(q[:, :2])
            near = dist < 2.0
            p["z_resid"] = (q[near, 2] - 0.5 * hgt[near] - pts[j[near], 2]).astype(np.float32)
            p["near_lane_frac"] = float(near.mean())
    return p


# -------------------------------------------------------------------------------------------------
# linkage of windows to segments and to each other
# -------------------------------------------------------------------------------------------------
def _unique_hashes(fp: np.ndarray) -> dict[int, int]:
    """hash -> time step, for non-zero hashes that occur exactly once in this scenario
    (a stationary SDC repeats the same hash and carries no timing information)."""
    nz = np.flatnonzero(fp)
    vals, first, counts = np.unique(fp[nz], return_index=True, return_counts=True)
    return {int(v): int(nz[i]) for v, i, c in zip(vals, first, counts, strict=True) if c == 1}


def link_to_segments(seg_fps: dict[int, np.ndarray], win_fps: dict[int, np.ndarray], min_match: int = 20) -> dict:
    """For each window uid: (segment uid, offset, matching steps, steps with any hit). offset is the
    segment time step that corresponds to window step 0."""
    index: dict[int, tuple[int, int] | None] = {}
    for uid, fp in seg_fps.items():
        for h, t in _unique_hashes(fp).items():
            index[h] = None if h in index else (uid, t)
    out = {}
    for wuid, fp in win_fps.items():
        votes: Counter = Counter()
        for h, t in _unique_hashes(fp).items():
            hit = index.get(h)
            if hit is not None:
                votes[(hit[0], hit[1] - t)] += 1
        if votes:
            (seg, off), n = votes.most_common(1)[0]
            if n >= min_match:
                out[wuid] = (seg, off, n, sum(votes.values()))
    return out


def link_among(fps: dict[int, np.ndarray], min_match: int = 20) -> dict:
    """Groups of scenarios that share >= min_match fingerprints at one constant offset.
    Returns {"pairs": {(a, b): (offset_a_minus_b, n)}, "group_of": {uid: root}, "conflicts": int}."""
    inv: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for uid, fp in fps.items():
        for h, t in _unique_hashes(fp).items():
            inv[h].append((uid, t))
    votes: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for lst in inv.values():
        if 2 <= len(lst) <= 16:
            lst.sort()
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    votes[(lst[i][0], lst[j][0])][lst[i][1] - lst[j][1]] += 1
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = {}
    conflicts = 0
    for (a, b), c in votes.items():
        off, n = c.most_common(1)[0]
        if n >= min_match:
            pairs[(a, b)] = (off, n)
            conflicts += int(sum(c.values()) - n > 0.1 * n)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {"pairs": pairs, "group_of": {u: find(u) for u in list(parent)}, "conflicts": conflicts}


def compare_window_to_segment(win: ScenarioArrays, seg: ScenarioArrays, off: int, tol: float = 1e-3) -> dict:
    """Is the window an exact time slice of the segment starting at segment step `off`?"""
    tw = win.n_steps
    a0, a1 = max(0, -off), min(tw, seg.n_steps - off)  # window steps that exist in the segment
    r: dict = {"overlap": int(a1 - a0), "win_tracks": int(win.n_tracks)}
    if a1 <= a0:
        return r
    sl_w, sl_s = slice(a0, a1), slice(a0 + off, a1 + off)
    seg_row = {int(o): i for i, o in enumerate(seg.object_id)}
    seg_active = int((seg.valid[:, sl_s].any(axis=1)).sum())
    win_active = int((win.valid[:, sl_w].any(axis=1)).sum())
    r.update(seg_tracks_active=seg_active, win_tracks_active=win_active)
    shift = (win.origin - seg.origin)[:2]
    id_found = same_valid = same_pos = same_size = same_head = same_vel = 0
    max_dev = 0.0
    for i in range(win.n_tracks):
        j = seg_row.get(int(win.object_id[i]))
        if j is None:
            continue
        id_found += 1
        vw, vs = win.valid[i, sl_w], seg.valid[j, sl_s]
        if not np.array_equal(vw, vs):
            continue
        same_valid += 1
        if not vw.any():
            same_pos += 1
            same_size += 1
            same_head += 1
            same_vel += 1
            continue
        pw = win.xyz[i, sl_w][vw][:, :2].astype(np.float64) + shift
        ps = seg.xyz[j, sl_s][vs][:, :2].astype(np.float64)
        dev = float(np.abs(pw - ps).max())
        max_dev = max(max_dev, dev)
        same_pos += int(dev < tol)
        same_size += int(np.array_equal(win.size[i, sl_w][vw], seg.size[j, sl_s][vs]))
        same_head += int(np.allclose(win.heading[i, sl_w][vw], seg.heading[j, sl_s][vs], atol=1e-6))
        same_vel += int(np.array_equal(win.vel[i, sl_w][vw], seg.vel[j, sl_s][vs]))
    r.update(id_found=id_found, same_valid=same_valid, same_pos=same_pos, same_size=same_size,
             same_heading=same_head, same_vel=same_vel, max_pos_dev=max_dev,
             fp_dims_equal=bool(np.array_equal(win.fp_dims[sl_w], seg.fp_dims[sl_s])),
             fp_sdc_equal=bool(np.array_equal(win.fp_sdc[sl_w], seg.fp_sdc[sl_s])),
             win_cti=int(win.current_time_index), seg_cti=int(seg.current_time_index),
             ooi_equal=bool(set(int(x) for x in win.objects_of_interest)
                            == set(int(x) for x in seg.objects_of_interest)))
    return r


# -------------------------------------------------------------------------------------------------
# aggregation
# -------------------------------------------------------------------------------------------------
def _q(x, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), **{f"p{q}": float(np.percentile(x, q)) for q in qs}, "mean": float(x.mean())}


def _sumc(probes: list[dict], key: str) -> Counter:
    c: Counter = Counter()
    for p in probes:
        c.update(p.get(key, {}))
    return c


def aggregate_tracks(probes: list[dict]) -> dict:
    n = len(probes)
    if n == 0:
        return {"n": 0}
    out: dict = {"n": n}
    out["T"] = dict(Counter(p["T"] for p in probes).most_common(6))
    out["N"] = _q([p["N"] for p in probes])
    out["n_vehicles"] = _q([p["n_veh"] for p in probes])
    out["current_time_index"] = dict(Counter(p["cti"] for p in probes).most_common(5))
    out["types"] = {int(k): int(v) for k, v in _sumc(probes, "types").items()}
    out["flags"] = {name: int(sum(1 for p in probes if p["flags"] & bit)) for bit, name in FLAG_NAMES.items()}
    out["sdc_ok_share"] = float(np.mean([p["sdc_ok"] for p in probes]))
    ok = [p for p in probes if p["sdc_ok"]]
    out["sdc_always_valid_share"] = float(np.mean([p["sdc_valid_frac"] == 1.0 for p in ok])) if ok else None
    out["sdc_valid_frac"] = _q([p["sdc_valid_frac"] for p in ok])
    out["t0"] = _q([p["t0"] for p in probes], qs=(0, 50, 100))
    out["dt_median"] = _q([p["dt_median"] for p in probes], qs=(0, 50, 100))
    out["dt_maxdev"] = _q([p["dt_maxdev"] for p in probes], qs=(50, 99, 100))
    dh = np.sum([p["dt_hist"] for p in probes], axis=0)
    out["dt_share"] = {f"[{DT_BINS[i]},{DT_BINS[i + 1]})": float(dh[i] / dh.sum()) for i in range(len(dh))}
    out["scenarios_with_dropped_frame_share"] = float(np.mean([p["dt_hist"][4:].sum() > 0 for p in probes]))
    out["duration_s"] = _q([p["duration"] for p in probes], qs=(0, 1, 50, 99, 100))
    out["ooi_nonempty_share"] = float(np.mean([p["n_ooi"] > 0 for p in probes]))
    out["ooi_count"] = dict(Counter(p["n_ooi"] for p in probes).most_common(5))
    out["ooi_has_sdc_share"] = float(np.mean([p.get("ooi_has_sdc", False) for p in probes]))
    out["ttp_count"] = _q([p["n_ttp"] for p in probes], qs=(0, 50, 100))
    out["ttp_has_sdc_share"] = float(np.mean([p.get("ttp_has_sdc", False) for p in probes]))
    # SDC box
    dims = Counter(tuple(round(x, 2) for x in p["sdc_size_med"]) for p in ok)
    out["sdc_dims_top"] = [{"lwh": list(k), "n": int(v)} for k, v in dims.most_common(8)]
    out["sdc_dims_distinct"] = len(dims)
    out["sdc_size_ptp_max"] = [float(np.nanmax([p["sdc_size_ptp"][k] for p in ok])) for k in range(3)] if ok else None
    out["sdc_const_dims_share"] = float(np.mean([max(p["sdc_size_ptp"]) < 1e-6 for p in ok])) if ok else None
    # conference-paper scenario filter: SDC >= 5 m/s for >= 5 consecutive seconds
    out["filter_pass_50"] = float(np.mean([p.get("sdc_run_ge5", 0) >= 50 for p in probes]))
    out["filter_pass_51"] = float(np.mean([p.get("sdc_run_ge5", 0) >= 51 for p in probes]))
    out["sdc_mean_speed"] = _q([p["sdc_mean_speed"] for p in ok])
    # validity
    tr = sum(p["veh_tracks"] for p in probes)
    out["veh_tracks"] = int(tr)
    out["veh_tracks_with_gap_share"] = float(sum(p["veh_tracks_with_gap"] for p in probes) / max(tr, 1))
    gh = _sumc(probes, "gap_hist")
    tot = sum(gh.values())
    out["gap_len_cum_share"] = {str(k): float(sum(v for g, v in gh.items() if g <= k) / max(tot, 1))
                                for k in (1, 2, 3, 5, 10, 20)}
    out["gap_count"] = int(tot)
    vs = np.concatenate([np.asarray(p["veh_valid_steps"]) for p in probes]) if probes else np.array([])
    out["veh_valid_steps"] = _q(vs)
    ls = np.concatenate([np.asarray(p.get("len_std_others", [])) for p in probes])
    ws = np.concatenate([np.asarray(p.get("wid_std_others", [])) for p in probes])
    out["other_len_std"] = _q(ls)
    out["other_wid_std"] = _q(ws)
    out["other_len_std_gt_5cm_share"] = float((ls > 0.05).mean()) if ls.size else None
    out["other_len_const_share"] = float((ls < 1e-6).mean()) if ls.size else None
    # reference point and velocity
    for name in ("sdc", "oth"):
        sxx = sum(p[f"ref_{name}_sxx"] for p in probes)
        out[f"ref_point_{name}_m"] = float(sum(p[f"ref_{name}_sxy"] for p in probes) / sxx) if sxx > 0 else None
        out[f"ref_point_{name}_n"] = int(sum(p[f"ref_{name}_n"] for p in probes))
        nv = sum(p[f"vel_{name}_n"] for p in probes)
        out[f"vel_rms_diff_{name}"] = float(np.sqrt(sum(p[f"vel_{name}_ss"] for p in probes) / nv)) if nv else None
        samp = np.concatenate([p[f"vel_{name}_sample"] for p in probes])
        out[f"vel_abs_diff_{name}"] = _q(samp, qs=(50, 90, 99, 100))
        out[f"vel_diff_gt_1ms_share_{name}"] = float((samp > 1.0).mean()) if samp.size else None
    return out


def aggregate_maps(probes: list[dict]) -> dict:
    probes = [p for p in probes if p]
    n = len(probes)
    if n == 0:
        return {"n": 0}
    out: dict = {"n": n}
    out["n_features"] = _q([p["n_features"] for p in probes])
    out["n_points"] = _q([p["n_points"] for p in probes])
    out["n_lanes"] = _q([p["n_lanes"] for p in probes])
    out["kinds"] = {int(k): int(v) for k, v in _sumc(probes, "kinds").items()}
    lane_n = _sumc(probes, "lane_n")
    tot = sum(lane_n.values())
    lane_len: Counter = Counter()
    for p in probes:
        lane_len.update(p["lane_len"])
    wl, nbd, wnb = _sumc(probes, "lane_with_limit"), _sumc(probes, "lanes_no_boundary"), _sumc(probes, "lanes_with_neighbor")
    out["lane_types"] = {
        LANE_TYPE_NAMES.get(k, str(k)): {
            "share_by_count": v / tot, "share_by_length": lane_len[k] / max(sum(lane_len.values()), 1e-9),
            "with_speed_limit": wl[k] / v, "no_boundary_either_side": nbd[k] / v, "with_neighbor": wnb[k] / v}
        for k, v in lane_n.items()}
    out["speed_limits_mph"] = {str(k): int(v) for k, v in sorted(_sumc(probes, "limits").items())}
    sp = np.sum([p["spacing"] for p in probes], axis=0)
    out["point_spacing_share"] = {f"[{SPACING_BINS[i]},{SPACING_BINS[i + 1]})": float(sp[i] / sp.sum())
                                  for i in range(len(sp))}
    out["lanes_with_fewer_than_2_points"] = int(sum(p["short_lanes"] for p in probes))
    out["lanes_interpolating_share"] = float(sum(p["lanes_interpolating"] for p in probes) / max(tot, 1))
    nb = _sumc(probes, "nb")
    out["neighbor_entries"] = {k: int(v) for k, v in nb.items()}
    out["neighbor_asymmetric_share"] = float(nb["asymmetric"] / max(nb["pairs"], 1))
    out["exits"] = {k: int(v) for k, v in _sumc(probes, "exits").items()}
    jt = np.sum([p["joint"] for p in probes], axis=0)
    out["successor_joint_gap_share"] = {f"[{JOINT_BINS[i]},{JOINT_BINS[i + 1]})": float(jt[i] / max(jt.sum(), 1))
                                        for i in range(len(jt))}
    out["lanes_no_exit_share"] = float(sum(p["lanes_no_exit"] for p in probes) / max(tot, 1))
    out["lanes_no_entry_share"] = float(sum(p["lanes_no_entry"] for p in probes) / max(tot, 1))
    out["lane_boundary_rows"] = {k: int(v) for k, v in _sumc(probes, "lb").items()}
    out["lane_boundary_types"] = {int(k): int(v) for k, v in _sumc(probes, "lb_types").items()}
    out["scenarios_with_signals_share"] = float(np.mean([p["sig_rows"] > 0 for p in probes]))
    out["signal_states"] = {int(k): int(v) for k, v in _sumc(probes, "sig_states").items()}
    out["signal_lanes_missing"] = int(sum(p["sig_lane_missing"] for p in probes))
    zr = np.concatenate([p["z_resid"] for p in probes if "z_resid" in p]) if probes else np.array([])
    out["vehicle_bottom_minus_lane_z"] = _q(zr)
    out["vehicle_states_within_2m_of_lane_share"] = _q([p["near_lane_frac"] for p in probes if "near_lane_frac" in p],
                                                       qs=(5, 50, 95))
    # do lane ids and coordinates persist across scenarios?
    seen: dict[int, set] = defaultdict(set)
    count: Counter = Counter()
    for p in probes:
        for fid, key in p["lane_ident"].items():
            seen[fid].add(key)
            count[fid] += 1
    pt_count: Counter = Counter()
    for p in probes:
        pt_count.update({(k[0], k[1]) for k in p["lane_ident"].values()})
    rep = sum(1 for c in pt_count.values() if c >= 2)
    out["lane_start_points_distinct"] = len(pt_count)
    out["lane_start_points_seen_in_2plus_scenarios"] = rep
    out["scenarios_sharing_a_lane_start_point_share"] = float(np.mean(
        [any(pt_count[(k[0], k[1])] >= 2 for k in p["lane_ident"].values()) for p in probes]))
    out["colocation"] = _colocation(probes)
    multi = [fid for fid, c in count.items() if c >= 2]
    out["lane_ids_seen_in_2plus_scenarios"] = len(multi)
    out["lane_ids_total"] = len(count)
    out["of_those_same_geometry_share"] = float(np.mean([len(seen[f]) == 1 for f in multi])) if multi else None
    return out


def _colocation(probes: list[dict], min_shared: int = 5) -> dict:
    """Pairs of scenarios that show the same road: they share >= min_shared lane shapes at one common
    translation. A zero translation means the two scenarios use the same coordinate frame."""
    by_shape: dict[tuple, list[tuple[int, int, int]]] = defaultdict(list)
    for si, p in enumerate(probes):
        for v in p["lane_ident"].values():
            if v[3] is not None:
                by_shape[v[3]].append((si, v[0], v[1]))
    votes: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for lst in by_shape.values():
        if 2 <= len(lst) <= 12:
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    i, j = lst[a], lst[b]
                    if i[0] != j[0]:
                        lo, hi = (i, j) if i[0] < j[0] else (j, i)
                        # translation on a 10 cm grid (coordinates are stored in cm)
                        votes[(lo[0], hi[0])][(round((lo[1] - hi[1]) / 10), round((lo[2] - hi[2]) / 10))] += 1
    pairs = zero = 0
    shift_km = []
    members = set()
    for (i, j), c in votes.items():
        (tx, ty), n = c.most_common(1)[0]
        if n >= min_shared:
            pairs += 1
            members.update((i, j))
            d = float(np.hypot(tx, ty)) / 10.0  # metres
            zero += int(d < 0.3)
            shift_km.append(d / 1000.0)
    return {"colocated_pairs": pairs, "scenarios_in_a_pair_share": len(members) / max(len(probes), 1),
            "same_frame_pairs": zero, "shift_km": _q(shift_km, qs=(0, 50, 100))}


def chain_segments(probes: list[dict], max_dist: float = 3.0, max_dhead: float = 0.2) -> dict:
    """Does the end of one scenario coincide with the start of another (same drive, shared global frame)?"""
    pr = [p for p in probes if "sdc_start" in p]
    if len(pr) < 2:
        return {"n": len(pr)}
    from scipy.spatial import cKDTree

    starts = np.array([p["sdc_start"] for p in pr])
    ends = np.array([p["sdc_end"] for p in pr])
    tree = cKDTree(starts[:, :2])
    dist, j = tree.query(ends[:, :2], k=2)
    hits = 0
    for i in range(len(pr)):
        for d, jj in zip(dist[i], j[i], strict=True):
            if jj != i and d <= max_dist and abs(float(wrap_angle(starts[jj, 2] - ends[i, 2]))) <= max_dhead:
                hits += 1
                break
    span = np.ptp(starts[:, :2], axis=0)
    return {"n": len(pr), "end_to_start_matches": hits, "extent_km": [float(span[0] / 1000), float(span[1] / 1000)]}


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
