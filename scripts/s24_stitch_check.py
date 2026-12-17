"""Stage 24: does stitching windows give back the segment? Checks of womdcut.stitch on DEVELOPMENT data of training_20s.

    python scripts/s24_stitch_check.py [--segments 500] [--out results/validation/stitch_check.json]

(a) Emulation. The development segments of training_20s with at least 185 steps (FLAG_LEN_MISMATCH excluded) of the
    store parts taken in ascending order until there are at least --segments. Each segment is cut at its steps 0, 50
    and 94 into windows of 91 steps (womdcut.segments.window_from_segment) stored the way WOMD stores validation windows
    (emulate), stitched with roles 1, 2, 3 and compared with window_from_segment(seg, 0, 185). Variants: 'exact', and
    'perturbed' (perturb), in which about 1% of the tracks of each overlap get, in one of its two windows, a new object
    id and positions moved by 1-10 cm at the steps of the overlap. The windows keep the segment's timestamps (real
    windows have theirs on a 1e-5 s grid, which (b) includes). (a) cannot test mining status: emulate gives the role-2
    window the segment's objects_of_interest, so ooi_differ is 0 by construction; its output says so (EMULATION_SCOPE).
(b) Real windows. The windows of the store split `training` are linked to the segments of training_20s by fp_sdc and
    by fp_dims (womdcut.segments.link_by_fingerprint, min_match 20, anchors the segment uids). A window is the window of
    a segment at an offset when both linkings say so and neither puts it in a group holding more than one anchor (anchor
    merges: counted, their windows skipped). For the development segments with windows at their steps 0, 50 and 100,
    those three windows are stitched (offsets 0, 50, 100, roles 1, 2, 3) and compared with
    window_from_segment(seg, 0, 191).
Comparison of a pseudo-segment p with its reference r (window_from_segment over p's steps, keyed like p, with p's
objects_of_interest in r's object ids, so that the builders see the same mined pair on both):
  tracks       pairs of tracks of p and r (match_tracks): by object id when the positions agree within MATCH_TOL
               wherever both are valid, the others by state; counts of pairs, of unpaired tracks and of valid masks that
               differ, and the largest absolute differences of the global positions, sizes, headings and velocities of
               the pairs at the steps where both are valid
  scenario     pseudo-segments whose timestamps (largest difference), flags, fingerprints, objects_of_interest (against
               those of the segment that are tracks of r), static map (points in global coordinates, within 1e-3 m) or
               signal rows differ
  events, scenes, opportunity
               the rows of events.scenario_events (the lane changes; the scene row) and of s22's scenario_rows
               (keep_other 1.0; with `step`, the step of their instant t) on p and on r, with p's object ids and track
               indices replaced by those of the paired tracks and the event number dropped (it follows the track order);
               rows paired by KEYS: rows on one side only, paired rows that differ, and by column the rows that differ
               and the largest absolute difference (numbers equal within FLOAT_TOL, NaN equal to NaN, the rest exactly)
Writes --out (JSON: counts and largest differences, summed over the pseudo-segments of each variant, and the
provenance of the code that ran, as in the report of s23). Reads development
segments only; the linking of (b) reads the fingerprints of every segment and window (structure, no outcome). Lowest
CPU and I/O priority.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from womdcut import events, ingest, paths, splits, stitch, store
from womdcut.scenario import FLAG_LEN_MISMATCH, MapArrays, ScenarioArrays, make_uid, split_uid, wrap_angle
from womdcut.segments import link_by_fingerprint, window_from_segment

_spec = importlib.util.spec_from_file_location("s22", Path(__file__).resolve().parent / "s22_opportunity.py")
s22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s22)
_spec23 = importlib.util.spec_from_file_location("s23", Path(__file__).resolve().parent / "s23_stitch_validation.py")
s23 = importlib.util.module_from_spec(_spec23)
_spec23.loader.exec_module(s23)

SPLIT = "training_20s"          # the segments
WINDOWS = "training"            # the real windows of (b)
WINDOW_STEPS = 91
ROLES = (1, 2, 3)
EMULATED = (0, 50, 94)          # segment steps of the emulated windows (a), the layout of the validation windows
REAL = (0, 50, 100)             # segment steps of the real windows (b)
MIN_SEGMENTS = 500              # default of --segments
PERTURB_SHARE = 0.01            # share of the tracks of an overlap changed in the variant 'perturbed'
JITTER_M = (0.01, 0.10)         # m, range of the length of the moves of a changed track
MATCH_TOL = 0.5                 # m, largest planar distance of two tracks paired by match_tracks
FLOAT_TOL = 1e-6                # largest absolute difference of two numbers taken as equal
SEED = 20261217
KEYS = {"events": ("object_id", "step_switch"), "scenes": ("uid",),
        "opportunity": ("step", "cutter_id", "side", "lane_a", "lane_b", "follower_id")}
ID_COLUMNS = ("object_id", "sdc_id", "lag_id", "lead_id", "lag_id_on", "lead_id_on", "cutter_id", "follower_id")
TRACK_COLUMNS = ("track_index", "lag_track", "lead_track", "cutter_track", "follower_track")
DROPPED = ("event",)
MERGED = "anchor merge"
EMULATION_SCOPE = {                                             # written with the results of (a)
    "compared": "tracks, timestamps, flags, fingerprints, map, signal rows, and the rows of events, scenes and "
                "opportunity with the pseudo-segment's objects_of_interest on both sides",
    "not_compared": "mining status: emulate gives the role-2 window the segment's objects_of_interest, so ooi_differ "
                    "is 0 by construction; real windows ((b), real_windows) can differ"}


# ---- windows ------------------------------------------------------------------------------------
def emulate(seg: ScenarioArrays, starts: tuple[int, ...], rng: np.random.Generator) -> list[ScenarioArrays]:
    """Windows of WINDOW_STEPS steps of seg at its steps `starts` (roles ROLES), stored the way WOMD stores validation
    windows: each with its own integer origin (the floor of its SDC's first valid position, or of seg's origin when the
    SDC has none, moved by up to 3 m along each axis) and positions, map points and signal stop points re-based to it;
    the signal rows of its steps, with window-relative sig_t; its own track order (sdc_track_index and ttp_index
    follow); objects_of_interest only on the role-2 window. The timestamps are those of window_from_segment (seg's,
    from 0). Every window gets the uid make_uid('validation', shard, rec) of seg."""
    uid = make_uid("validation", int(seg.shard), int(seg.rec))
    out = []
    for start, role in zip(starts, ROLES, strict=True):
        w = window_from_segment(seg, start, WINDOW_STEPS, uid=uid, scenario_id=seg.scenario_id)
        sdc = w.sdc_track_index
        first = w.origin if sdc < 0 or not w.valid[sdc].any() else (
            w.xyz[sdc, int(np.argmax(w.valid[sdc]))].astype(np.float64) + w.origin)
        origin = np.floor(first) + rng.integers(-3, 4, 3)
        d = w.origin - origin
        perm = rng.permutation(w.n_tracks)
        inv = np.argsort(perm)
        m = w.map
        if m is not None:
            sel = (m.sig_t >= start) & (m.sig_t < start + WINDOW_STEPS)
            m = dataclasses.replace(m, points=(m.points + d).astype(np.float32),
                                    sig_t=(m.sig_t[sel] - start).astype(np.uint16), sig_lane=m.sig_lane[sel],
                                    sig_state=m.sig_state[sel],
                                    sig_stop_xy=(m.sig_stop_xy[sel] + d[:2]).astype(np.float32))
        out.append(dataclasses.replace(
            w, origin=origin, object_id=w.object_id[perm], object_type=w.object_type[perm], valid=w.valid[perm],
            xyz=(w.xyz[perm] + d).astype(np.float32), size=w.size[perm], heading=w.heading[perm], vel=w.vel[perm],
            sdc_track_index=int(inv[sdc]) if sdc >= 0 else -1, ttp_index=inv[w.ttp_index].astype(np.int32),
            objects_of_interest=w.objects_of_interest if role == 2 else np.zeros(0, np.int32), map=m, extra={}))
    return out


def perturb(windows: list[ScenarioArrays], starts: tuple[int, ...],
            rng: np.random.Generator) -> tuple[list[ScenarioArrays], int]:
    """The variant 'perturbed' of windows of WINDOW_STEPS steps at segment steps `starts` (ascending): every object id
    but the SDC's that is valid on a shared step in both windows of an overlap is drawn with probability PERTURB_SHARE;
    in one of the two windows, at random, its track then gets a new object id, above every id of the windows (an entry
    in objects_of_interest follows), and its planar positions at the shared steps where it is valid move by vectors of
    random direction and of length uniform in JITTER_M. Returns new windows (the inputs are not modified) and the
    number of tracks changed."""
    ws = [dataclasses.replace(w, object_id=w.object_id.copy(), xyz=w.xyz.copy(),
                              objects_of_interest=w.objects_of_interest.copy()) for w in windows]
    next_id = max(int(w.object_id.max()) for w in ws if w.n_tracks) + 1
    changed = 0
    for k in range(len(ws) - 1):
        d = starts[k + 1] - starts[k]
        pair = ((ws[k], slice(d, WINDOW_STEPS)), (ws[k + 1], slice(0, WINDOW_STEPS - d)))
        sdc_ids = [w.object_id[w.sdc_track_index] for w, _ in pair if w.sdc_track_index >= 0]
        active = [w.object_id[w.valid[:, steps].any(axis=1)] for w, steps in pair]
        shared = np.setdiff1d(np.intersect1d(*active), sdc_ids)
        for oid in shared[rng.random(shared.size) < PERTURB_SHARE]:
            w, steps = pair[int(rng.integers(2))]
            i = int(np.flatnonzero(w.object_id == oid)[0])
            valid = w.valid[i, steps]
            angle = rng.uniform(0.0, 2.0 * np.pi, valid.size)
            length = np.where(valid, rng.uniform(*JITTER_M, valid.size), 0.0)
            w.xyz[i, steps, 0] += (length * np.cos(angle)).astype(np.float32)
            w.xyz[i, steps, 1] += (length * np.sin(angle)).astype(np.float32)
            w.objects_of_interest[w.objects_of_interest == oid] = next_id
            w.object_id[i] = next_id
            next_id += 1
            changed += 1
    return ws, changed


# ---- comparison ---------------------------------------------------------------------------------
def _planar(s: ScenarioArrays) -> np.ndarray:
    """Global planar positions float64 [N, T, 2] (NaN where invalid)."""
    return s.xyz[..., :2].astype(np.float64) + s.origin[:2]


def _near(pa: np.ndarray, pb: np.ndarray, both: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For pairs of tracks with planar positions pa, pb [n, T, 2] and joint validity both [n, T]: whether they are valid
    together on a step and within MATCH_TOL wherever both are valid, and their mean distance at those steps."""
    dist = np.where(both, np.hypot(pa[..., 0] - pb[..., 0], pa[..., 1] - pb[..., 1]), 0.0)
    n = both.sum(axis=1)
    return (n > 0) & (dist.max(axis=1, initial=0.0) <= MATCH_TOL), dist.sum(axis=1) / np.maximum(n, 1)


def _mutual_nearest(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows, columns) of the finite entries of m that are the only minimum of their row and of their column."""
    if 0 in m.shape:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    row = (m == m.min(axis=1, keepdims=True)) & np.isfinite(m)
    col = (m == m.min(axis=0, keepdims=True)) & np.isfinite(m)
    return np.nonzero(row & col & (row.sum(axis=1, keepdims=True) == 1) & (col.sum(axis=0, keepdims=True) == 1))


def match_tracks(p: ScenarioArrays, r: ScenarioArrays) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs (i, j) of tracks of p and r (one timeline) that show one object: first the tracks of one object id that
    are valid together on a step and within MATCH_TOL wherever both are valid; then, among the tracks left, those of one
    object type that meet the same condition and are each the other's nearest by mean planar distance, without a tie.
    Returns (i, j, the number of pairs made by state)."""
    gp, gr = _planar(p), _planar(r)
    _, i, j = np.intersect1d(p.object_id, r.object_id, return_indices=True)
    near, _ = _near(gp[i], gr[j], p.valid[i] & r.valid[j])
    i, j = i[near], j[near]
    free_p, free_r = np.setdiff1d(np.arange(p.n_tracks), i), np.setdiff1d(np.arange(r.n_tracks), j)
    mean = np.full((free_p.size, free_r.size), np.inf)
    for a, k in enumerate(free_p):
        ok, dist = _near(gp[k][None], gr[free_r], p.valid[k][None] & r.valid[free_r])
        ok &= r.object_type[free_r] == p.object_type[k]
        mean[a, ok] = dist[ok]
    bi, bj = _mutual_nearest(mean)
    return np.concatenate([i, free_p[bi]]), np.concatenate([j, free_r[bj]]), int(bi.size)


def _largest(diff: np.ndarray, both: np.ndarray) -> float:
    """Largest absolute value of diff [n, T, ...] at the steps where both [n, T] is True (0 when there is none)."""
    return float(np.abs(diff[both]).max(initial=0.0))


def compare_tracks(p: ScenarioArrays, r: ScenarioArrays, i: np.ndarray, j: np.ndarray, n_state: int) -> dict:
    """The counts and largest differences `tracks` of the module docstring for the pairs (i, j) of match_tracks."""
    vp, vr = p.valid[i], r.valid[j]
    both = vp & vr
    moved = np.where(both, np.abs(p.xyz[i].astype(np.float64) + p.origin - r.xyz[j].astype(np.float64) - r.origin)
                     .max(axis=-1), 0.0)
    pair_of = dict(zip(i.tolist(), j.tolist(), strict=True))
    return {"tracks_p": p.n_tracks, "tracks_ref": r.n_tracks, "paired_by_id": int(i.size) - n_state,
            "paired_by_state": n_state, "only_p": p.n_tracks - int(i.size), "only_ref": r.n_tracks - int(j.size),
            "valid_differs": int((vp != vr).any(axis=1).sum()), "valid_steps_differ": int((vp != vr).sum()),
            "moved_over_1mm": int((moved.max(axis=1, initial=0.0) > 1e-3).sum()),
            "sdc_not_paired_with_sdc": int(pair_of.get(p.sdc_track_index, -1) != r.sdc_track_index),
            "max": {"position_m": float(moved.max(initial=0.0)), "size_m": _largest(p.size[i] - r.size[j], both),
                    "heading_rad": _largest(wrap_angle(p.heading[i] - r.heading[j]), both),
                    "velocity_mps": _largest(p.vel[i] - r.vel[j], both)}}


def same_static_map(p: ScenarioArrays, r: ScenarioArrays) -> bool:
    """p and r have maps with equal static fields and points within 1e-3 m in global coordinates, or neither has a
    map."""
    a, b = p.map, r.map
    if a is None or b is None:
        return a is b
    static = [f.name for f in dataclasses.fields(MapArrays) if f.name != "points" and not f.name.startswith("sig_")]
    return (all(np.array_equal(getattr(a, n), getattr(b, n), equal_nan=True) for n in static)
            and a.points.shape == b.points.shape
            and bool(np.allclose(a.points + p.origin, b.points + r.origin, rtol=0.0, atol=1e-3)))


def same_signals(p: ScenarioArrays, r: ScenarioArrays) -> bool:
    """p and r have the same signal rows at p's steps, the stop points within 1e-3 m in global coordinates (or neither
    has a map)."""
    rows = []
    for s in (p, r):
        if s.map is None:
            return p.map is r.map is None
        m = s.map
        sel = np.flatnonzero(m.sig_t < p.n_steps)
        o = sel[np.lexsort((m.sig_lane[sel], m.sig_t[sel]))]
        rows.append((m.sig_t[o], m.sig_lane[o], m.sig_state[o], m.sig_stop_xy[o].astype(np.float64) + s.origin[:2]))
    (ta, la, sa, xa), (tb, lb, sb, xb) = rows
    return (ta.shape == tb.shape and np.array_equal(ta, tb) and np.array_equal(la, lb) and np.array_equal(sa, sb)
            and bool(np.allclose(xa, xb, rtol=0.0, atol=1e-3, equal_nan=True)))


def compare_scenario(p: ScenarioArrays, r: ScenarioArrays, ooi_differs: bool) -> dict:
    """The counts `scenario` of the module docstring (ooi_differs: p's objects_of_interest are not the segment's)."""
    same_fp = np.array_equal(p.fp_sdc, r.fp_sdc) and np.array_equal(p.fp_dims, r.fp_dims)
    return {"timestamps_max_s": float(np.abs(p.timestamps - r.timestamps).max(initial=0.0)),
            "flags_differ": int(p.flags != r.flags), "fingerprints_differ": int(not same_fp),
            "ooi_differ": int(ooi_differs), "map_differs": int(not same_static_map(p, r)),
            "signals_differ": int(not same_signals(p, r))}


def builders(s: ScenarioArrays) -> dict[str, list[dict]]:
    """Rows of the builders on s: lane changes and the scene row (events.scenario_events), opportunity rows (s22) with
    `step`, the step of s whose timestamp is their instant t."""
    rows, scene = events.scenario_events(s)
    step = {float(x): i for i, x in enumerate(s.timestamps)}
    opportunity = [{**row, "step": step[row["t"]]} for row in s22.scenario_rows(s, keep_other=1.0)]
    return {"events": rows, "scenes": [scene], "opportunity": opportunity}


def mapped(rows: list[dict], ids: dict[int, int] | None = None, tracks: dict[int, int] | None = None) -> list[dict]:
    """Copies of builder rows without the DROPPED columns; with `ids` and `tracks` (object id and track index of p ->
    those of r), ID_COLUMNS and TRACK_COLUMNS replaced: an id without a pair stays, a track index without a pair
    becomes None, -1 (no object) stays -1."""
    out = []
    for row in rows:
        row = {c: v for c, v in row.items() if c not in DROPPED}
        if ids is not None:
            for c in ID_COLUMNS:
                if c in row and row[c] != -1:
                    row[c] = ids.get(int(row[c]), int(row[c]))
            for c in TRACK_COLUMNS:
                if c in row and row[c] != -1:
                    row[c] = tracks.get(int(row[c]))
        out.append(row)
    return out


def _number(v) -> bool:
    return isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool | np.bool_)


def _differs(a, b) -> tuple[bool, float]:
    """Whether two cells differ (numbers by more than FLOAT_TOL, NaN equal to NaN, the rest exactly) and their absolute
    difference (NaN unless both are finite numbers)."""
    if _number(a) and _number(b):
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) != math.isnan(b), math.nan
        return abs(a - b) > FLOAT_TOL, abs(a - b)
    return bool(a != b), math.nan


def compare_rows(rows_p: list[dict], rows_r: list[dict], keys: tuple[str, ...]) -> dict:
    """Rows of p and of r paired by the values of `keys` (the rows of one key in the order of their repr): rows_p,
    rows_ref, duplicate_keys (keys of more than one row of a side), only_p, only_ref, paired, differ (paired rows that
    differ in a column), and by_column: for every column, the paired rows that differ in it and, among those that are
    numbers, the largest absolute difference (max_abs)."""
    def by_key(rows: list[dict]) -> dict[tuple, list[dict]]:
        out: dict[tuple, list[dict]] = {}
        for row in rows:
            out.setdefault(tuple(row[k] for k in keys), []).append(row)
        return {k: sorted(v, key=repr) for k, v in out.items()}

    a, b = by_key(rows_p), by_key(rows_r)
    res = {"rows_p": len(rows_p), "rows_ref": len(rows_r),
           "duplicate_keys": sum(len(v) > 1 for side in (a, b) for v in side.values()),
           "only_p": 0, "only_ref": 0, "paired": 0, "differ": 0, "by_column": {}}
    for key in a.keys() | b.keys():
        x, y = a.get(key, []), b.get(key, [])
        res["only_p"] += max(0, len(x) - len(y))
        res["only_ref"] += max(0, len(y) - len(x))
        for u, v in zip(x, y, strict=False):        # the rows beyond the shorter side are counted above
            res["paired"] += 1
            differs = False
            for c in sorted(u.keys() | v.keys()):
                bad, d = _differs(u.get(c), v.get(c))
                if bad:
                    differs = True
                    col = res["by_column"].setdefault(c, {"rows": 0})
                    col["rows"] += 1
                    if not math.isnan(d):
                        col["max_abs"] = max(col.get("max_abs", 0.0), d)
            res["differ"] += differs
    return res


def compare(p: ScenarioArrays, seg: ScenarioArrays) -> dict:
    """The comparisons of the module docstring for the pseudo-segment p, whose step 0 is step 0 of seg."""
    r = window_from_segment(seg, 0, p.n_steps, uid=p.uid, scenario_id=p.scenario_id,
                            current_time_index=p.current_time_index)
    i, j, n_state = match_tracks(p, r)
    ids = dict(zip(p.object_id[i].tolist(), r.object_id[j].tolist(), strict=True))
    tracks = dict(zip(i.tolist(), j.tolist(), strict=True))
    ooi = np.array([ids.get(o, o) for o in p.objects_of_interest.tolist()], dtype=np.int32)
    seg_ooi = set(seg.objects_of_interest.tolist()) & set(r.object_id.tolist())
    out = {"tracks": compare_tracks(p, r, i, j, n_state),
           "scenario": compare_scenario(p, r, set(ooi.tolist()) != seg_ooi)}
    rows_p, rows_r = builders(p), builders(dataclasses.replace(r, objects_of_interest=ooi))
    for name, keys in KEYS.items():
        out[name] = compare_rows(mapped(rows_p[name], ids, tracks), mapped(rows_r[name]), keys)
    return out


def check(windows: list[ScenarioArrays], starts: tuple[int, ...], seg: ScenarioArrays) -> dict:
    """Stitch windows at segment steps `starts` (the first 0; roles ROLES) and compare the pseudo-segment with seg: the
    counts of one pseudo-segment, for merge()."""
    try:
        p, qa = stitch.stitch_windows(windows, list(starts), list(ROLES))
    except stitch.StitchError as exc:
        return {"segments": 1, "stitch_errors": {exc.reason: 1}}
    return {"segments": 1, "qa": {k: int(v) for k, v in qa.items()}, **compare(p, seg)}


def merge(total: dict, part: dict) -> dict:
    """Adds `part` into `total` and returns it: ints are summed, floats keep the larger value, dicts are merged key by
    key."""
    for k, v in part.items():
        if isinstance(v, dict):
            merge(total.setdefault(k, {}), v)
        elif isinstance(v, float):
            total[k] = max(total.get(k, v), v)
        else:
            total[k] = total.get(k, 0) + int(v)
    return total


# ---- (a) emulation ------------------------------------------------------------------------------
def development_segments(n_min: int) -> dict[int, set[int]]:
    """Store part -> uids of its development segments with at least EMULATED[-1] + WINDOW_STEPS (185) steps and without
    FLAG_LEN_MISMATCH, for the parts in ascending order until there are at least n_min."""
    index = store.read_index(SPLIT)
    uid = index.column("uid").to_numpy().astype(np.int64)
    part = index.column("part").to_numpy().astype(np.int64)
    usable = ((index.column("n_steps").to_numpy() >= EMULATED[-1] + WINDOW_STEPS)
              & ((index.column("flags").to_numpy() & FLAG_LEN_MISMATCH) == 0)
              & np.array([splits.is_dev(SPLIT, split_uid(int(u))[1]) for u in uid]))
    out: dict[int, set[int]] = {}
    for p in np.unique(part):
        if sum(map(len, out.values())) >= n_min:
            break
        if (sel := uid[usable & (part == p)]).size:
            out[int(p)] = set(sel.tolist())
    return out


def emulation(n_min: int) -> dict:
    """(a) of the module docstring: {"parts", "scope" (EMULATION_SCOPE), "exact", "perturbed"}, the variants with
    their summed counts."""
    chosen = development_segments(n_min)
    out: dict = {"parts": sorted(chosen), "scope": EMULATION_SCOPE, "exact": {}, "perturbed": {}}
    for part, uids in chosen.items():
        t0 = time.perf_counter()
        for seg in store.read_part(SPLIT, part):
            if seg.uid not in uids:
                continue
            rng = np.random.default_rng([SEED, int(seg.uid)])
            windows = emulate(seg, EMULATED, rng)
            perturbed, n_changed = perturb(windows, EMULATED, rng)
            merge(out["exact"], check(windows, EMULATED, seg))
            merge(out["perturbed"], {"tracks_perturbed": n_changed, **check(perturbed, EMULATED, seg)})
        print(f"[emulation] part {part:03d}: {len(uids)} segments, {time.perf_counter() - t0:.0f} s", flush=True)
    return out


# ---- (b) real windows ---------------------------------------------------------------------------
def fingerprints(split: str, column: str) -> dict[int, np.ndarray]:
    """uid -> the per-step fingerprint `column` (fp_sdc or fp_dims) of every scenario of `split` in the store, read by
    column projection."""
    out: dict[int, np.ndarray] = {}
    for part in store.list_parts(split):
        tab = pq.read_table(store.part_path(split, part, "tracks"), columns=["uid", column])
        col = tab.column(column).combine_chunks()
        values, offsets = col.values.to_numpy(), col.offsets.to_numpy()
        for r, u in enumerate(tab.column("uid").to_pylist()):
            out[int(u)] = values[offsets[r]:offsets[r + 1]].copy()
    return out


def window_links() -> tuple[dict[int, dict[int, int]], dict]:
    """Segment uid -> {offset: window uid} of the windows of WINDOWS that belong to a segment of SPLIT ((b) of the
    module docstring), and the counts of the linking: windows; linked; disagree (linked to a segment by one linking
    only, or to different segments or offsets); no_segment; in_anchor_merges (windows skipped); groups with anchor
    merges by linking."""
    where: dict[str, dict[int, object]] = {}
    merges = {}
    for name in ("fp_sdc", "fp_dims"):                # one fingerprint in memory at a time
        segs, wins = fingerprints(SPLIT, name), fingerprints(WINDOWS, name)
        anchors, uids = set(segs), sorted(wins)
        res = link_by_fingerprint(segs | wins, anchors=anchors, min_match=stitch.MIN_MATCH)
        del segs, wins
        merged = {u for m in res.anchor_merges for u in m}
        merges[name] = len(res.anchor_merges)
        where[name] = {u: MERGED if res.segment_uid[u] in merged else
                       (res.segment_uid[u], res.offset[u]) if res.segment_uid[u] in anchors else None for u in uids}
    counts: Counter = Counter()
    found: dict[int, dict[int, int]] = {}
    for u in uids:
        a, b = where["fp_sdc"][u], where["fp_dims"][u]
        if MERGED in (a, b):
            counts["in_anchor_merges"] += 1
        elif a is None and b is None:
            counts["no_segment"] += 1
        elif a != b:
            counts["disagree"] += 1
        else:
            counts["linked"] += 1
            found.setdefault(a[0], {})[a[1]] = u
    return found, {"windows": len(uids), **dict(sorted(counts.items())), "groups_with_anchor_merges": merges}


def real_windows() -> dict:
    """(b) of the module docstring: the linking counts, the development segments with windows (at REAL), those left
    out (FLAG_LEN_MISMATCH) and the summed counts of the stitched ones."""
    found, linking = window_links()
    dev = [s for s in sorted(found) if splits.is_dev(SPLIT, split_uid(s)[1])]
    full = [s for s in dev if set(REAL) <= found[s].keys()]
    out: dict = {"linking": linking, "development_segments_with_windows": len(dev),
                 "development_segments_with_windows_at_0_50_100": len(full), "left_out_len_mismatch": 0, "stitched": {}}
    ix_seg, ix_win = store.read_index(SPLIT), store.read_index(WINDOWS)
    t0 = time.perf_counter()
    for s in full:
        seg = store.load_scenario(s, index=ix_seg)
        if seg.flags & FLAG_LEN_MISMATCH:
            out["left_out_len_mismatch"] += 1
            continue
        windows = [store.load_scenario(found[s][o], index=ix_win) for o in REAL]
        merge(out["stitched"], check(windows, REAL, seg))
    print(f"[real windows] {len(full)} segments, {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segments", type=int, default=MIN_SEGMENTS, help="least number of development segments of (a)")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "validation" / "stitch_check.json")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    t0 = time.perf_counter()
    prov = s23.provenance()                      # the code that ran the check (as in s23's report)
    real = real_windows()                        # first: the linking needs the most memory
    res = {"emulation": emulation(a.segments), "real_windows": real, "seconds": round(time.perf_counter() - t0),
           "provenance": prov}
    paths.assert_not_in_repo(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    for name, block in (("exact", res["emulation"]["exact"]), ("perturbed", res["emulation"]["perturbed"]),
                        ("real windows", real["stitched"])):
        print(name, json.dumps({k: block.get(k) for k in ("segments", "stitch_errors", "tracks", "scenario")}))
        for table in KEYS:
            t = block.get(table, {})
            print(f"   {table}: {t.get('rows_p')} rows / {t.get('rows_ref')} reference, only one side "
                  f"{t.get('only_p')} / {t.get('only_ref')}, differ {t.get('differ')}")
    print(f"done in {res['seconds']} s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
