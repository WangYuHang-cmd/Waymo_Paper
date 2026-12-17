"""Tests of womdcut.stitch. Windows are cut from synthetic segments with window_from_segment and stored the way WOMD
stores validation windows (own integer origin, own track order, window-relative signal steps, timestamps from 0, the
mined pair on the middle window only); grouping and stitching must give back the segment. Files are written under
pytest's tmp_path only; the last test reads a few development segments of the real store and is skipped without it.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import drives, events, splits, stitch, store, synth
from womdcut.fphash import fp_dims_series, fp_sdc_series
from womdcut.proto_io import parse_scenario
from womdcut.scenario import (
    FLAG_LEN_MISMATCH,
    FLAG_UNKNOWN_FIELDS,
    KIND_LANE,
    TYPE_CYCLIST,
    TYPE_PEDESTRIAN,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    split_uid,
    wrap_angle,
)
from womdcut.segments import link_by_fingerprint, window_from_segment

SDC = 2          # track index of the SDC in every synthetic segment
SDC_ID = 7       # its object id, the same in every segment (one vehicle)
TRIPLE = ([0, 50, 94], [1, 2, 3])
INDEX_KEYS = {"event", "track_index", "lag_track", "lead_track", "cutter_track", "follower_track"}


# ---- synthetic data -----------------------------------------------------------------------------
def drive(seed: int, n_steps: int) -> np.ndarray:
    """Raw float64 [n_steps, 3] SDC centre along a drive: 9 m/s on a gentle random curve far from the global origin."""
    rng = np.random.default_rng(seed)
    heading = 0.4 + np.cumsum(rng.normal(0.0, 0.01, n_steps))
    xy = np.array([4321.123, -2789.456]) + np.cumsum(0.9 * np.stack([np.cos(heading), np.sin(heading)], -1), axis=0)
    return np.column_stack([xy, 12.3 + 0.002 * np.arange(n_steps)])


def make_map(n_steps: int, centre: np.ndarray, origin: np.ndarray) -> MapArrays:
    """Three lane features near `centre` (raw float64 [3]) and two signal lanes with a state at every step; the second
    lane's stop point is absent (NaN). Coordinates relative to `origin`."""
    n_feat, n_pts = 3, 5
    raw = centre + np.array([[2.0 * i, 3.5 * f - 3.5, 0.0] for f in range(n_feat) for i in range(n_pts)])
    stop = np.tile([[centre[0] + 9.0, centre[1] - 3.5], [np.nan, np.nan]], (n_steps, 1))
    i32, i64, u8 = (np.zeros(0, dtype=t) for t in (np.int32, np.int64, np.uint8))
    return MapArrays(
        feat_id=np.arange(500, 500 + n_feat, dtype=np.int64), kind=np.full(n_feat, KIND_LANE, np.uint8),
        subtype=np.full(n_feat, 2, np.uint8), speed_limit_mph=np.full(n_feat, 25.0, np.float32),
        interpolating=np.zeros(n_feat, bool), pt_start=np.arange(0, n_feat * n_pts, n_pts, dtype=np.int32),
        n_pts=np.full(n_feat, n_pts, np.int32), points=(raw - origin).astype(np.float32),
        entry_ptr=np.zeros(n_feat + 1, np.int32), entry_ids=i64, exit_ptr=np.zeros(n_feat + 1, np.int32),
        exit_ids=i64, nb_lane=i32, nb_side=u8, nb_feat_id=i64, nb_self_start=i32, nb_self_end=i32,
        nb_nbr_start=i32, nb_nbr_end=i32, nb_bnd_ptr=np.zeros(1, np.int32), nbb_start=i32, nbb_end=i32,
        nbb_feat_id=i64, nbb_type=u8, lb_lane=i32, lb_side=u8, lb_start=i32, lb_end=i32, lb_feat_id=i64, lb_type=u8,
        ss_feat=i32, ss_lane_ptr=np.zeros(1, np.int32), ss_lane_ids=i64,
        sig_t=np.repeat(np.arange(n_steps), 2).astype(np.uint16), sig_lane=np.tile(np.array([500, 501]), n_steps),
        sig_state=((np.arange(2 * n_steps) // 9) % 3 + 4).astype(np.uint8),
        sig_stop_xy=(stop - origin[:2]).astype(np.float32),
    )


def make_segment(seed: int, sdc: np.ndarray, *, first_id: int = 100, n_tracks: int = 20) -> ScenarioArrays:
    """A segment along the SDC path `sdc` (raw float64 [T, 3]). Track SDC is the SDC (object id SDC_ID, always valid,
    fixed box); the others move with it plus a random walk and have object ids first_id, first_id + 3, ..., one
    validity interval of at least 20 steps with a few gaps of 1-3 steps (a track valid on both sides of an overlap of
    windows is valid inside it), box sizes that jitter at every step (unique fp_dims), and one pedestrian and one
    cyclist among them. Fingerprints come from the raw values, as in the parser; objects_of_interest lists track 4
    (always valid) and the SDC."""
    rng = np.random.default_rng(seed)
    n_steps = len(sdc)
    spread = np.concatenate([rng.uniform(-40.0, 40.0, (n_tracks, 2)), np.zeros((n_tracks, 1))], axis=1)
    raw = sdc[None] + spread[:, None] + np.cumsum(rng.normal(0.0, 0.05, (n_tracks, n_steps, 3)) * [1, 1, 0], axis=1)
    raw[SDC] = sdc
    steps = np.arange(n_steps)
    a = rng.integers(0, n_steps - 20, n_tracks)
    valid = (steps >= a[:, None]) & (steps < (a + rng.integers(20, n_steps, n_tracks))[:, None])
    for i in range(n_tracks):
        for g in rng.integers(0, n_steps, 3):
            valid[i, g:g + int(rng.integers(1, 4))] = False
    valid[[SDC, 4]] = True
    object_type = np.full(n_tracks, TYPE_VEHICLE, np.uint8)
    object_type[[5, 9]] = TYPE_PEDESTRIAN, TYPE_CYCLIST
    base = rng.uniform([3.5, 1.6, 1.4], [6.0, 2.2, 2.0], (n_tracks, 1, 3))
    size = (base + rng.normal(0.0, 0.01, (n_tracks, n_steps, 3))).astype(np.float32)
    size[SDC] = np.float32([5.29, 2.33, 2.33])
    object_id = (first_id + 3 * np.arange(n_tracks)).astype(np.int32)
    object_id[SDC] = SDC_ID
    origin = np.floor(sdc[0])
    xyz = (raw - origin).astype(np.float32)
    heading = wrap_angle(0.4 + np.cumsum(rng.normal(0.0, 0.02, (n_tracks, n_steps)), axis=1)).astype(np.float32)
    vel = np.gradient(raw[..., :2], 0.1, axis=1).astype(np.float32)
    fp_sdc = fp_sdc_series(raw[SDC, :, 0], raw[SDC, :, 1], valid[SDC])
    fp_dims = fp_dims_series(size, valid, object_type == TYPE_VEHICLE)
    for arr in (xyz, size, heading, vel):
        arr[~valid] = np.nan
    return ScenarioArrays(
        uid=make_uid("synthetic", 0, seed), scenario_id=f"seg{seed}", split="synthetic", shard=0, rec=seed,
        timestamps=3.0 + 0.1 * steps, current_time_index=-1, sdc_track_index=SDC,
        objects_of_interest=np.array([object_id[4], SDC_ID], np.int32), ttp_index=np.zeros(0, np.int32),
        ttp_difficulty=np.zeros(0, np.int32), origin=origin, object_id=object_id, object_type=object_type,
        valid=valid, xyz=xyz, size=size, heading=heading, vel=vel, fp_sdc=fp_sdc, fp_dims=fp_dims,
        flags=FLAG_UNKNOWN_FIELDS, map=make_map(n_steps, sdc[0], origin),
    )


def emulate(seg: ScenarioArrays, starts: list[int], roles: list[int], uids: list[int], seed: int = 0) -> list[ScenarioArrays]:
    """Windows of 91 steps of `seg` at `starts`, stored as WOMD stores validation windows: an own integer origin (the
    floor of the window's first SDC position, moved by a few metres) with positions, map points and signal stop points
    re-based; signal steps relative to the window; timestamps from 0 on a 1e-5 s grid; an own track order
    (sdc_track_index and ttp_index follow it); objects_of_interest only on the role-2 window."""
    rng = np.random.default_rng(seed)
    out = []
    for start, role, uid in zip(starts, roles, uids, strict=True):
        w = window_from_segment(seg, start, uid=uid, scenario_id=f"{seg.scenario_id}/{start}")
        sdc = w.sdc_track_index
        first = w.xyz[sdc, int(np.argmax(w.valid[sdc]))].astype(np.float64) + w.origin
        origin = np.floor(first) + rng.integers(-3, 4, 3)
        d = w.origin - origin
        perm = rng.permutation(w.n_tracks)
        inv = np.argsort(perm)
        m = seg.map
        sel = (m.sig_t >= start) & (m.sig_t < start + w.n_steps)
        own_map = dataclasses.replace(m, points=(m.points + d).astype(np.float32),
                                      sig_t=(m.sig_t[sel] - start).astype(np.uint16), sig_lane=m.sig_lane[sel],
                                      sig_state=m.sig_state[sel], sig_stop_xy=(m.sig_stop_xy[sel] + d[:2]).astype(np.float32))
        out.append(dataclasses.replace(
            w, origin=origin, timestamps=np.round(w.timestamps, 5), object_id=w.object_id[perm],
            object_type=w.object_type[perm], valid=w.valid[perm], xyz=(w.xyz[perm] + d).astype(np.float32),
            size=w.size[perm], heading=w.heading[perm], vel=w.vel[perm], sdc_track_index=int(inv[sdc]),
            ttp_index=inv[w.ttp_index].astype(np.int32),
            objects_of_interest=w.objects_of_interest if role == 2 else np.zeros(0, np.int32), map=own_map, extra={}))
    return out


def window_uids(n: int, rec: int = 0) -> list[int]:
    """Uids of n windows in shards 3, 13, 23, ... (parts 0, 1, 2, ... of a store with ten shards per part)."""
    return [make_uid("validation", 10 * k + 3, rec + k) for k in range(n)]


def hand_made(uid: int, tracks: dict[int, tuple[np.ndarray, np.ndarray]], origin=(0.0, 0.0, 0.0)) -> ScenarioArrays:
    """A window of vehicles without a map: object id -> (raw planar positions float64 [T, 2], valid [T]); id SDC_ID
    is the SDC."""
    ids = np.array(list(tracks), dtype=np.int32)
    valid = np.stack([tracks[o][1] for o in tracks])
    n, t = valid.shape
    raw = np.concatenate([np.stack([tracks[o][0] for o in tracks]), np.zeros((n, t, 1))], axis=-1)
    org = np.array(origin, dtype=np.float64)
    xyz = (raw - org).astype(np.float32)
    size = np.broadcast_to(np.float32([4.5, 1.9, 1.6]), (n, t, 3)).copy()
    heading, vel = np.zeros((n, t), np.float32), np.zeros((n, t, 2), np.float32)
    for arr in (xyz, size, heading, vel):
        arr[~valid] = np.nan
    sdc = int(np.flatnonzero(ids == SDC_ID)[0])
    _, shard, rec = split_uid(uid)
    return ScenarioArrays(
        uid=uid, scenario_id=f"w{uid}", split="validation", shard=shard, rec=rec, timestamps=0.1 * np.arange(t),
        current_time_index=10, sdc_track_index=sdc, objects_of_interest=np.zeros(0, np.int32),
        ttp_index=np.zeros(0, np.int32), ttp_difficulty=np.zeros(0, np.int32), origin=org, object_id=ids,
        object_type=np.full(n, TYPE_VEHICLE, np.uint8), valid=valid, xyz=xyz, size=size, heading=heading, vel=vel,
        fp_sdc=fp_sdc_series(raw[sdc, :, 0], raw[sdc, :, 1], valid[sdc]),
        fp_dims=fp_dims_series(size, valid, np.ones(n, bool)), flags=0,
    )


# ---- comparisons --------------------------------------------------------------------------------
def track_rows(p: ScenarioArrays, ref: ScenarioArrays) -> np.ndarray:
    """Index into ref's tracks of each track of p (by object id); p and ref must hold the same object ids."""
    row = {o: i for i, o in enumerate(ref.object_id.tolist())}
    assert sorted(p.object_id.tolist()) == sorted(row)
    return np.array([row[o] for o in p.object_id.tolist()], dtype=np.int64)


def reference(p: ScenarioArrays, seg: ScenarioArrays, start: int) -> ScenarioArrays:
    """window_from_segment over the span of the pseudo-segment p, keyed like p."""
    return window_from_segment(seg, start, p.n_steps, uid=p.uid, scenario_id=p.scenario_id,
                               current_time_index=p.current_time_index)


def assert_equals_segment(p: ScenarioArrays, seg: ScenarioArrays, start: int, atol: float = 1e-4) -> None:
    """The pseudo-segment p equals window_from_segment(seg, start, p.n_steps) in global coordinates, track for track
    (matched by object id), with the segment's signal rows of that span."""
    ref = reference(p, seg, start)
    idx = track_rows(p, ref)
    np.testing.assert_array_equal(p.object_type, ref.object_type[idx])
    np.testing.assert_array_equal(p.valid, ref.valid[idx])
    np.testing.assert_allclose(p.xyz + p.origin, ref.xyz[idx] + ref.origin, rtol=0, atol=atol)
    for name in ("size", "heading", "vel"):
        np.testing.assert_array_equal(getattr(p, name), getattr(ref, name)[idx], err_msg=name)
    assert p.object_id[p.sdc_track_index] == SDC_ID == ref.object_id[ref.sdc_track_index]
    np.testing.assert_allclose(p.timestamps, ref.timestamps, rtol=0, atol=2e-5)
    np.testing.assert_array_equal(p.fp_sdc, ref.fp_sdc)
    np.testing.assert_array_equal(p.fp_dims, ref.fp_dims)
    assert p.flags == ref.flags
    m, sm = p.map, seg.map
    np.testing.assert_allclose(m.points + p.origin, sm.points + seg.origin, rtol=0, atol=atol)
    np.testing.assert_array_equal(m.feat_id, sm.feat_id)
    sel = (sm.sig_t >= start) & (sm.sig_t < start + p.n_steps)
    np.testing.assert_array_equal(m.sig_t, sm.sig_t[sel] - start)
    np.testing.assert_array_equal(m.sig_lane, sm.sig_lane[sel])
    np.testing.assert_array_equal(m.sig_state, sm.sig_state[sel])
    np.testing.assert_allclose(m.sig_stop_xy + p.origin[:2], sm.sig_stop_xy[sel] + seg.origin[:2], rtol=0, atol=atol)


def assert_same(a: ScenarioArrays, b: ScenarioArrays) -> None:
    """Every persisted field equal (dtype and value, NaN included)."""
    for f in dataclasses.fields(ScenarioArrays):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name == "map":
            for g in dataclasses.fields(MapArrays):
                assert getattr(x, g.name).dtype == getattr(y, g.name).dtype, g.name
                np.testing.assert_array_equal(getattr(x, g.name), getattr(y, g.name), err_msg=g.name)
        elif isinstance(x, np.ndarray):
            assert x.dtype == y.dtype, f.name
            np.testing.assert_array_equal(x, y, err_msg=f.name)
        elif f.name != "extra":
            assert x == y, f.name


def assert_same_rows(a: list[dict], b: list[dict], keys: tuple[str, ...]) -> None:
    """Builder rows equal up to track indices and row order: sorted by `keys`, floats to 1e-3 (NaN equal), the rest
    exactly."""
    def norm(rows: list[dict]) -> list[dict]:
        rows = [{k: v for k, v in r.items() if k not in INDEX_KEYS} for r in rows]
        return sorted(rows, key=lambda r: tuple(round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys))
    a, b = norm(a), norm(b)
    assert len(a) == len(b)
    for ra, rb in zip(a, b, strict=True):
        assert ra.keys() == rb.keys()
        for k, x in ra.items():
            if isinstance(x, float) and isinstance(rb[k], float):
                assert x == pytest.approx(rb[k], rel=1e-3, abs=1e-3, nan_ok=True), k
            else:
                assert x == rb[k], k


@functools.cache
def s22():
    """scripts/s22_opportunity.py as a module."""
    spec = importlib.util.spec_from_file_location("s22", Path(__file__).resolve().parents[1] / "scripts" / "s22_opportunity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def assert_same_builder_output(p: ScenarioArrays, ref: ScenarioArrays) -> int:
    """events.scenario_events and s22's scenario_rows (keep_other 1.0) agree on p and ref; returns the number of
    lane changes and opportunity rows (a check without any is empty)."""
    rows_p, scene_p = events.scenario_events(p)
    rows_r, scene_r = events.scenario_events(ref)
    assert_same_rows([scene_p], [scene_r], ("uid",))
    assert_same_rows(rows_p, rows_r, ("object_id", "step_switch"))
    scenario_rows = s22().scenario_rows
    opp_p, opp_r = scenario_rows(p, keep_other=1.0), scenario_rows(ref, keep_other=1.0)
    assert_same_rows(opp_p, opp_r, ("t", "cutter_id", "side", "lane_a", "lane_b", "follower_id"))
    return len(rows_p) + len(opp_p)


# ---- stitch_windows -----------------------------------------------------------------------------
@pytest.mark.parametrize(("starts", "roles"), [TRIPLE, ([0, 50], [1, 2]), ([50, 94], [2, 3]), ([50], [2])])
def test_stitched_windows_equal_the_segment(starts: list[int], roles: list[int]) -> None:
    seg = make_segment(1, drive(1, 185))
    uids = window_uids(len(starts))
    windows = emulate(seg, starts, roles, uids)
    offsets = [s - starts[0] for s in starts]
    p, qa = stitch.stitch_windows(windows[::-1], offsets[::-1], roles[::-1])        # any order
    assert_equals_segment(p, seg, starts[0])

    anchor = windows[roles.index(2)]
    assert (p.uid, p.split, p.shard, p.rec, p.scenario_id) == (
        make_uid("validation_seg", anchor.shard, anchor.rec), "validation_seg", anchor.shard, anchor.rec,
        anchor.scenario_id)
    np.testing.assert_array_equal(p.origin, anchor.origin)
    assert p.n_steps == offsets[-1] + 91 and p.current_time_index == offsets[roles.index(2)] + 10
    np.testing.assert_array_equal(p.objects_of_interest, seg.objects_of_interest)
    assert p.ttp_index.size == p.ttp_difficulty.size == 0 and p.ttp_index.dtype == p.ttp_difficulty.dtype == np.int32
    assert p.extra == {"windows": uids, "offsets": offsets}
    active = sum(int(seg.valid[:, b:a + 91].any(axis=1).sum()) for a, b in zip(starts, starts[1:], strict=False))
    assert qa == {"links_id": active, "links_position": 0, "id_rejected_distance": 0, "unlinked_in_overlap": 0,
                  "chains_without_state": 0, "id_collisions": 0, "type_disagreements": 0, "ooi_not_found": 0,
                  "ooi_without_state": 0, "tracks": reference(p, seg, starts[0]).n_tracks, "same_map_ids": True}
    store.validate_scenario(p)


def test_every_step_comes_from_the_window_that_owns_it() -> None:
    seg = make_segment(2, drive(2, 185))
    windows = emulate(seg, *TRIPLE, window_uids(3))
    marked = [dataclasses.replace(w, heading=w.heading + np.float32(0.5 * (k + 1))) for k, w in enumerate(windows)]
    p, _ = stitch.stitch_windows(marked, [0, 50, 94], [1, 2, 3])
    ref = reference(p, seg, 0)
    owner = np.repeat([0, 1, 2], [70, 47, 68])                     # steps 0-69, 70-116, 117-184
    mark = np.rint((p.heading - ref.heading[track_rows(p, ref)]) / 0.5) - 1
    np.testing.assert_array_equal(mark[p.valid], np.broadcast_to(owner, p.valid.shape)[p.valid])
    for t in range(p.n_steps):                                      # no vehicle twice: as many as in the owner
        k = owner[t]
        assert p.valid[:, t].sum() == marked[k].valid[:, t - TRIPLE[0][k]].sum()


@pytest.mark.parametrize(("new_id", "jitter", "counts"), [
    (999, 0.02, {"links_position": 1, "id_rejected_distance": 0, "unlinked_in_overlap": 0, "id_collisions": 0}),
    (None, 0.1, {"links_position": 1, "id_rejected_distance": 1, "unlinked_in_overlap": 0, "id_collisions": 0}),
    (None, 0.8, {"links_position": 0, "id_rejected_distance": 1, "unlinked_in_overlap": 2, "id_collisions": 1}),
])
def test_a_track_that_changes_id_or_moves(new_id: int | None, jitter: float, counts: dict) -> None:
    """A vehicle of window 3 shifted by `jitter` metres (and given a new id): within ID_TOL it keeps the id link, within
    POS_TOL it is linked by position under the anchor's id, beyond it stays a separate track that never shares a step
    with its other part."""
    seg = make_segment(3, drive(3, 185))
    windows = emulate(seg, *TRIPLE, window_uids(3))
    w3 = windows[2]
    i = next(i for i in range(w3.n_tracks) if i != w3.sdc_track_index and w3.object_type[i] == TYPE_VEHICLE
             and w3.valid[i, :23].sum() >= 5 and w3.valid[i, 23:47].sum() >= 5)   # on both sides of step 117
    old = int(w3.object_id[i])
    ids, xyz = w3.object_id.copy(), w3.xyz.copy()
    ids[i] = old if new_id is None else new_id
    xyz[i, :, 0] += np.float32(jitter)
    windows[2] = dataclasses.replace(w3, object_id=ids, xyz=xyz)
    p, qa = stitch.stitch_windows(windows, [0, 50, 94], [1, 2, 3])
    assert {k: qa[k] for k in counts} == counts
    if jitter < stitch.POS_TOL:
        assert_equals_segment(p, seg, 0, atol=jitter + 1e-3)       # the chain keeps the anchor's id
        return
    j_old = int(np.flatnonzero(p.object_id == old)[0])
    j_new = int(np.flatnonzero(p.object_id == max(int(w.object_id.max()) for w in windows) + 1)[0])
    assert not (p.valid[j_old] & p.valid[j_new]).any()
    assert p.valid[j_new].any() and not p.valid[j_new, :117].any()


def test_an_ambiguous_position_match_stays_unlinked() -> None:
    """Track 10 of window 1 has two candidates in window 2 at the same mean distance (0.25 m): no link. With one
    candidate it is linked, and the chain takes the anchor's id; a farther second candidate stays alone."""
    steps = np.arange(141)
    early, late = steps <= 90, (steps >= 50) & (steps <= 90)

    def line(y: float) -> np.ndarray:
        return np.column_stack([0.5 * steps, np.full(steps.size, y)])
    sdc = (line(0.0), np.ones(141, bool))

    def pair(second: dict[int, float]) -> tuple[ScenarioArrays, dict]:
        w1 = hand_made(make_uid("validation", 1, 1), {SDC_ID: (sdc[0][:91], sdc[1][:91]),
                                                     10: (line(10.0)[:91], early[:91])})
        w2 = hand_made(make_uid("validation", 1, 2), {SDC_ID: (sdc[0][50:], sdc[1][50:])}
                       | {o: (line(y)[50:], late[50:]) for o, y in second.items()}, origin=(3.0, -2.0, 0.0))
        return stitch.stitch_windows([w1, w2], [0, 50], [1, 2])

    p, qa = pair({20: 10.25, 30: 9.75})
    assert (qa["links_id"], qa["links_position"], qa["unlinked_in_overlap"], qa["tracks"]) == (1, 0, 3, 4)
    at = {o: p.valid[list(p.object_id).index(o)] for o in (10, 20, 30)}
    assert at[10][:70].all() and not at[10][70:].any() and at[20][70:91].all() and at[30][70:91].all()

    p, qa = pair({20: 10.25})
    assert (qa["links_position"], qa["unlinked_in_overlap"], qa["tracks"]) == (1, 0, 2)
    assert sorted(p.object_id.tolist()) == [SDC_ID, 20] and p.valid[list(p.object_id).index(20), :91].all()

    p, qa = pair({20: 10.25, 30: 9.6})
    assert (qa["links_position"], qa["unlinked_in_overlap"], qa["tracks"]) == (1, 1, 3)
    assert sorted(p.object_id.tolist()) == [SDC_ID, 20, 30]


def test_timestamps_are_shifted_to_a_common_base_or_refused() -> None:
    seg = make_segment(4, drive(4, 185))
    windows = emulate(seg, *TRIPLE, window_uids(3))
    moved = [windows[0], dataclasses.replace(windows[1], timestamps=windows[1].timestamps + 2.5), windows[2]]
    p, _ = stitch.stitch_windows(moved, [0, 50, 94], [1, 2, 3])
    assert_equals_segment(p, seg, 0)
    ts = windows[1].timestamps.copy()
    ts[5] += 0.01                                                   # one shared step 10 ms off
    with pytest.raises(stitch.StitchError, match="timestamps") as err:
        stitch.stitch_windows([windows[0], dataclasses.replace(windows[1], timestamps=ts), windows[2]],
                              [0, 50, 94], [1, 2, 3])
    assert err.value.reason == "timestamps"


def test_bad_groups_raise() -> None:
    seg = make_segment(5, drive(5, 185))
    windows = emulate(seg, *TRIPLE, window_uids(3))
    w3 = windows[2]
    other = next(i for i in range(w3.n_tracks) if i != w3.sdc_track_index and w3.object_type[i] == TYPE_VEHICLE)
    ids = windows[0].object_id.copy()
    ids[1] = ids[0]
    cases = {
        "sdc": ([windows[0], windows[1], dataclasses.replace(w3, sdc_track_index=other)], [0, 50, 94], [1, 2, 3]),
        "gap": (windows[:2], [0, 91], [1, 2]),
        "anchor": (windows[:2], [0, 50], [1, 3]),
        "offsets": (windows[:2], [5, 55], [1, 2]),
        "ids": ([dataclasses.replace(windows[0], object_id=ids), windows[1]], [0, 50], [1, 2]),
        "input": (windows[:2], [0, 50], [1]),
    }
    for reason, (ws, offsets, roles) in cases.items():
        with pytest.raises(stitch.StitchError) as err:
            stitch.stitch_windows(ws, offsets, roles)
        assert err.value.reason == reason and isinstance(err.value, ValueError)
    no_sdc = dataclasses.replace(windows[1], sdc_track_index=-1)
    with pytest.raises(stitch.StitchError, match="sdc"):
        stitch.stitch_windows([windows[0], no_sdc], [0, 50], [1, 2])


# ---- groups -------------------------------------------------------------------------------------
def test_groups_patterns_rescue_roles_and_anchors(tmp_path: Path) -> None:
    rec = iter(range(0, 1000, 3))
    cases: dict[str, list[ScenarioArrays]] = {}

    def add(name: str, seg: ScenarioArrays, starts: list[int], roles: list[int]) -> None:
        cases[name] = emulate(seg, starts, roles, window_uids(len(starts), next(rec)), seed=len(cases))

    add("triple", make_segment(10, drive(10, 185)), *TRIPLE)
    add("first_middle", make_segment(11, drive(11, 185)), [0, 50], [1, 2])
    add("middle_third", make_segment(12, drive(12, 185)), [50, 94], [2, 3])
    add("middle", make_segment(13, drive(13, 185)), [50], [2])
    add("first", make_segment(14, drive(14, 185)), [0], [1])
    add("bad_layout", make_segment(15, drive(15, 185)), [0, 30], [2, 1])
    add("sdc_disagrees", make_segment(16, drive(16, 185)), *TRIPLE)
    add("rescue", make_segment(17, drive(17, 185)), *TRIPLE)
    path = drive(18, 260)                                           # two segments of one drive, 30 steps apart
    add("drive_a", make_segment(19, path[0:185]), [50], [2])        # drive steps 50-140
    add("drive_b", make_segment(20, path[30:215], first_id=300), [70], [1])   # drive steps 100-190: 50 steps later
    add("blank_middle", make_segment(21, drive(21, 185)), *TRIPLE)
    rng = np.random.default_rng(0)
    w3 = cases["sdc_disagrees"][2]
    cases["sdc_disagrees"][2] = dataclasses.replace(w3, fp_sdc=rng.integers(1, 1 << 63, 91, dtype=np.uint64))
    w1 = cases["rescue"][0]
    cases["rescue"][0] = dataclasses.replace(w1, fp_dims=rng.integers(1, 1 << 63, 91, dtype=np.uint64))
    w2 = cases["blank_middle"][1]
    cases["blank_middle"][1] = dataclasses.replace(w2, objects_of_interest=np.zeros(0, np.int32))

    by_part: dict[int, list[ScenarioArrays]] = {}
    for w in (w for ws in cases.values() for w in ws):
        by_part.setdefault(w.shard // 10, []).append(w)
    for part, ws in by_part.items():
        store.write_part(ws, "validation", part, tmp_path)
    store.write_index("validation", tmp_path)

    windows = stitch.read_windows(root=tmp_path)
    every = {w.uid: w for ws in cases.values() for w in ws}
    assert sorted(windows["uid"]) == sorted(every) and list(windows.columns) == [
        "uid", "part", "scenario_id", "lists_ooi", "fp_sdc", "fp_dims"]
    for r in windows.itertuples():
        w = every[r.uid]
        assert (r.part, r.scenario_id, r.lists_ooi) == (w.shard // 10, w.scenario_id, bool(w.objects_of_interest.size))
        np.testing.assert_array_equal(r.fp_sdc, w.fp_sdc)
        np.testing.assert_array_equal(r.fp_dims, w.fp_dims)

    table, report = stitch.groups(windows, root=tmp_path)
    assert list(table.columns) == list(stitch._COLUMNS) and table["window_uid"].is_monotonic_increasing
    rows = table.set_index("window_uid")

    def check(name: str, roles: list[int], offsets: list[int], how: str, why: str | None) -> None:
        got = rows.loc[[w.uid for w in cases[name]]]
        assert got["role"].tolist() == roles and got["offset"].tolist() == offsets, name
        assert (got["how"] == how).all() and got["drop_reason"].tolist() == [why] * len(roles), name
        assert got["scenario_id"].tolist() == [w.scenario_id for w in cases[name]]
        if why is None:
            anchor = cases[name][roles.index(2)]
            assert (got["seg_uid"] == make_uid("validation_seg", anchor.shard, anchor.rec)).all(), name
            assert (got["part"] == anchor.shard // 10).all() and got["kept"].all(), name
        else:
            assert (got["seg_uid"] == 0).all() and (got["part"] == -1).all() and not got["kept"].any(), name

    check("triple", [1, 2, 3], [0, 50, 94], "fp_dims", None)
    check("first_middle", [1, 2], [0, 50], "fp_dims", None)
    check("middle_third", [2, 3], [0, 44], "fp_dims", None)
    check("middle", [2], [0], "single", None)
    check("first", [0], [0], "single", "mining unknown")
    check("bad_layout", [0, 0], [0, 30], "fp_dims", "pattern")
    check("sdc_disagrees", [0, 0, 0], [0, 50, 94], "fp_dims", "fp_sdc disagrees")
    check("rescue", [1, 2, 3], [0, 50, 94], "rescued", None)
    check("drive_a", [2], [0], "single", None)                     # the fp_sdc link to drive_b is never merged
    check("drive_b", [0], [0], "single", "mining unknown")
    check("blank_middle", [1, 2, 3], [0, 50, 94], "fp_dims", "mining unknown")    # its middle window lists nothing

    assert report == {
        "windows": len(every),
        "candidate_groups": {"0": 5, "0,44": 2, "0,50": 1, "0,50,94": 3, "other": 1},
        "dropped_groups": {"fp_sdc disagrees": 1, "mining unknown": 3, "pattern": 1},
        "dropped_windows": {"fp_sdc disagrees": 3, "mining unknown": 5, "pattern": 2},
        "mining_unknown": {"0": 2, "0,50,94": 1},
        "kept_groups": {"0": 2, "0,44": 1, "0,50": 1, "0,50,94": 2},
        "kept_windows": 12,
        "sdc_links_across": 2, "sdc_pairs_not_linked": 0, "rescue_checks": 2, "rescue_checks_failed": 1,
        "rescues": 1, "cross_segment_links": 1, "role13_with_ooi": 0,
        "linking": report["linking"],
    }
    assert all(v["conflicts"] == v["contradictions"] == 0 for v in report["linking"].values())
    assert stitch.links_path() == events.default_root() / "links" / "validation.parquet"


def test_fp_sdc_agreement_is_tested_pair_by_pair(tmp_path: Path) -> None:
    """Two drives, each with a triple (drive steps 60-244) and the windows 2 and 3 of a second segment that starts at
    drive step 5 and skips drive step 128 (a dropped frame). Those two windows agree with the triple's first window
    before the skip and with its second after it, on more steps than the triple's own windows share, so the offsets
    link_by_fingerprint propagates on fp_sdc put the triple's second window 49 steps after its first instead of 50.
    G2 must keep the first drive's triple, and on the second drive, whose first window has no fp_dims match, the
    rescue must find offset 50 from the pair's own votes. Pairs of windows of the two segments are linked only where
    the skip lies outside the steps they share (third window of the triple and third of the other segment)."""
    cases = {}
    for k, seed in enumerate((60, 70)):
        path = drive(seed, 260)
        triple = make_segment(seed + 1, path[60:245])
        other = make_segment(seed + 2, np.concatenate([path[5:128], path[129:191]]), first_id=300)
        cases[k] = (emulate(triple, *TRIPLE, window_uids(3, 10 * k), seed=seed),
                    emulate(other, [50, 94], [2, 3], window_uids(2, 10 * k + 5), seed=seed + 1))
    t1 = cases[1][0]
    t1[0] = dataclasses.replace(t1[0], fp_dims=np.random.default_rng(1).integers(1, 1 << 63, 91, dtype=np.uint64))
    every = [w for pair in cases.values() for ws in pair for w in ws]
    for part in {w.shard // 10 for w in every}:
        store.write_part([w for w in every if w.shard // 10 == part], "validation", part, tmp_path)
    store.write_index("validation", tmp_path)
    windows = stitch.read_windows(root=tmp_path)

    by_sdc = link_by_fingerprint(dict(zip(windows["uid"], windows["fp_sdc"], strict=True)), min_match=stitch.MIN_MATCH)
    for triple, _ in cases.values():                                # the forest is off by one step
        assert by_sdc.offset[triple[1].uid] - by_sdc.offset[triple[0].uid] == 49

    table, report = stitch.groups(windows, root=tmp_path)
    rows = table.set_index("window_uid")
    for k, how in ((0, "fp_dims"), (1, "rescued")):
        triple, other = cases[k]
        got = rows.loc[[w.uid for w in triple]]
        assert got["offset"].tolist() == [0, 50, 94] and got["role"].tolist() == [1, 2, 3], k
        assert got["kept"].all() and (got["how"] == how).all(), k
        assert (got["seg_uid"] == make_uid("validation_seg", triple[1].shard, triple[1].rec)).all(), k
        got = rows.loc[[w.uid for w in other]]
        assert got["offset"].tolist() == [0, 44] and got["role"].tolist() == [2, 3] and got["kept"].all(), k
    assert {k: report[k] for k in ("candidate_groups", "dropped_groups", "kept_groups", "mining_unknown")} == {
        "candidate_groups": {"0": 1, "0,44": 3, "0,50,94": 1}, "dropped_groups": {},
        "kept_groups": {"0,44": 2, "0,50,94": 2}, "mining_unknown": {}}
    # links: per drive the third windows; on the second drive also the rescued first and second windows
    assert {k: report[k] for k in ("sdc_links_across", "sdc_pairs_not_linked", "rescue_checks", "rescue_checks_failed",
                                   "rescues", "cross_segment_links")} == {
        "sdc_links_across": 3, "sdc_pairs_not_linked": 8, "rescue_checks": 1, "rescue_checks_failed": 0,
        "rescues": 1, "cross_segment_links": 2}
    assert report["linking"]["fp_sdc"]["contradictions"] >= 2


# ---- the store, drives and the builders ---------------------------------------------------------
def test_pseudo_segments_round_trip_through_the_store_and_form_drives(tmp_path: Path) -> None:
    path = drive(30, 260)
    segs = [make_segment(31, path[0:185]), make_segment(32, path[30:215], first_id=300),
            make_segment(33, drive(34, 185))]
    pseudo = [stitch.stitch_windows(emulate(seg, *TRIPLE, window_uids(3, 10 * k), seed=k), [0, 50, 94], [1, 2, 3])[0]
              for k, seg in enumerate(segs)]
    store.write_part(pseudo, "validation_seg", 1, tmp_path)
    assert store.write_index("validation_seg", tmp_path) == tmp_path / "index" / "validation_seg.parquet"
    assert store.list_parts("validation_seg", tmp_path) == [1]
    back = list(store.read_part("validation_seg", 1, tmp_path))
    for p, q in zip(pseudo, back, strict=True):
        assert_same(p, q)
    assert_same(store.load_scenario(pseudo[1].uid, tmp_path), pseudo[1])
    d = drives.components_of({q.uid: q.fp_sdc for q in back}, lambda u: splits.is_dev(*split_uid(u)[:2]))
    d = d.set_index("uid")
    assert d.loc[back[0].uid, "drive"] == d.loc[back[1].uid, "drive"] and d.loc[back[0].uid, "n_drive"] == 2
    assert d.loc[back[2].uid, "n_drive"] == 1 and not d["dev"].any()


def test_builders_see_the_segment_through_the_stitched_windows() -> None:
    """Two lane changes across the ownership boundaries (crossings at 7.5 s and 12.5 s): events and opportunity rows
    of the stitched windows equal those of the segment."""
    road = synth.straight_road(n_lanes=3, length=420.0)
    vehicles = [
        synth.VehicleSpec(5.29, 2.33, 2.33, lane=1, s0=40.0, speed=13.0),                                       # SDC
        synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=55.0, speed=13.6, lane_change=synth.LaneChange(5.5, 4.0, 1)),
        synth.VehicleSpec(4.9, 2.0, 1.7, lane=2, s0=20.0, speed=13.4, lane_change=synth.LaneChange(10.5, 4.0, 1)),
        synth.VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=120.0, speed=13.0),
        synth.VehicleSpec(5.0, 2.1, 1.8, lane=2, s0=70.0, speed=12.5),
    ]
    proto, truth = synth.build_scenario(road, vehicles, T=185, sdc=0, objects_of_interest=(1, 0), pos_noise=0.02)
    seg = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    p, _ = stitch.stitch_windows(emulate(seg, *TRIPLE, window_uids(3)), [0, 50, 94], [1, 2, 3])
    ref = reference(p, seg, 0)
    assert len(truth["lane_changes"]) == 2
    assert assert_same_builder_output(p, ref) > 2


REAL_INDEX = store.index_path("training_20s")


@pytest.mark.skipif(not REAL_INDEX.exists(), reason="needs the compact store of training_20s")
def test_builders_on_real_development_segments() -> None:
    """A few development segments of training_20s cut into three emulated windows and stitched: the builders give
    what they give on the segment (the reference carries the pseudo-segment's objects_of_interest)."""
    index = store.read_index("training_20s")
    frame = pd.DataFrame({"uid": index.column("uid").to_numpy().astype(np.int64),
                          "n_steps": index.column("n_steps").to_numpy(), "flags": index.column("flags").to_numpy(),
                          "n_vehicles": index.column("n_vehicles").to_numpy()})
    dev = np.array([splits.is_dev("training_20s", split_uid(int(u))[1]) for u in frame["uid"]])
    usable = dev & (frame["n_steps"] >= 185) & ((frame["flags"] & FLAG_LEN_MISMATCH) == 0) & (frame["n_vehicles"] >= 40)
    n_checked = 0
    for k, uid in enumerate(frame.loc[usable, "uid"].sort_values().head(3)):
        seg = store.load_scenario(int(uid), index=index)
        p, qa = stitch.stitch_windows(emulate(seg, *TRIPLE, window_uids(3, 10 * k), seed=k), [0, 50, 94], [1, 2, 3])
        assert qa["links_position"] == qa["id_collisions"] == qa["unlinked_in_overlap"] == 0
        ref = dataclasses.replace(reference(p, seg, 0), objects_of_interest=p.objects_of_interest)
        n_checked += assert_same_builder_output(p, ref)
    assert n_checked > 0
