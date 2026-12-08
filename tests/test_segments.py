"""Tests of womdcut.segments on synthetic data built directly with numpy (no protos, no WOMD files)."""
from __future__ import annotations

from collections import Counter
from dataclasses import fields

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from womdcut.fphash import fp_dims_series, fp_sdc_series
from womdcut.scenario import (
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    FLAG_UNKNOWN_FIELDS,
    TYPE_PEDESTRIAN,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    wrap_angle,
)
from womdcut.segments import _equal_pairs, _KeyCounter, dedup_events, link_by_fingerprint, window_from_segment

# no time limit per example (the machine is shared) and no example database (nothing is written to disk)
PROPERTY = {"deadline": None, "database": None}
SDC = 3          # track index of the SDC in every synthetic segment
STARTS = [0, 13, 29, 47, 66, 90, 108]   # irregular window starts; 108 + 91 = 199


# ---- synthetic data -----------------------------------------------------------------------------
def make_segment(
    seed: int,
    uid: int,
    *,
    n_steps: int = 199,
    n_tracks: int = 30,
    stationary: tuple[int, int] | None = None,
    sdc_invalid: tuple[int, int] | None = None,
    size_jitter: bool = True,
    always_valid: bool = False,
    transform: tuple[float, float, float] | None = None,
) -> ScenarioArrays:
    """A segment with random-walk tracks. Fingerprints are computed from the RAW values as in the parser.

    stationary   (a, b): the SDC keeps the bit-identical raw position on steps a..b-1.
    sdc_invalid  (a, b): the SDC state is invalid on steps a..b-1.
    size_jitter  box sizes change slightly at every step (else constant per track).
    always_valid every track is valid at every step (else random intervals with dropouts).
    transform    (angle rad, dx m, dy m): rotate then translate all raw positions (a different global frame).
    """
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-60.0, 60.0, (n_tracks, 1, 2)) + np.array([5000.0, -3000.0])
    xy = xy + np.cumsum(rng.normal([1.0, 0.0], [0.3, 0.2], (n_tracks, n_steps, 2)), axis=1)   # float64 [N, T, 2]
    heading = wrap_angle(np.cumsum(rng.normal(0.0, 0.02, (n_tracks, n_steps)), axis=1))
    base = rng.uniform([3.5, 1.6, 1.4], [6.0, 2.2, 2.0], (n_tracks, 1, 3))
    jitter = rng.normal(0.0, 0.01, (n_tracks, n_steps, 3))
    size = (base + (jitter if size_jitter else 0.0)).astype(np.float32) + np.zeros((1, n_steps, 1), np.float32)

    # validity: one interval per track with a few dropouts; fixed special cases for the window tests
    a = rng.integers(0, n_steps - 40, n_tracks)
    b = a + rng.integers(20, n_steps, n_tracks)
    steps = np.arange(n_steps)
    valid = (steps >= a[:, None]) & (steps < b[:, None]) & (rng.random((n_tracks, n_steps)) > 0.03)
    if always_valid:
        valid[:] = True
    else:
        valid[0] = steps >= 150          # only present late
        valid[1] = steps < 15            # only present early
    valid[SDC] = True
    if sdc_invalid is not None:
        valid[SDC, sdc_invalid[0]:sdc_invalid[1]] = False
    if stationary is not None:
        xy[SDC, stationary[0]:stationary[1]] = xy[SDC, stationary[0]]
    if transform is not None:
        ang, dx, dy = transform
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        xy = xy @ rot.T + np.array([dx, dy])
        heading = wrap_angle(heading + ang)

    object_type = rng.choice(np.array([1, 1, 1, 1, 2, 3], dtype=np.uint8), n_tracks)
    object_type[SDC] = TYPE_VEHICLE
    object_type[0] = TYPE_VEHICLE
    object_type[1] = TYPE_VEHICLE
    fp_sdc = fp_sdc_series(xy[SDC, :, 0], xy[SDC, :, 1], valid[SDC])
    fp_dims = fp_dims_series(size, valid, object_type == TYPE_VEHICLE)

    origin = np.concatenate([np.floor(xy.reshape(-1, 2).mean(axis=0)), [0.0]])
    xyz = np.zeros((n_tracks, n_steps, 3), dtype=np.float32)
    xyz[..., :2] = (xy - origin[:2]).astype(np.float32)
    vel = (np.gradient(xy, 0.1, axis=1)).astype(np.float32)
    heading = heading.astype(np.float32)
    for arr in (xyz, size, heading, vel):
        arr[~valid] = np.nan

    return ScenarioArrays(
        uid=uid,
        scenario_id=f"seg{uid}",
        split="synthetic",
        shard=0,
        rec=0,
        timestamps=np.arange(n_steps) * 0.1 + 7.0,
        current_time_index=10,
        sdc_track_index=SDC,
        objects_of_interest=np.array([100, 101], dtype=np.int32),
        ttp_index=np.array([0, 5, 1, SDC, 7], dtype=np.int32),
        ttp_difficulty=np.array([1, 2, 1, 0, 2], dtype=np.int32),
        origin=origin,
        object_id=(100 + rng.permutation(500)[:n_tracks]).astype(np.int32),
        object_type=object_type,
        valid=valid,
        xyz=xyz,
        size=size,
        heading=heading,
        vel=vel,
        fp_sdc=fp_sdc,
        fp_dims=fp_dims,
        flags=FLAG_UNKNOWN_FIELDS,
        map=MapArrays(**{f.name: np.zeros(0) for f in fields(MapArrays)}),
    )


def cut_windows(seg: ScenarioArrays, uids: list[int], starts: list[int] = STARTS) -> dict[int, ScenarioArrays]:
    return {u: window_from_segment(seg, s, uid=u, scenario_id=f"w{u}") for u, s in zip(uids, starts, strict=True)}


def shuffled(d: dict, seed: int = 0) -> dict:
    keys = list(d)
    np.random.default_rng(seed).shuffle(keys)
    return {k: d[k] for k in keys}


def random_fp(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(1, 1 << 63, n, dtype=np.uint64)


# ---- window_from_segment ------------------------------------------------------------------------
def test_window_slices_and_remaps():
    seg = make_segment(1, uid=make_uid("synthetic", 0, 0))
    uid = make_uid("synthetic", 2, 5)
    win = window_from_segment(seg, 20, uid=uid, scenario_id="w")
    keep = seg.valid[:, 20:111].any(axis=1)
    assert not keep[0] and not keep[1] and keep[SDC]              # tracks 0 and 1 have no state in this window

    assert (win.uid, win.scenario_id, win.split, win.shard, win.rec) == (uid, "w", "synthetic", 2, 5)
    assert win.n_steps == 91 and win.n_tracks == int(keep.sum()) and win.current_time_index == 10
    np.testing.assert_allclose(win.timestamps, np.arange(91) * 0.1, atol=1e-9)
    np.testing.assert_array_equal(win.object_id, seg.object_id[keep])
    np.testing.assert_array_equal(win.object_type, seg.object_type[keep])
    np.testing.assert_array_equal(win.valid, seg.valid[keep, 20:111])
    for name in ("xyz", "size", "heading", "vel"):
        np.testing.assert_array_equal(getattr(win, name), getattr(seg, name)[keep, 20:111])
    assert win.valid.any(axis=1).all()

    # indices are remapped, ids are not
    assert win.object_id[win.sdc_track_index] == seg.object_id[SDC]
    ttp_kept = keep[seg.ttp_index]                                   # entries 0 and 2 point at dropped tracks
    assert not ttp_kept[0] and not ttp_kept[2] and ttp_kept[3]
    np.testing.assert_array_equal(win.object_id[win.ttp_index], seg.object_id[seg.ttp_index[ttp_kept]])
    np.testing.assert_array_equal(win.ttp_difficulty, seg.ttp_difficulty[ttp_kept])
    assert win.ttp_index.dtype == np.int32 and win.ttp_difficulty.dtype == np.int32
    np.testing.assert_array_equal(win.objects_of_interest, seg.objects_of_interest)

    # fingerprints: slicing equals recomputing on the window
    np.testing.assert_array_equal(win.fp_sdc, seg.fp_sdc[20:111])
    np.testing.assert_array_equal(win.fp_dims, seg.fp_dims[20:111])
    np.testing.assert_array_equal(win.fp_dims, fp_dims_series(win.size, win.valid, win.is_vehicle))

    assert win.map is seg.map
    np.testing.assert_array_equal(win.origin, seg.origin)
    assert win.origin is not seg.origin
    np.testing.assert_array_equal(win.global_xy(win.sdc_track_index), seg.global_xy(SDC)[20:111])
    assert win.flags == FLAG_UNKNOWN_FIELDS
    assert win.extra == {"segment_uid": seg.uid, "segment_start": 20}
    assert seg.n_tracks == 30 and seg.n_steps == 199             # the segment is untouched


def test_window_sdc_flags_and_dropped_sdc():
    seg = make_segment(2, uid=1, sdc_invalid=(40, 140))
    seg.flags |= FLAG_SDC_GAPS                                      # as the parser would flag this segment
    assert window_from_segment(seg, 0, 40, uid=2, scenario_id="a").flags == FLAG_UNKNOWN_FIELDS   # no gap in here
    gaps = window_from_segment(seg, 20, uid=3, scenario_id="b")
    assert gaps.flags == FLAG_UNKNOWN_FIELDS | FLAG_SDC_GAPS and gaps.sdc_track_index >= 0
    assert (gaps.split, gaps.shard, gaps.rec) == (seg.split, seg.shard, seg.rec)   # uid 3 is not a scenario key

    gone = window_from_segment(seg, 45, 60, uid=4, scenario_id="c")              # SDC invalid throughout
    assert gone.sdc_track_index == -1 and gone.flags == FLAG_UNKNOWN_FIELDS | FLAG_SDC_INVALID
    assert not gone.fp_sdc.any()
    assert seg.object_id[SDC] not in gone.object_id
    ttp_kept = seg.valid[seg.ttp_index, 45:105].any(axis=1)
    assert not ttp_kept[3] and gone.ttp_index.size == ttp_kept.sum()
    np.testing.assert_array_equal(gone.object_id[gone.ttp_index], seg.object_id[seg.ttp_index[ttp_kept]])

    seg.object_type[SDC] = TYPE_PEDESTRIAN
    assert window_from_segment(seg, 0, 40, uid=5, scenario_id="d").flags & FLAG_SDC_INVALID


def test_window_timestamp_flags_are_recomputed():
    """A dropped frame of the segment flags only the windows that contain it."""
    seg = make_segment(3, uid=1)
    seg.timestamps = seg.timestamps.copy()
    seg.timestamps[150:] += 0.1                                     # the step 149 -> 150 lasts 0.2 s
    seg.flags |= FLAG_TS_IRREGULAR | FLAG_TS_DROPPED                # as the parser would flag this segment
    early = window_from_segment(seg, 0, uid=2, scenario_id="a")      # steps 0..90
    assert early.flags == FLAG_UNKNOWN_FIELDS
    late = window_from_segment(seg, 100, uid=3, scenario_id="b")     # steps 100..190 contain the step
    assert late.flags == FLAG_UNKNOWN_FIELDS | FLAG_TS_IRREGULAR | FLAG_TS_DROPPED
    # a segment whose timestamps were synthesised (regular grid, FLAG_TS_IRREGULAR set) keeps the bit
    synth_ts = make_segment(3, uid=4)
    synth_ts.flags |= FLAG_TS_IRREGULAR
    assert window_from_segment(synth_ts, 0, uid=5, scenario_id="c").flags == FLAG_UNKNOWN_FIELDS | FLAG_TS_IRREGULAR


def test_window_argument_checks():
    seg = make_segment(3, uid=1)
    whole = window_from_segment(seg, 0, 199, uid=2, scenario_id="all")
    assert whole.n_tracks == seg.n_tracks and whole.sdc_track_index == SDC
    for start, length in ((-1, 91), (109, 91), (0, 0), (0, 200)):
        with pytest.raises(ValueError):
            window_from_segment(seg, start, length, uid=2, scenario_id="x")
    with pytest.raises(ValueError):
        window_from_segment(seg, 0, 10, uid=2, scenario_id="x")      # current_time_index 10 not inside 10 steps


# ---- link_by_fingerprint: the dataset layout ----------------------------------------------------
def test_windows_link_to_their_segment_with_exact_offsets():
    seg = make_segment(10, uid=500)
    wins = cut_windows(seg, [733, 12, 941, 67, 501, 3, 250])        # uids unrelated to time order, some < anchor
    fps = shuffled({seg.uid: seg.fp_sdc} | {u: w.fp_sdc for u, w in wins.items()})
    res = link_by_fingerprint(fps, anchors={seg.uid})

    assert res.segment_uid[seg.uid] == seg.uid and res.offset[seg.uid] == 0 and res.n_match[seg.uid] == 0
    for (u, w), start in zip(wins.items(), STARTS, strict=True):
        assert res.segment_uid[u] == seg.uid
        assert res.offset[u] == start == w.extra["segment_start"]
        assert res.n_direct[u] == 91 and res.n_match[u] == 91
    assert res.groups() == {seg.uid: sorted([seg.uid, *wins])}
    assert not (res.conflicts or res.contradictions or res.rejected or res.ambiguous or res.anchor_merges)
    assert res.stats["n_groups"] == 1 and res.stats["n_linked"] == 7 and res.stats["n_pairs_off_tree"] == 0
    assert res.stats["n_scenarios"] == 8 and res.stats["n_steps"] == 199 + 7 * 91 and res.stats["n_hash_values"] == 199

    frame = res.to_polars()
    assert frame.columns == ["uid", "segment_uid", "offset", "n_match", "n_direct"]
    assert frame["uid"].to_list() == sorted(fps)
    assert frame.filter(pl.col("uid") == 941)["offset"].item() == STARTS[2]

    # same data, different dict order -> same result
    again = link_by_fingerprint(shuffled(fps, 5), anchors={seg.uid})
    assert (again.segment_uid, again.offset, again.n_match) == (res.segment_uid, res.offset, res.n_match)


def test_without_anchor_the_smallest_uid_represents_and_offsets_chain():
    seg = make_segment(11, uid=500)
    wins = cut_windows(seg, [733, 12, 941, 67, 501, 3, 250])
    start_of = dict(zip(wins, STARTS, strict=True))
    res = link_by_fingerprint({u: w.fp_sdc for u, w in wins.items()})
    # uid 3 starts at step 90; uid 733 (start 0) overlaps it on a single step and is linked through others
    for u in wins:
        assert res.segment_uid[u] == 3
        assert res.offset[u] == start_of[u] - start_of[3]
    assert res.n_direct[733] == 1 and res.n_match[733] >= 20
    assert res.n_direct[3] == 0 and res.n_match[3] == 0
    assert not res.contradictions and not res.conflicts


def test_unrelated_segments_stay_separate():
    segs = [make_segment(20 + k, uid=1000 * (k + 1)) for k in range(3)]
    fps, truth = {}, {}
    for seg in segs:
        fps[seg.uid] = seg.fp_sdc
        for u, w in cut_windows(seg, [seg.uid + 1 + i for i in range(7)]).items():
            fps[u] = w.fp_sdc
            truth[u] = (seg.uid, w.extra["segment_start"])
    res = link_by_fingerprint(shuffled(fps), anchors={s.uid for s in segs})
    assert set(res.groups()) == {1000, 2000, 3000}
    assert all(len(g) == 8 for g in res.groups().values())
    for u, (seg_uid, start) in truth.items():
        assert (res.segment_uid[u], res.offset[u]) == (seg_uid, start)
    assert not (res.rejected or res.ambiguous or res.conflicts)

    # an anchor that is not in fps is ignored; a segment without its windows stays alone
    alone = link_by_fingerprint({s.uid: s.fp_sdc for s in segs}, anchors={1000, 2000, 3000, 4000})
    assert alone.groups() == {1000: [1000], 2000: [2000], 3000: [3000]}
    assert all(v == 0 for v in alone.n_match.values())


def test_window_with_invalid_sdc_still_links():
    # (a) the SDC is invalid in the segment itself for 30 steps
    seg = make_segment(30, uid=1, sdc_invalid=(50, 80))
    wins = cut_windows(seg, [2, 3, 4, 5, 6, 7, 8])
    res = link_by_fingerprint({1: seg.fp_sdc} | {u: w.fp_sdc for u, w in wins.items()}, anchors={1})
    for (u, w), start in zip(wins.items(), STARTS, strict=True):
        n_valid = int(np.count_nonzero(w.fp_sdc))
        assert (res.segment_uid[u], res.offset[u], res.n_direct[u]) == (1, start, n_valid)
    assert res.n_direct[3] == 61                                   # window 13..103 loses steps 50..79

    # (b) the SDC is invalid only in the window's copy
    seg = make_segment(31, uid=1)
    fp = seg.fp_sdc[40:131].copy()
    fp[25:55] = 0
    res = link_by_fingerprint({1: seg.fp_sdc, 2: fp}, anchors={1})
    assert (res.segment_uid[2], res.offset[2], res.n_match[2], res.n_direct[2]) == (1, 40, 61, 61)


def test_min_match_is_a_sharp_threshold():
    rng = np.random.default_rng(40)
    seg = random_fp(rng, 199)
    for n_shared, linked in ((19, False), (20, True)):
        win = random_fp(rng, 91)
        win[5:5 + n_shared] = seg[100:100 + n_shared]
        res = link_by_fingerprint({1: seg, 2: win}, anchors={1})
        if linked:
            assert (res.segment_uid[2], res.offset[2], res.n_match[2]) == (1, 95, 20) and not res.rejected
        else:
            assert res.segment_uid[2] == 2 and res.offset[2] == 0 and res.n_match[2] == 0
            assert [tuple(r) for r in res.rejected] == [(1, 2, 95, 19, 19)]
    assert link_by_fingerprint({1: seg, 2: win}, min_match=21).segment_uid[2] == 2


# ---- link_by_fingerprint: repeated and common values --------------------------------------------
def test_stationary_sdc_links_on_the_distinguishing_stretch():
    seg = make_segment(50, uid=1, stationary=(50, 150))
    assert np.unique(seg.fp_sdc[50:150]).size == 1 and np.unique(seg.fp_sdc).size == 100
    win_a = window_from_segment(seg, 20, uid=2, scenario_id="a")     # 30 moving steps, then 61 stationary
    win_b = window_from_segment(seg, 108, uid=3, scenario_id="b")    # 42 stationary steps, then 49 moving
    res = link_by_fingerprint({1: seg.fp_sdc, 2: win_a.fp_sdc, 3: win_b.fp_sdc}, anchors={1})
    assert (res.segment_uid[2], res.offset[2], res.n_direct[2]) == (1, 20, 30)
    assert (res.segment_uid[3], res.offset[3], res.n_direct[3]) == (1, 108, 49)
    assert not res.ambiguous and not res.conflicts and not res.rejected
    assert res.stats["n_hash_repeated"] == 1


def test_stationary_sdc_without_distinguishing_stretch_is_ambiguous_not_mislinked():
    seg = make_segment(51, uid=1, stationary=(50, 150))
    inside = window_from_segment(seg, 55, uid=2, scenario_id="in")   # every step shows the same position
    assert np.unique(inside.fp_sdc).size == 1
    edge = window_from_segment(seg, 45, uid=3, scenario_id="edge")   # 5 moving steps, then 86 stationary
    res = link_by_fingerprint({1: seg.fp_sdc, 2: inside.fp_sdc, 3: edge.fp_sdc}, anchors={1})

    assert res.groups() == {1: [1], 2: [2], 3: [3]}
    assert res.offset == {1: 0, 2: 0, 3: 0} and res.n_match == {1: 0, 2: 0, 3: 0}
    assert {tuple(a) for a in res.ambiguous} == {(1, 2, 91), (1, 3, 86), (2, 3, 86)}
    assert [tuple(r) for r in res.rejected] == [(1, 3, 45, 5, 5)]    # too few unique steps, but the right offset
    assert not res.conflicts and not res.contradictions

    # a repeated value seen once in a scenario is excluded there too: it cannot pin the offset
    lone = np.concatenate([random_fp(np.random.default_rng(0), 30), seg.fp_sdc[149:150]])
    res = link_by_fingerprint({1: seg.fp_sdc, 4: lone})
    assert res.stats["n_votes"] == 0 and res.segment_uid[4] == 4 and not res.rejected


def test_injected_collisions_do_not_merge_segments():
    seg_a, seg_b = make_segment(60, uid=10), make_segment(61, uid=20)
    fp_b = seg_b.fp_sdc.copy()
    fp_b[100:105] = seg_a.fp_sdc[30:35]          # five collisions on one consistent offset
    fp_b[150] = seg_a.fp_sdc[7]                  # and a few scattered ones
    fp_b[3] = seg_a.fp_sdc[190]
    fp_b[60] = seg_a.fp_sdc[61]
    fps = {10: seg_a.fp_sdc, 20: fp_b}
    fps |= {u: w.fp_sdc for u, w in cut_windows(seg_a, list(range(11, 18))).items()}
    fps |= {21 + i: fp_b[s:s + 91].copy() for i, s in enumerate(STARTS)}
    res = link_by_fingerprint(shuffled(fps), anchors={10, 20})

    assert res.groups() == {10: list(range(10, 18)), 20: list(range(20, 28))}
    for i, s in enumerate(STARTS):
        assert res.offset[11 + i] == s and res.offset[21 + i] == s
    assert all(not c.linked and c.n_match < 20 for c in res.conflicts)
    seg_pair = [c for c in res.conflicts if (c.uid_a, c.uid_b) == (10, 20)]
    assert len(seg_pair) == 1 and seg_pair[0][2:8] == (-70, 5, -143, 1, 4, 8)
    assert (10, 20, -70, 5, 8) in [tuple(r) for r in res.rejected]
    assert all(r.n_match <= 5 for r in res.rejected) and not res.contradictions


def test_conflicting_offsets_within_a_pair():
    rng = np.random.default_rng(70)
    a, b = random_fp(rng, 200), random_fp(rng, 120)
    b[0:30] = a[40:70]            # offset 40, 30 steps
    b[60:68] = a[10:18]           # offset -50, 8 steps
    res = link_by_fingerprint({1: a, 2: b})
    assert (res.segment_uid[2], res.offset[2], res.n_match[2]) == (1, 40, 30)
    assert [tuple(c) for c in res.conflicts] == [(1, 2, 40, 30, -50, 8, 2, 38, True)]

    b[80:105] = a[150:175]        # offset 70, 25 steps: two offsets now qualify -> no single offset, no link
    res = link_by_fingerprint({1: a, 2: b})
    assert res.segment_uid[2] == 2 and res.offset[2] == 0
    assert [tuple(c) for c in res.conflicts] == [(1, 2, 40, 30, 70, 25, 3, 63, False)]
    assert [tuple(r) for r in res.rejected] == [(1, 2, 40, 30, 63)]


def test_contradiction_between_links_is_reported_and_the_stronger_links_win():
    rng = np.random.default_rng(80)
    a, b, c = random_fp(rng, 200), random_fp(rng, 200), random_fp(rng, 200)
    b[0:40] = a[10:50]            # b starts at a's step 10            (40 steps)
    c[50:85] = b[60:95]           # c starts at b's step 10 -> a's 20  (35 steps)
    c[0:25] = a[100:125]          # c starts at a's step 100           (25 steps, contradicts)
    res = link_by_fingerprint({1: a, 2: b, 3: c})
    assert res.groups() == {1: [1, 2, 3]}
    assert res.offset == {1: 0, 2: 10, 3: 20}
    assert res.n_match == {1: 0, 2: 40, 3: 35} and res.n_direct == {1: 0, 2: 40, 3: 0}
    assert [tuple(x) for x in res.contradictions] == [(1, 3, 100, 20, 25)]
    assert not res.conflicts                                           # each pair votes for one offset only

    # with uid 3 as anchor the same timeline is expressed relative to it
    res = link_by_fingerprint({1: a, 2: b, 3: c}, anchors={3})
    assert res.segment_uid == {1: 3, 2: 3, 3: 3} and res.offset == {1: -20, 2: -10, 3: 0}


def test_two_anchors_in_one_group_are_reported():
    rng = np.random.default_rng(90)
    line = random_fp(rng, 300)
    fps = {7: line[0:199], 5: line[100:299], 9: line[60:151], 2: random_fp(rng, 91)}
    res = link_by_fingerprint(fps, anchors={5, 7, 2})
    assert res.groups() == {2: [2], 5: [5, 7, 9]}
    assert res.offset == {2: 0, 5: 0, 7: -100, 9: -40}
    assert res.anchor_merges == [(5, 7)]


def test_value_present_in_too_many_scenarios_is_ignored():
    rng = np.random.default_rng(100)
    line = random_fp(rng, 199)
    common = random_fp(rng, 25)
    fps = {u: random_fp(rng, 91) for u in range(100, 140)}
    for u in fps:                      # 40 unrelated scenarios carry the same 25 values at the same steps
        fps[u][30:55] = common
    fps[1] = line
    fps[2] = line[50:141].copy()
    res = link_by_fingerprint(fps, anchors={1})
    assert res.stats["n_hash_common"] == 25 and res.stats["n_votes"] == 91
    assert res.groups() == {1: [1, 2]} | {u: [u] for u in range(100, 140)}
    assert res.offset[2] == 50

    # the limit is a parameter: with room for 40 scenarios the shared values do link them
    res = link_by_fingerprint(fps, anchors={1}, max_scenarios_per_hash=40)
    assert res.stats["n_hash_common"] == 0 and len(res.groups()) == 2
    assert res.groups()[100] == list(range(100, 140)) and res.n_match[100] == 0
    assert all(res.offset[u] == 0 and res.n_match[u] == 25 and res.n_direct[u] == 25 for u in range(101, 140))


def test_many_stationary_scenarios_cause_no_pair_blow_up():
    rng = np.random.default_rng(110)
    parked = np.uint64(123456789)
    fps = {}
    for u in range(1500):              # 1500 scenarios that all show the same parked position, plus own steps
        fp = np.full(91, parked, dtype=np.uint64)
        fp[:10] = random_fp(rng, 10)
        fps[u] = fp
    res = link_by_fingerprint(fps)
    assert res.stats["n_votes"] == 0 and res.stats["n_hash_common"] == 1 and res.stats["n_groups"] == 1500
    assert not res.ambiguous and not res.rejected

    # below the scenario limit the same situation is reported pair by pair, never linked
    res = link_by_fingerprint({u: fps[u] for u in range(6)})
    assert res.stats["n_groups"] == 6 and len(res.ambiguous) == 15
    assert all(a.n_shared == 81 for a in res.ambiguous)


def test_work_is_linear_at_moderate_scale():
    rng = np.random.default_rng(120)
    fps, truth = {}, {}
    for k in range(300):
        line = random_fp(rng, 199)
        line[rng.integers(0, 199, 6)] = 0
        seg_uid = make_uid("training_20s", k % 7, k)
        fps[seg_uid] = line
        for i, s in enumerate(STARTS):
            u = make_uid("training", k % 5, 7 * k + i)
            fps[u] = line[s:s + 91].copy()
            truth[u] = (seg_uid, s)
    res = link_by_fingerprint(shuffled(fps), anchors={u for u in fps if u not in truth})
    assert res.stats["n_groups"] == 300 and res.stats["n_linked"] == 2100
    assert all((res.segment_uid[u], res.offset[u]) == v for u, v in truth.items())
    assert res.stats["n_votes"] <= res.stats["n_steps"] * 7 // 2
    assert not (res.conflicts or res.contradictions or res.rejected or res.ambiguous)


def test_degenerate_inputs():
    res = link_by_fingerprint({})
    assert res.segment_uid == {} and res.groups() == {} and res.to_polars().height == 0
    assert set(res.stats) == set(link_by_fingerprint({1: np.ones(3, np.uint64)}).stats) and not any(res.stats.values())
    res = link_by_fingerprint({5: np.zeros(91, np.uint64), 6: np.zeros(91, np.uint64), 7: np.zeros(0, np.uint64)})
    assert res.groups() == {5: [5], 6: [6], 7: [7]} and res.stats["n_steps"] == 0
    with pytest.raises(TypeError):
        link_by_fingerprint({1: np.zeros(5, np.float64)})
    with pytest.raises(TypeError):
        link_by_fingerprint({1: np.zeros((5, 2), np.uint64)})
    with pytest.raises(ValueError):
        link_by_fingerprint({1: np.zeros(5, np.uint64)}, min_match=0)
    with pytest.raises(ValueError):
        link_by_fingerprint({1: np.zeros(5, np.uint64)}, max_scenarios_per_hash=1)


# ---- link_by_fingerprint: fp_dims ---------------------------------------------------------------
def test_fp_dims_links_a_translated_and_rotated_copy():
    seg = make_segment(130, uid=1)
    moved = make_segment(130, uid=99, transform=(0.7, 12345.678, -987.6))
    np.testing.assert_array_equal(moved.fp_dims, seg.fp_dims)
    assert not np.intersect1d(moved.fp_sdc, seg.fp_sdc).size
    wins = cut_windows(moved, [2, 3, 4, 5, 6, 7, 8])

    by_sdc = link_by_fingerprint({1: seg.fp_sdc} | {u: w.fp_sdc for u, w in wins.items()}, anchors={1})
    assert by_sdc.segment_uid[1] == 1 and by_sdc.groups()[1] == [1]     # different frame: fp_sdc cannot see it

    by_dims = link_by_fingerprint(shuffled({1: seg.fp_dims} | {u: w.fp_dims for u, w in wins.items()}), anchors={1})
    for u, start in zip(wins, STARTS, strict=True):
        assert (by_dims.segment_uid[u], by_dims.offset[u], by_dims.n_direct[u]) == (1, start, 91)
    assert not (by_dims.conflicts or by_dims.contradictions or by_dims.ambiguous)


def test_fp_dims_with_constant_sizes_is_weak_evidence():
    # constant box sizes: the value changes only when a vehicle appears or disappears, so most steps repeat
    seg = make_segment(131, uid=1, size_jitter=False)
    assert np.unique(seg.fp_dims).size == 53
    wins = cut_windows(seg, [2, 3, 4, 5, 6, 7, 8])
    fps = {1: seg.fp_dims} | {u: w.fp_dims for u, w in wins.items()}
    res = link_by_fingerprint(fps, anchors={1})
    start_of = dict(zip(wins, STARTS, strict=True))
    linked = [u for u in wins if res.segment_uid[u] == 1]
    assert 0 < len(linked) < 7                                         # some windows have < 20 unique steps
    assert all(res.offset[u] == start_of[u] for u in linked)           # ... but nothing is linked wrongly
    assert all(res.offset[u] == 0 and res.segment_uid[u] != 1 for u in wins if u not in linked)
    # the unlinked windows are reported with the right majority offset and as sharing repeated values
    pairs_with_seg = {r.uid_b: r for r in res.rejected if r.uid_a == 1}
    assert all(pairs_with_seg[u].offset == start_of[u] and pairs_with_seg[u].n_match < 20 for u in pairs_with_seg)
    assert {u for u in wins if res.segment_uid[u] != 1} <= set(pairs_with_seg) | {a.uid_b for a in res.ambiguous}
    # accepting fewer unique steps recovers every window at the exact offset
    res = link_by_fingerprint(fps, anchors={1}, min_match=5)
    assert all((res.segment_uid[u], res.offset[u]) == (1, start_of[u]) for u in wins) and not res.contradictions

    # nothing ever changes: one value for the whole segment -> ambiguous, not linked
    frozen = make_segment(132, uid=1, size_jitter=False, always_valid=True)
    assert np.unique(frozen.fp_dims).size == 1
    win = window_from_segment(frozen, 47, uid=2, scenario_id="w")
    res = link_by_fingerprint({1: frozen.fp_dims, 2: win.fp_dims}, anchors={1})
    assert res.segment_uid[2] == 2 and [tuple(a) for a in res.ambiguous] == [(1, 2, 91)]


# ---- link_by_fingerprint: property --------------------------------------------------------------
def _reference_groups(spans: dict[int, tuple[int, int]], line: np.ndarray, min_match: int) -> dict[int, int]:
    """Brute force: uid -> smallest uid of its component, linking spans that share >= min_match valid steps."""
    comp = {u: u for u in spans}
    changed = True
    while changed:
        changed = False
        for u, (s0, e0) in spans.items():
            for v, (s1, e1) in spans.items():
                lo, hi = max(s0, s1), min(e0, e1)
                if hi > lo and np.count_nonzero(line[lo:hi]) >= min_match and comp[u] != comp[v]:
                    comp[u] = comp[v] = min(comp[u], comp[v])
                    changed = True
    return comp


@settings(max_examples=200, **PROPERTY)
@given(
    seed=st.integers(0, 2**32 - 1),
    spans=st.lists(st.tuples(st.integers(0, 198), st.integers(1, 120)), min_size=1, max_size=8),
    p_invalid=st.sampled_from([0.0, 0.1, 0.4]),
    with_anchor=st.booleans(),
    min_match=st.sampled_from([5, 20]),
)
def test_random_offsets_are_recovered_exactly(seed, spans, p_invalid, with_anchor, min_match):
    rng = np.random.default_rng(seed)
    line = random_fp(rng, 199)
    line[rng.random(199) < p_invalid] = 0
    uids = (1 + rng.permutation(1000)[:len(spans) + 1]).tolist()
    span_of = {u: (s, min(199, s + length)) for u, (s, length) in zip(uids[1:], spans, strict=True)}
    if with_anchor:
        span_of[uids[0]] = (0, 199)
    fps = shuffled({u: line[s:e].copy() for u, (s, e) in span_of.items()}, seed)
    res = link_by_fingerprint(fps, anchors={uids[0]} if with_anchor else None, min_match=min_match)

    comp = _reference_groups(span_of, line, min_match)
    for u, (s, e) in span_of.items():
        members = [v for v in span_of if comp[v] == comp[u]]
        rep = uids[0] if with_anchor and uids[0] in members else min(members)
        assert res.segment_uid[u] == rep
        assert res.offset[u] == s - span_of[rep][0]
        if u == rep:
            assert res.n_match[u] == 0 and res.n_direct[u] == 0
        else:
            lo, hi = max(s, span_of[rep][0]), min(e, span_of[rep][1])
            assert res.n_direct[u] == (np.count_nonzero(line[lo:hi]) if hi > lo else 0)
            assert res.n_match[u] >= min_match
            if res.n_direct[u] >= min_match:                            # the direct link is itself a chain
                assert res.n_match[u] >= res.n_direct[u]
    assert not res.conflicts and not res.contradictions and not res.ambiguous
    assert all(comp[r.uid_a] != comp[r.uid_b] and r.n_match < min_match for r in res.rejected)


def _reference_link(fps: dict[int, np.ndarray], anchors: set[int], min_match: int, cap: int) -> tuple:
    """The documented rules of link_by_fingerprint, written with dictionaries and no regard for speed."""
    where: dict[int, dict[int, list[int]]] = {}                       # value -> uid -> steps
    for u, arr in fps.items():
        for t, v in enumerate(arr.tolist()):
            if v:
                where.setdefault(v, {}).setdefault(u, []).append(t)
    votes, repeats = Counter(), Counter()
    for by in where.values():
        if not 2 <= len(by) <= cap:
            continue
        us = sorted(by)
        pairs = [(a, b) for i, a in enumerate(us) for b in us[i + 1:]]
        if any(len(ts) > 1 for ts in by.values()):
            for a, b in pairs:
                repeats[a, b] += min(len(by[a]), len(by[b]))
        else:
            for a, b in pairs:
                votes[a, b, by[a][0] - by[b][0]] += 1

    per_pair: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (a, b, d), n in votes.items():
        per_pair.setdefault((a, b), []).append((-n, d))
    links, unlinked, conflicts = [], [], []
    for (a, b), lst in sorted(per_pair.items()):
        lst.sort()                                                     # most votes first, then smallest offset
        (n1, d1), (n2, d2) = (-lst[0][0], lst[0][1]), ((-lst[1][0], lst[1][1]) if len(lst) > 1 else (0, 0))
        ok, total = n1 >= min_match and n2 < min_match, -sum(x[0] for x in lst)
        if len(lst) > 1:
            conflicts.append((a, b, d1, n1, d2, n2, len(lst), total, ok))
        (links if ok else unlinked).append((a, b, d1, n1, total))

    comp = {u: u for u in fps}
    tree = []
    for a, b, d, n, _ in sorted(links, key=lambda x: (-x[3], x[0], x[1])):   # strongest first
        if comp[a] != comp[b]:
            old = comp[b]
            comp = {u: comp[a] if c == old else c for u, c in comp.items()}
            tree.append((a, b, d, n))
    seg, off, weakest = {}, {}, {}
    for c in set(comp.values()):
        group = [u for u in fps if comp[u] == c]
        rep = min(set(group) & anchors) if set(group) & anchors else min(group)
        seg[rep], off[rep], weakest[rep] = rep, 0, 0
        todo, limit = [rep], {rep: 10**9}
        while todo:
            x = todo.pop()
            for a, b, d, n in tree:
                for src, dst, step in ((a, b, d), (b, a, -d)):
                    if src == x and dst not in seg:
                        seg[dst], off[dst], limit[dst] = rep, off[x] + step, min(limit[x], n)
                        weakest[dst] = limit[dst]
                        todo.append(dst)
    direct = {
        u: 0 if seg[u] == u else votes.get((min(u, seg[u]), max(u, seg[u]), off[u] if u > seg[u] else -off[u]), 0)
        for u in fps
    }
    contradictions = [(a, b, d, off[b] - off[a], n) for a, b, d, n, _ in links if off[b] - off[a] != d]
    rejected = [x for x in unlinked if comp[x[0]] != comp[x[1]]]
    ambiguous = [(a, b, n) for (a, b), n in sorted(repeats.items()) if n >= min_match and comp[a] != comp[b]]
    return seg, off, weakest, direct, conflicts, contradictions, rejected, ambiguous


@settings(max_examples=300, **PROPERTY)
@given(
    seed=st.integers(0, 2**32 - 1),
    min_match=st.sampled_from([1, 2, 3, 6]),
    cap=st.sampled_from([2, 3, 32]),
    pool=st.sampled_from([8, 40, 400]),
)
def test_link_matches_the_brute_force_reference_on_messy_input(seed, min_match, cap, pool):
    # windows of two short timelines over a small value pool, with zeros and overwritten steps: repeated and
    # common values, conflicting offsets and contradictory links are all frequent here
    rng = np.random.default_rng(seed)
    lines = [rng.integers(1, pool + 1, 40).astype(np.uint64) for _ in range(2)]
    uids = (1 + rng.permutation(50)[:rng.integers(2, 8)]).tolist()
    fps = {}
    for u in uids:
        start, length = rng.integers(0, 30), rng.integers(0, 26)
        fp = lines[rng.integers(0, 2)][start:start + length].copy()
        noise = rng.random(fp.size)
        fp[noise < 0.1] = 0
        fp[noise > 0.9] = rng.integers(1, pool + 1, int((noise > 0.9).sum()))
        fps[u] = fp
    anchors = {u for u in uids if rng.random() < 0.3}

    res = link_by_fingerprint(shuffled(fps, seed), anchors=anchors, min_match=min_match, max_scenarios_per_hash=cap)
    seg, off, weakest, direct, conflicts, contradictions, rejected, ambiguous = _reference_link(
        fps, anchors, min_match, cap)
    assert (res.segment_uid, res.offset, res.n_match, res.n_direct) == (seg, off, weakest, direct)
    assert [tuple(x) for x in res.conflicts] == conflicts
    assert [tuple(x) for x in res.contradictions] == contradictions
    assert [tuple(x) for x in res.rejected] == rejected
    assert [tuple(x) for x in res.ambiguous] == ambiguous


# ---- internals whose edge cases the tests above do not reach (chunk borders, compaction) ---------
@settings(max_examples=100, **PROPERTY)
@given(values=st.lists(st.integers(0, 6), max_size=40), chunk=st.integers(1, 9))
def test_equal_pairs_enumerates_every_pair_once(values, chunk):
    g = np.sort(np.asarray(values, dtype=np.int64))
    got = [(int(i), int(j)) for ii, jj in _equal_pairs(g, chunk=chunk) for i, j in zip(ii, jj, strict=True)]
    want = [(i, j) for i in range(g.size) for j in range(i + 1, g.size) if g[i] == g[j]]
    assert sorted(got) == want and len(set(got)) == len(got)


def test_key_counter_matches_a_dictionary():
    rng = np.random.default_rng(5)
    counter, weighted, ref, ref_w = _KeyCounter(limit=50), _KeyCounter(limit=50), {}, {}
    for _ in range(40):
        keys = rng.integers(0, 300, rng.integers(0, 30)).astype(np.int64)
        w = rng.integers(1, 9, keys.size).astype(np.int64)
        counter.add(keys)
        weighted.add(keys, w)
        for k, x in zip(keys.tolist(), w.tolist(), strict=True):
            ref[k] = ref.get(k, 0) + 1
            ref_w[k] = ref_w.get(k, 0) + x
    for got, want in ((counter.result(), ref), (weighted.result(), ref_w)):
        assert got[0].tolist() == sorted(want) and got[1].tolist() == [want[k] for k in sorted(want)]
    empty = _KeyCounter().result()
    assert empty[0].size == 0 and empty[1].size == 0


# ---- dedup_events -------------------------------------------------------------------------------
def events(rows: list[tuple]) -> pl.DataFrame:
    """rows: (segment_uid, t_seg, cutter_id, lag_id, centrality)."""
    schema = {"segment_uid": pl.Int64, "t_seg": pl.Int32, "cutter_id": pl.Int32, "lag_id": pl.Int32,
              "centrality": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def test_dedup_exact_duplicates():
    out = dedup_events(events([(1, 100, 7, 9, 30.0), (1, 100, 7, 9, 5.0), (1, 100, 7, 9, 12.0)]))
    assert out.columns == ["segment_uid", "t_seg", "cutter_id", "lag_id", "centrality",
                           "phys_event_key", "dup_count", "is_canonical"]
    assert out["phys_event_key"].to_list() == ["1:7:9:100"] * 3
    assert out["dup_count"].to_list() == [3, 3, 3] and out["dup_count"].dtype == pl.UInt32
    assert out["is_canonical"].to_list() == [False, True, False]


def test_dedup_near_duplicates_within_tolerance():
    out = dedup_events(events([(1, 100, 7, 9, 20.0), (1, 105, 7, 9, 2.0), (1, 103, 7, 9, 11.0)]))
    assert out["phys_event_key"].to_list() == ["1:7:9:105"] * 3       # named after the most central detection
    assert out["is_canonical"].to_list() == [False, True, False]
    # one step beyond the tolerance -> two events
    out = dedup_events(events([(1, 100, 7, 9, 20.0), (1, 106, 7, 9, 2.0)]))
    assert out["phys_event_key"].to_list() == ["1:7:9:100", "1:7:9:106"]
    assert out["dup_count"].to_list() == [1, 1] and out["is_canonical"].to_list() == [True, True]
    assert dedup_events(events([(1, 100, 7, 9, 20.0), (1, 106, 7, 9, 2.0)]), time_tol=6)["dup_count"].to_list() == [2, 2]
    assert dedup_events(events([(1, 100, 7, 9, 20.0), (1, 101, 7, 9, 2.0)]), time_tol=0)["dup_count"].to_list() == [1, 1]


def test_dedup_chain_is_one_event():
    # 100 ~ 104 ~ 108: the ends differ by more than the tolerance but are joined through the middle row
    out = dedup_events(events([(1, 108, 7, 9, 9.0), (1, 100, 7, 9, 3.0), (1, 104, 7, 9, 6.0)]))
    assert out["phys_event_key"].n_unique() == 1 and out["dup_count"].to_list() == [3, 3, 3]
    assert out["is_canonical"].to_list() == [False, True, False]


def test_dedup_long_chain_does_not_merge_distinct_events():
    times = list(range(100, 161, 5))                                   # 13 detections, each 0.5 s after the last
    out = dedup_events(events([(1, t, 7, 9, float(abs(t - 131))) for t in times]))
    groups = out.group_by("phys_event_key", maintain_order=True).agg(pl.col("t_seg"), pl.col("is_canonical").sum())
    assert groups["t_seg"].to_list() == [[100, 105, 110], [115, 120, 125], [130, 135, 140], [145, 150, 155], [160]]
    assert groups["is_canonical"].to_list() == [1] * 5
    assert out.filter(pl.col("is_canonical"))["t_seg"].to_list() == [110, 125, 130, 145, 160]
    # the span limit is a parameter
    assert dedup_events(events([(1, t, 7, 9, 0.0) for t in times]), max_span=60)["phys_event_key"].n_unique() == 1
    assert dedup_events(events([(1, t, 7, 9, 0.0) for t in times]), max_span=5)["phys_event_key"].n_unique() == 7


def test_dedup_distinct_events_three_seconds_apart():
    rows = [(1, 100, 7, 9, 4.0), (1, 130, 7, 9, 8.0), (1, 101, 7, 9, 6.0), (1, 131, 7, 9, 1.0)]
    out = dedup_events(events(rows))
    assert out["phys_event_key"].to_list() == ["1:7:9:100", "1:7:9:131", "1:7:9:100", "1:7:9:131"]
    assert out["dup_count"].to_list() == [2, 2, 2, 2]
    assert out["is_canonical"].to_list() == [True, False, False, True]


def test_dedup_separates_pairs_and_segments():
    rows = [(1, 100, 7, 9, 1.0), (1, 100, 7, 8, 1.0), (1, 100, 6, 9, 1.0), (2, 100, 7, 9, 1.0), (1, 102, 7, 9, 0.5)]
    out = dedup_events(events(rows))
    assert out["phys_event_key"].to_list() == ["1:7:9:102", "1:7:8:100", "1:6:9:100", "2:7:9:100", "1:7:9:102"]
    assert out["dup_count"].to_list() == [2, 1, 1, 1, 2]
    assert out["is_canonical"].to_list() == [False, True, True, True, True]


def test_dedup_ties_nulls_and_passthrough_columns():
    df = events([(1, 100, 7, None, 3.0), (1, 101, 7, None, 3.0), (1, 99, 7, None, 3.0), (1, 100, 7, 9, None),
                 (1, 100, 7, 9, float("nan")), (1, 104, 7, 9, 50.0)])
    df = df.with_columns(pl.Series("window_uid", [11, 12, 13, 14, 15, 16]), pl.lit("old").alias("phys_event_key"))
    out = dedup_events(df)
    assert out.drop("phys_event_key", "dup_count", "is_canonical").equals(df.drop("phys_event_key"))
    # equal centrality: the earliest t_seg is canonical; null and NaN centrality lose against any number
    assert out["is_canonical"].to_list() == [False, False, True, False, False, True]
    assert out["phys_event_key"].to_list() == ["1:7::99"] * 3 + ["1:7:9:104"] * 3
    # all centralities missing: first row in the frame
    out = dedup_events(events([(1, 100, 7, 9, None), (1, 100, 7, 9, None)]))
    assert out["is_canonical"].to_list() == [True, False]


def test_dedup_empty_frame_and_errors():
    out = dedup_events(events([]))
    assert out.height == 0
    assert out.schema["phys_event_key"] == pl.String and out.schema["is_canonical"] == pl.Boolean
    with pytest.raises(ValueError, match="centrality"):
        dedup_events(events([(1, 100, 7, 9, 1.0)]).drop("centrality"))
    with pytest.raises(ValueError):
        dedup_events(events([(1, None, 7, 9, 1.0)]))
    with pytest.raises(ValueError):
        dedup_events(events([(1, 100, 7, 9, 1.0)]), time_tol=-1)
    with pytest.raises(ValueError):
        dedup_events(events([(1, 100, 7, 9, 1.0)]), max_span=2)


@settings(max_examples=200, **PROPERTY)
@given(
    rows=st.lists(
        st.tuples(st.integers(1, 2), st.integers(0, 80), st.integers(1, 2), st.integers(1, 2), st.integers(0, 45)),
        max_size=60,
    ),
    time_tol=st.integers(0, 6),
    seed=st.integers(0, 1000),
)
def test_dedup_invariants(rows, time_tol, seed):
    df = events([(s, t, c, g, float(z)) for s, t, c, g, z in rows]).with_row_index("i")
    out = dedup_events(df, time_tol=time_tol)
    assert out["i"].to_list() == list(range(len(rows)))                 # row order preserved

    pair = ["segment_uid", "cutter_id", "lag_id"]
    ev = out.group_by("phys_event_key").agg(
        pl.len().alias("n"), pl.col("dup_count").first(), pl.col("is_canonical").sum().alias("n_canon"),
        pl.col("t_seg").min().alias("t0"), pl.col("t_seg").max().alias("t1"),
        pl.col("centrality").min().alias("best"), pl.col("centrality").filter(pl.col("is_canonical")).first().alias("got"),
        *[pl.col(c).n_unique().alias(f"n_{c}") for c in pair], *[pl.col(c).first() for c in pair],
    )
    assert (ev["n"] == ev["dup_count"]).all() and (ev["n_canon"] == 1).all() and (ev["best"] == ev["got"]).all()
    assert all((ev[f"n_{c}"] == 1).all() for c in pair)
    assert (ev["t1"] - ev["t0"] <= 2 * time_tol).all()                  # one event never spans more than 2 tol
    # consecutive events of one pair are separated by a real gap, or the earlier one was full
    ev = ev.sort([*pair, "t0"])
    for a, b in zip(ev.iter_rows(named=True), ev.slice(1).iter_rows(named=True), strict=False):
        if all(a[c] == b[c] for c in pair):
            assert b["t0"] > a["t1"] and (b["t0"] - a["t1"] > time_tol or b["t0"] - a["t0"] > 2 * time_tol)

    # the documented rule, row by row
    by_pair: dict[tuple, list[tuple]] = {}
    for i, (sg, t, c, g, z) in enumerate(rows):
        by_pair.setdefault((sg, c, g), []).append((t, i, z))
    want_groups, want_canon = set(), set()
    for members in by_pair.values():
        members.sort()
        group = [members[0]]
        for m in members[1:]:
            if m[0] - group[-1][0] > time_tol or m[0] - group[0][0] > 2 * time_tol:
                want_groups.add(frozenset(x[1] for x in group))
                want_canon.add(min(group, key=lambda x: (x[2], x[0], x[1]))[1])
                group = []
            group.append(m)
        want_groups.add(frozenset(x[1] for x in group))
        want_canon.add(min(group, key=lambda x: (x[2], x[0], x[1]))[1])
    got_groups = {frozenset(g) for g in out.group_by("phys_event_key").agg(pl.col("i"))["i"].to_list()}
    assert got_groups == want_groups
    assert set(out.filter(pl.col("is_canonical"))["i"].to_list()) == want_canon

    # the grouping does not depend on the row order
    perm = np.random.default_rng(seed).permutation(len(rows))
    again = dedup_events(df[perm.tolist()] if len(rows) else df, time_tol=time_tol).sort("i")
    assert again["phys_event_key"].to_list() == out["phys_event_key"].to_list()
    assert again["dup_count"].to_list() == out["dup_count"].to_list()
