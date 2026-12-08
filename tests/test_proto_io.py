"""Tests of womdcut.proto_io on hand-built Scenario protos (tests/_mini_protos.py)."""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from google.protobuf.message import DecodeError
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_protos as mp  # noqa: E402

from womdcut import fphash, store  # noqa: E402
from womdcut.proto_io import parse_scenario  # noqa: E402
from womdcut.scenario import (  # noqa: E402
    FLAG_LEN_MISMATCH,
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    FLAG_UNKNOWN_FIELDS,
    KIND_CROSSWALK,
    KIND_DRIVEWAY,
    KIND_LANE,
    KIND_ROAD_EDGE,
    KIND_ROAD_LINE,
    KIND_SPEED_BUMP,
    KIND_STOP_SIGN,
    SIDE_LEFT,
    SIDE_RIGHT,
    make_uid,
    split_uid,
    timestamp_flags,
)

SPLIT = "synthetic"
UNKNOWN_FIELD = b"\x98\x06\x01"   # field number 99, varint 1: not in any WOMD message
POS_TOL = 2e-4                    # m


def parse(sc, with_map: bool = True, rec: int = 7):
    return parse_scenario(sc.SerializeToString(), SPLIT, 3, rec, with_map=with_map)


def vehicles(n_tracks: int, n_steps: int, seed: int = 0) -> dict:
    arr = mp.track_arrays(n_tracks, n_steps, seed)
    arr["types"][:] = 1
    return arr


def varint(n: int) -> bytes:
    out = bytearray()
    while n > 0x7F:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def top_level_field(number: int, payload: bytes) -> bytes:
    """A length-delimited top-level field, to be appended to a serialised Scenario."""
    return varint((number << 3) | 2) + varint(len(payload)) + payload


# ---- contract: types, shapes, scalars ----------------------------------------------------------

@pytest.mark.parametrize(("n_tracks", "n_steps"), [(4, 91), (1, 199), (6, 5)])
def test_contract_dtypes_and_shapes(n_tracks, n_steps):
    s = parse(mp.tiny_scenario(n_tracks, n_steps))
    n, t = n_tracks, n_steps
    expected = {
        "timestamps": (np.float64, (t,)), "origin": (np.float64, (3,)), "object_id": (np.int32, (n,)),
        "object_type": (np.uint8, (n,)), "valid": (np.bool_, (n, t)), "xyz": (np.float32, (n, t, 3)),
        "size": (np.float32, (n, t, 3)), "heading": (np.float32, (n, t)), "vel": (np.float32, (n, t, 2)),
        "fp_sdc": (np.uint64, (t,)), "fp_dims": (np.uint64, (t,)),
        "objects_of_interest": (np.int32, (2 if n > 1 else 1,)),
        "ttp_index": (np.int32, (min(n, 3),)), "ttp_difficulty": (np.int32, (min(n, 3),)),
    }
    for name, (dtype, shape) in expected.items():
        a = getattr(s, name)
        assert isinstance(a, np.ndarray) and a.dtype == dtype and a.shape == shape, name
    assert (s.n_tracks, s.n_steps) == (n, t)
    for name in ("uid", "shard", "rec", "current_time_index", "sdc_track_index", "flags"):
        assert type(getattr(s, name)) is int, name
    store.validate_scenario(s)   # an independent check of every field, the map included


def test_scalar_fields_and_key():
    sc = mp.tiny_scenario(scenario_id="abc123", current_time_index=10)
    s = parse_scenario(sc.SerializeToString(), SPLIT, 3, 7)
    assert s.uid == make_uid(SPLIT, 3, 7) and split_uid(s.uid) == (SPLIT, 3, 7)
    assert (s.split, s.shard, s.rec, s.scenario_id, s.current_time_index) == (SPLIT, 3, 7, "abc123", 10)
    assert s.flags == 0 and s.extra == {}       # the gap of track 1 is not an SDC gap
    np.testing.assert_array_equal(s.timestamps, 0.1 * np.arange(91))
    assert parse(mp.tiny_scenario(current_time_index=None)).current_time_index == -1


def test_key_arguments_are_checked():
    data = mp.tiny_scenario(2, 5).SerializeToString()
    with pytest.raises(ValueError):
        parse_scenario(data, SPLIT, 1 << 10, 0)
    with pytest.raises(ValueError):
        parse_scenario(data, SPLIT, 0, 1 << 14)
    with pytest.raises(KeyError):
        parse_scenario(data, "no_such_split", 0, 0)


def test_corrupt_bytes_raise():
    with pytest.raises(DecodeError):
        parse_scenario(b"\x12\xff\xff", SPLIT, 0, 0)


# ---- track values ------------------------------------------------------------------------------

def test_positions_are_relative_to_integer_origin():
    arr = mp.track_arrays(5, 91)
    mp.invalidate(arr, 1, slice(3, 6))
    s = parse(mp.build_scenario(arr))
    assert s.origin.dtype == np.float64
    np.testing.assert_array_equal(s.origin, np.floor([arr["x"][0, 0], arr["y"][0, 0], arr["z"][0, 0]]))
    assert s.origin[1] == -4322.0                                   # floor, not truncation, for negatives
    raw = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1)
    recon = s.origin + s.xyz.astype(np.float64)
    assert np.abs(recon - raw)[arr["valid"]].max() < POS_TOL
    assert np.abs(s.global_xy(2) - raw[2, :, :2]).max() < POS_TOL
    assert np.abs(s.xyz[arr["valid"]]).max() < 2000.0               # small numbers: float32 is enough


def test_float32_fields_are_exact_and_invalid_states_are_nan():
    arr = mp.track_arrays(4, 30, seed=3)
    mp.invalidate(arr, 1, slice(3, 6))
    mp.invalidate(arr, 3, slice(0, 30))     # a track that is never valid
    s = parse(mp.build_scenario(arr))
    v = arr["valid"]
    np.testing.assert_array_equal(s.valid, v)
    for k, name in enumerate(("length", "width", "height")):
        np.testing.assert_array_equal(s.size[..., k][v], arr[name][v])
    np.testing.assert_array_equal(s.vel[..., 0][v], arr["vx"][v])
    np.testing.assert_array_equal(s.vel[..., 1][v], arr["vy"][v])
    np.testing.assert_array_equal(s.heading[v], arr["heading"][v])   # already inside [-pi, pi)
    for a in (s.xyz, s.size, s.vel, s.heading):
        assert np.isnan(a[~v]).all() and not np.isnan(a[v]).any()
    assert not s.valid[3].any() and np.isnan(s.speed()[3]).all()
    np.testing.assert_array_equal(s.object_id, arr["ids"])
    np.testing.assert_array_equal(s.object_type, arr["types"])
    np.testing.assert_array_equal(s.is_vehicle, [True, True, False, False])


def check_wrapped(parsed: np.ndarray, raw: np.ndarray) -> None:
    p = parsed.astype(np.float64)
    assert parsed.dtype == np.float32
    assert (p >= -np.pi).all() and (p < np.pi).all()
    turn = (p - raw.astype(np.float64)) / (2.0 * np.pi)
    assert np.abs(turn - np.round(turn)).max() * 2.0 * np.pi < 1e-6   # same direction as the raw value


def test_unnormalised_headings_are_wrapped():
    base = np.linspace(-3.1, 3.1, 25, dtype=np.float32)
    special = np.array([np.pi, -np.pi, 3 * np.pi, -3 * np.pi, 2 * np.pi, 0.0, 9.424778, -9.424778, 100.0, 1e-12,
                        -3e-30], dtype=np.float32)
    raw = np.concatenate([base, base + np.float32(2 * np.pi), base - np.float32(2 * np.pi),
                          base + np.float32(4 * np.pi), special])
    arr = vehicles(1, raw.size)
    arr["heading"][0] = raw
    s = parse(mp.build_scenario(arr))
    check_wrapped(s.heading[0], raw)
    np.testing.assert_array_equal(s.heading[0, :25], base)            # values in range are untouched
    np.testing.assert_allclose(s.heading[0, 25:50], base, atol=1e-6)  # value + 2 pi comes back as value
    assert s.heading[0, 100] < 0 and abs(float(s.heading[0, 100]) + np.pi) < 1e-6   # +pi maps to about -pi
    np.testing.assert_array_equal(s.heading[0, -2:], special[-2:])   # tiny in-range values stay bit-exact


@settings(max_examples=40, deadline=None, database=None)   # no example database inside the repository
@given(st.lists(st.floats(min_value=-1000.0, max_value=1000.0, width=32), min_size=1, max_size=12))
def test_heading_wrap_property(values):
    raw = np.array(values, dtype=np.float32)
    arr = vehicles(1, raw.size)
    arr["heading"][0] = raw
    s = parse_scenario(mp.build_scenario(arr), SPLIT, 0, 0, with_map=False)
    p = s.heading[0].astype(np.float64)
    assert (p >= -np.pi).all() and (p < np.pi).all()
    # same direction; the tolerance covers the float32 resolution of the stored value
    np.testing.assert_allclose(np.sin(p), np.sin(raw.astype(np.float64)), atol=1e-6)
    np.testing.assert_allclose(np.cos(p), np.cos(raw.astype(np.float64)), atol=1e-6)


# ---- lengths and timestamps --------------------------------------------------------------------

def test_length_mismatch_pads_truncates_and_flags():
    arr = vehicles(3, 20)
    s = parse(mp.build_scenario(arr, n_states={1: 15, 2: 25}))
    assert s.flags & FLAG_LEN_MISMATCH
    assert s.extra == {"n_states_min": 15, "n_states_max": 25}
    assert s.valid.shape == (3, 20) and s.timestamps.shape == (20,)
    assert s.valid[0].all() and s.valid[1, :15].all() and not s.valid[1, 15:].any() and s.valid[2].all()
    assert np.isnan(s.xyz[1, 15:]).all() and np.isnan(s.heading[1, 15:]).all()
    recon_x = s.origin[0] + s.xyz[..., 0].astype(np.float64)
    assert np.abs(recon_x[2] - arr["x"][2]).max() < POS_TOL           # truncated, not shifted
    assert np.abs(recon_x[1, :15] - arr["x"][1, :15]).max() < POS_TOL
    assert not parse(mp.build_scenario(arr)).flags & FLAG_LEN_MISMATCH


def test_missing_timestamps_are_synthesised():
    arr = vehicles(2, 12)
    s = parse(mp.build_scenario(arr, timestamps=None))
    assert s.n_steps == 12 and s.valid.all()
    np.testing.assert_array_equal(s.timestamps, 0.1 * np.arange(12))
    assert s.flags & FLAG_TS_IRREGULAR and not s.flags & FLAG_LEN_MISMATCH
    # T is the LARGEST number of states; shorter tracks are padded and flagged
    s = parse(mp.build_scenario(arr, timestamps=None, n_states={0: 8}))
    assert s.n_steps == 12 and not s.valid[0, 8:].any() and s.valid[1].all()
    assert s.flags & FLAG_TS_IRREGULAR and s.flags & FLAG_LEN_MISMATCH


def test_irregular_timestamps_flag():
    arr = vehicles(2, 30)
    grid = 0.1 * np.arange(30)
    assert not parse(mp.build_scenario(arr, timestamps=grid)).flags & FLAG_TS_IRREGULAR
    jitter = grid + 2e-4 * (-1.0) ** np.arange(30)          # differences off by 0.4 ms: within tolerance
    assert not parse(mp.build_scenario(arr, timestamps=jitter)).flags & FLAG_TS_IRREGULAR
    assert not parse(mp.build_scenario(arr, timestamps=grid + 1.6e9)).flags & FLAG_TS_IRREGULAR
    for bad in (np.concatenate([grid[:10], grid[10:] + 0.002]),      # one difference of 0.102 s
                np.concatenate([grid[:10], grid[11:], [3.0]]),       # a dropped frame
                0.2 * np.arange(30),                                 # 5 Hz
                grid[::-1]):                                         # decreasing
        s = parse(mp.build_scenario(arr, timestamps=bad))
        assert s.flags & FLAG_TS_IRREGULAR
        np.testing.assert_array_equal(s.timestamps, bad)             # stored as given


def test_dropped_frame_flag():
    """FLAG_TS_DROPPED marks a step longer than 0.15 s; millisecond jitter is only FLAG_TS_IRREGULAR."""
    arr = vehicles(2, 30)
    grid = 0.1 * np.arange(30)
    dropped = np.concatenate([grid[:10], grid[10:] + 0.1])          # one step of 0.2 s, as on real data
    s = parse(mp.build_scenario(arr, timestamps=dropped))
    assert s.flags & FLAG_TS_DROPPED and s.flags & FLAG_TS_IRREGULAR
    jitter = np.concatenate([grid[:10], grid[10:] + 0.003])         # one step of 0.103 s
    s = parse(mp.build_scenario(arr, timestamps=jitter))
    assert s.flags & FLAG_TS_IRREGULAR and not s.flags & FLAG_TS_DROPPED
    assert not parse(mp.build_scenario(arr, timestamps=grid)).flags & (FLAG_TS_DROPPED | FLAG_TS_IRREGULAR)
    assert not parse(mp.build_scenario(arr, timestamps=None)).flags & FLAG_TS_DROPPED   # synthesised grid
    assert timestamp_flags(np.array([0.0, 0.1, 0.3])) == FLAG_TS_DROPPED | FLAG_TS_IRREGULAR
    assert timestamp_flags(np.array([0.0, np.nan])) == FLAG_TS_IRREGULAR
    assert timestamp_flags(np.array([0.0])) == timestamp_flags(np.array([])) == 0


# ---- indices versus ids, SDC -------------------------------------------------------------------

def test_indices_and_ids_are_preserved():
    arr = vehicles(5, 12)
    sc = mp.build_scenario(arr, sdc_index=2, objects_of_interest=[103, 100],
                           tracks_to_predict=[(3, 2), (1, 1), (4, 0)])
    s = parse(sc)
    assert s.sdc_track_index == 2 and s.object_id[s.sdc_track_index] == 102          # an index
    np.testing.assert_array_equal(s.objects_of_interest, np.array([103, 100], np.int32))   # object ids
    np.testing.assert_array_equal(s.ttp_index, np.array([3, 1, 4], np.int32))        # indices
    np.testing.assert_array_equal(s.ttp_difficulty, np.array([2, 1, 0], np.int32))
    np.testing.assert_array_equal(s.object_id, 100 + np.arange(5))
    assert not s.flags & (FLAG_SDC_INVALID | FLAG_SDC_GAPS)
    empty = parse(mp.build_scenario(arr))
    for a in (empty.objects_of_interest, empty.ttp_index, empty.ttp_difficulty):
        assert a.dtype == np.int32 and a.shape == (0,)


def test_sdc_flags():
    arr = mp.track_arrays(4, 12)                                  # track 2 is a pedestrian
    s = parse(mp.build_scenario(arr, sdc_index=None))
    assert s.sdc_track_index == -1 and s.flags & FLAG_SDC_INVALID and not s.flags & FLAG_SDC_GAPS
    assert not s.fp_sdc.any() and s.extra == {}
    for raw_index in (4, 400, -3):                                # out of range
        s = parse(mp.build_scenario(arr, sdc_index=raw_index))
        assert s.sdc_track_index == -1 and s.flags & FLAG_SDC_INVALID
        assert s.extra == {"sdc_track_index_raw": raw_index} and not s.fp_sdc.any()
    s = parse(mp.build_scenario(arr, sdc_index=2))                # not a vehicle: index kept, flagged
    assert s.sdc_track_index == 2 and s.flags & FLAG_SDC_INVALID and not s.flags & FLAG_SDC_GAPS
    s = parse(mp.build_scenario(arr, sdc_index=1))
    assert s.sdc_track_index == 1 and not s.flags & (FLAG_SDC_INVALID | FLAG_SDC_GAPS) and s.fp_sdc.all()
    mp.invalidate(arr, 1, [4, 5])
    s = parse(mp.build_scenario(arr, sdc_index=1))
    assert s.flags & FLAG_SDC_GAPS and not s.flags & FLAG_SDC_INVALID
    assert not s.fp_sdc[4:6].any() and s.fp_sdc[:4].all() and s.fp_sdc[6:].all()
    assert not parse(mp.build_scenario(arr, sdc_index=0)).flags & FLAG_SDC_GAPS   # gaps of others do not count


def test_origin_rules():
    def pos(arr, i, t):
        return np.floor([arr["x"][i, t], arr["y"][i, t], arr["z"][i, t]])

    arr = vehicles(3, 12)
    mp.invalidate(arr, 0, slice(0, 3))                            # SDC first valid at t = 3
    np.testing.assert_array_equal(parse(mp.build_scenario(arr)).origin, pos(arr, 0, 3))
    np.testing.assert_array_equal(parse(mp.build_scenario(arr, sdc_index=2)).origin, pos(arr, 2, 0))

    mp.invalidate(arr, 0, slice(0, 12))                           # SDC never valid: first valid state of
    mp.invalidate(arr, 1, slice(0, 2))                            # the lowest track index that has one
    s = parse(mp.build_scenario(arr))
    np.testing.assert_array_equal(s.origin, pos(arr, 1, 2))
    np.testing.assert_array_equal(parse(mp.build_scenario(arr, sdc_index=None)).origin, pos(arr, 1, 2))
    assert np.abs(s.origin[0] + s.xyz[2, :, 0] - arr["x"][2]).max() < POS_TOL

    for i in range(3):                                            # nothing valid at all
        mp.invalidate(arr, i, slice(0, 12))
    s = parse(mp.build_scenario(arr))
    np.testing.assert_array_equal(s.origin, np.zeros(3))
    assert not s.valid.any() and np.isnan(s.xyz).all() and not s.fp_sdc.any() and not s.fp_dims.any()


# ---- fingerprints ------------------------------------------------------------------------------

def test_fingerprints_identify_the_same_instants():
    long = mp.track_arrays(4, 120, seed=5)                        # tracks 0, 1 vehicles; 2 pedestrian; 3 cyclist
    mp.invalidate(long, 1, slice(40, 50))
    a = parse(mp.build_scenario(mp.window(long, 0, 91)), rec=1)
    b = parse(mp.build_scenario(mp.window(long, 20, 111)), rec=2)
    assert not np.array_equal(a.origin, b.origin)                 # different origins, same raw values
    np.testing.assert_array_equal(a.fp_sdc[20:], b.fp_sdc[:71])
    np.testing.assert_array_equal(a.fp_dims[20:], b.fp_dims[:71])
    assert a.fp_sdc.dtype == np.uint64 and a.fp_dims.dtype == np.uint64
    assert a.fp_sdc.all() and len(set(a.fp_sdc.tolist())) == 91   # the SDC moves: all distinct
    assert not np.array_equal(a.fp_sdc[:71], b.fp_sdc[:71])       # different instants differ

    # the parser must hash the raw values exactly as womdcut.fphash defines
    w = mp.window(long, 0, 91)
    np.testing.assert_array_equal(a.fp_sdc, fphash.fp_sdc_series(w["x"][0], w["y"][0], w["valid"][0]))
    size = np.stack([w["length"], w["width"], w["height"]], axis=-1)
    np.testing.assert_array_equal(a.fp_dims, fphash.fp_dims_series(size, w["valid"], w["types"] == 1))


def test_fingerprints_resolve_one_nanometre_and_ignore_what_they_should():
    base = mp.track_arrays(4, 40, seed=6)
    a = parse(mp.build_scenario(base))

    moved = {k: v.copy() for k, v in base.items()}
    moved["x"][0, 30] += 1e-9                                     # SDC moved by one nanometre at one step
    assert moved["x"][0, 30] != base["x"][0, 30]
    b = parse(mp.build_scenario(moved))
    assert b.fp_sdc[30] != a.fp_sdc[30]
    np.testing.assert_array_equal(np.delete(b.fp_sdc, 30), np.delete(a.fp_sdc, 30))
    np.testing.assert_array_equal(b.fp_dims, a.fp_dims)
    np.testing.assert_array_equal(b.xyz, a.xyz)                   # invisible after the float32 conversion

    shifted = {k: v.copy() for k, v in base.items()}              # another global frame: fp_dims survives
    shifted["x"] += 1000.5
    shifted["y"] -= 77.25
    c = parse(mp.build_scenario(shifted))
    np.testing.assert_array_equal(c.fp_dims, a.fp_dims)
    assert (c.fp_sdc != a.fp_sdc).all()

    other = {k: v.copy() for k, v in base.items()}
    other["length"][2, :] += np.float32(0.5)                      # a pedestrian: not part of fp_dims
    other["x"][1, :] += 3.0                                       # a non-SDC vehicle moved: not part of fp_sdc
    d = parse(mp.build_scenario(other))
    np.testing.assert_array_equal(d.fp_dims, a.fp_dims)
    np.testing.assert_array_equal(d.fp_sdc, a.fp_sdc)
    other["width"][1, 7] = np.nextafter(other["width"][1, 7], np.float32(9.0))   # a vehicle, by one float32 ulp
    e = parse(mp.build_scenario(other))
    assert e.fp_dims[7] != a.fp_dims[7]
    np.testing.assert_array_equal(np.delete(e.fp_dims, 7), np.delete(a.fp_dims, 7))


# ---- map ---------------------------------------------------------------------------------------

KINDS = {"lane": KIND_LANE, "road_line": KIND_ROAD_LINE, "road_edge": KIND_ROAD_EDGE, "stop_sign": KIND_STOP_SIGN,
         "crosswalk": KIND_CROSSWALK, "speed_bump": KIND_SPEED_BUMP, "driveway": KIND_DRIVEWAY}


def segment_tuple(seg) -> tuple:
    return (seg.lane_start_index, seg.lane_end_index, seg.boundary_feature_id, seg.boundary_type)


def check_map_against_proto(sc, s) -> None:
    """Walk the proto the slow, obvious way and compare every MapArrays field."""
    m = s.map
    store.validate_map(m)
    assert m.n_features == len(sc.map_features)
    ref_nb, ref_lb, ref_ss = [], [], []
    cursor = 0
    for i, f in enumerate(sc.map_features):
        which = f.WhichOneof("feature_data")
        sub = getattr(f, which)
        assert m.feat_id[i] == f.id and m.kind[i] == KINDS[which]
        if which == "stop_sign":
            pts = [sub.position]
        else:
            pts = list(sub.polyline if which in ("lane", "road_line", "road_edge") else sub.polygon)
        assert m.pt_start[i] == cursor and m.n_pts[i] == len(pts)
        cursor += len(pts)
        raw = np.array([[p.x, p.y, p.z] for p in pts]).reshape(-1, 3)
        assert np.abs(s.origin + m.polyline(i).astype(np.float64) - raw).max() < POS_TOL
        entry = m.entry_ids[m.entry_ptr[i]:m.entry_ptr[i + 1]].tolist()
        exits = m.exit_ids[m.exit_ptr[i]:m.exit_ptr[i + 1]].tolist()
        if which == "lane":
            assert m.subtype[i] == sub.type and m.interpolating[i] == sub.interpolating
            if sub.HasField("speed_limit_mph"):
                assert m.speed_limit_mph[i] == np.float32(sub.speed_limit_mph)
            else:
                assert np.isnan(m.speed_limit_mph[i])
            assert entry == list(sub.entry_lanes) and exits == list(sub.exit_lanes)
            for side, neighbors in ((SIDE_LEFT, sub.left_neighbors), (SIDE_RIGHT, sub.right_neighbors)):
                for nb in neighbors:
                    ref_nb.append((i, side, nb.feature_id, nb.self_start_index, nb.self_end_index,
                                   nb.neighbor_start_index, nb.neighbor_end_index,
                                   [segment_tuple(b) for b in nb.boundaries]))
            for side, segments in ((SIDE_LEFT, sub.left_boundaries), (SIDE_RIGHT, sub.right_boundaries)):
                ref_lb.extend((i, side, *segment_tuple(b)) for b in segments)
        else:
            assert m.subtype[i] == (sub.type if which in ("road_line", "road_edge") else 0)
            assert np.isnan(m.speed_limit_mph[i]) and not m.interpolating[i] and entry == [] and exits == []
        if which == "stop_sign":
            ref_ss.append((i, list(sub.lane)))
    assert cursor == len(m.points)

    got_nb = [
        (int(m.nb_lane[k]), int(m.nb_side[k]), int(m.nb_feat_id[k]), int(m.nb_self_start[k]), int(m.nb_self_end[k]),
         int(m.nb_nbr_start[k]), int(m.nb_nbr_end[k]),
         [(int(m.nbb_start[q]), int(m.nbb_end[q]), int(m.nbb_feat_id[q]), int(m.nbb_type[q]))
          for q in range(m.nb_bnd_ptr[k], m.nb_bnd_ptr[k + 1])])
        for k in range(len(m.nb_lane))
    ]
    assert got_nb == ref_nb
    got_lb = list(zip(m.lb_lane.tolist(), m.lb_side.tolist(), m.lb_start.tolist(), m.lb_end.tolist(),
                      m.lb_feat_id.tolist(), m.lb_type.tolist(), strict=True))
    assert got_lb == ref_lb
    got_ss = [(int(m.ss_feat[k]), m.ss_lane_ids[m.ss_lane_ptr[k]:m.ss_lane_ptr[k + 1]].tolist())
              for k in range(len(m.ss_feat))]
    assert got_ss == ref_ss

    ref_sig = [(t, ls.lane, ls.state, (ls.stop_point.x, ls.stop_point.y) if ls.HasField("stop_point") else None)
               for t, d in enumerate(sc.dynamic_map_states) for ls in d.lane_states]
    assert len(m.sig_t) == len(ref_sig)
    for g, (t, lane, state, stop) in enumerate(ref_sig):
        assert (m.sig_t[g], m.sig_lane[g], m.sig_state[g]) == (t, lane, state)
        if stop is None:
            assert np.isnan(m.sig_stop_xy[g]).all()
        else:
            assert np.abs(s.origin[:2] + m.sig_stop_xy[g].astype(np.float64) - stop).max() < POS_TOL


def test_map_fields_match_the_proto():
    sc = mp.tiny_scenario(4, 20)
    s = parse(sc)
    check_map_against_proto(sc, s)
    m = s.map
    # spot checks with literal values, so that a mistake shared with the reference walk cannot hide
    assert m.feat_id.tolist() == [10, 11, 12, 50, 60, 70, 80, 81, 82]
    assert m.kind.tolist() == [1, 1, 1, 2, 3, 4, 5, 6, 7]
    assert m.subtype.tolist() == [2, 1, 2, 1, 2, 0, 0, 0, 0]
    assert m.n_pts.tolist() == [20, 20, 20, 23, 19, 1, 4, 5, 3] and m.points.shape == (115, 3)
    assert m.speed_limit_mph[0] == 25.0 and np.isnan(m.speed_limit_mph[1]) and m.speed_limit_mph[2] == 45.0
    assert m.interpolating.tolist() == [False, False, True] + [False] * 6
    assert m.entry_ptr.tolist() == [0, 0, 1, 3, 3, 3, 3, 3, 3, 3] and m.entry_ids.tolist() == [1001, 1002, 1002]
    assert m.exit_ptr.tolist() == [0, 1, 3, 3, 3, 3, 3, 3, 3, 3] and m.exit_ids.tolist() == [2000, 2001, 3001]
    # neighbours: lane index 0 has a left neighbour (id 11); lane 1 left (12) and right (10); lane 2 right (11)
    assert m.nb_lane.tolist() == [0, 1, 1, 2] and m.nb_side.tolist() == [SIDE_LEFT, SIDE_LEFT, SIDE_RIGHT, SIDE_RIGHT]
    assert m.nb_feat_id.tolist() == [11, 12, 10, 11]
    assert m.nb_self_start.tolist() == [1, 1, 0, 0] and m.nb_self_end.tolist() == [18, 18, 19, 19]   # as given
    assert m.nb_nbr_start.tolist() == [2, 2, 0, 0] and m.nb_nbr_end.tolist() == [19, 19, 19, 19]
    assert m.nb_bnd_ptr.tolist() == [0, 2, 3, 3, 3]
    assert m.nbb_start.tolist() == [1, 10, 1] and m.nbb_end.tolist() == [10, 18, 10]
    assert m.nbb_feat_id.tolist() == [50, 51, 50] and m.nbb_type.tolist() == [1, 2, 1]
    assert m.lb_lane.tolist() == [0, 0, 0, 1, 2] and m.lb_side.tolist() == [SIDE_LEFT, SIDE_RIGHT, SIDE_RIGHT, 0, 0]
    assert m.lb_start.tolist() == [0, 0, 10, 0, 0] and m.lb_end.tolist() == [19, 10, 19, 19, 19]
    assert m.lb_feat_id.tolist() == [50, 60, 60, 50, 50] and m.lb_type.tolist() == [1, 0, 6, 1, 1]
    assert m.ss_feat.tolist() == [5] and m.ss_lane_ptr.tolist() == [0, 2] and m.ss_lane_ids.tolist() == [10, 11]
    stop_sign = s.origin + m.polyline(5)[0].astype(np.float64)
    assert np.abs(stop_sign - [mp.X0 + 40.25, mp.Y0 - 3.5, mp.Z0 + 2.0]).max() < POS_TOL
    # signals: step t has t % 3 lane states
    assert m.sig_t.tolist() == [t for t in range(20) for _ in range(t % 3)]
    assert m.sig_lane[:3].tolist() == [10, 10, 11] and m.sig_state[:3].tolist() == [2, 3, 4]
    assert np.isnan(m.sig_stop_xy[2]).all() and not np.isnan(m.sig_stop_xy[:2]).any()


def test_polylines_keep_their_original_indices():
    sc = mp.build_scenario(vehicles(1, 5))
    lane = sc.map_features.add(id=10).lane
    for x in (0.0, 0.0, 0.0, 1.0, 1.0, 2.5):                     # repeated points must not be merged
        lane.polyline.add(x=mp.X0 + x, y=mp.Y0, z=mp.Z0)
    lane.left_neighbors.add(feature_id=11, self_start_index=2, self_end_index=5, neighbor_start_index=7,
                            neighbor_end_index=9)
    s = parse(sc)
    assert s.map.n_pts.tolist() == [6]
    recon_x = s.origin[0] + s.map.polyline(0)[:, 0]
    np.testing.assert_allclose(recon_x, mp.X0 + np.array([0, 0, 0, 1, 1, 2.5]), atol=POS_TOL)
    assert (s.map.nb_self_start[0], s.map.nb_self_end[0], s.map.nb_nbr_start[0], s.map.nb_nbr_end[0]) == (2, 5, 7, 9)
    check_map_against_proto(sc, s)


def test_map_edge_cases():
    # no map features at all: every array is empty but typed
    s = parse(mp.build_scenario(vehicles(2, 5)))
    m = s.map
    store.validate_map(m)
    assert m.n_features == 0 and m.points.shape == (0, 3) and m.sig_stop_xy.shape == (0, 2)
    assert m.entry_ptr.tolist() == [0] and m.nb_bnd_ptr.tolist() == [0] and m.ss_lane_ptr.tolist() == [0]

    # lanes without neighbours or boundaries; a stop sign without position; a feature without data
    sc = mp.build_scenario(vehicles(2, 5))
    mp.add_map(sc, n_lanes=2, n_pts=4, neighbors=False)
    sc.map_features.add(id=90).stop_sign.lane.append(10)
    sc.map_features.add(id=91)
    m = parse(sc).map
    store.validate_map(m)
    assert len(m.nb_lane) == 0 and len(m.lb_lane) == 0 and m.nb_bnd_ptr.tolist() == [0]
    assert m.feat_id[-2:].tolist() == [90, 91] and m.kind[-2:].tolist() == [KIND_STOP_SIGN, 0]
    assert m.n_pts[-2:].tolist() == [1, 0] and np.isnan(m.polyline(m.n_features - 2)).all()
    assert m.ss_feat.tolist() == [4, m.n_features - 2] and m.ss_lane_ids.tolist() == [10, 11, 10]
    assert not np.isnan(m.points[:-1]).any()


def test_with_map_false_only_drops_the_map():
    sc = mp.tiny_scenario(4, 30)
    full, bare = parse(sc), parse(sc, with_map=False)
    assert full.map is not None and bare.map is None
    mp.assert_scenarios_identical(dataclasses.replace(full, map=None), bare, check_extra=True)


def test_bytes_and_message_inputs_agree():
    sc = mp.tiny_scenario(3, 20)
    data = sc.SerializeToString()
    from_bytes = parse_scenario(data, SPLIT, 1, 2)
    from_message = parse_scenario(sc, SPLIT, 1, 2)
    mp.assert_scenarios_identical(from_bytes, from_message, check_extra=True)
    mp.assert_scenarios_identical(from_bytes, parse_scenario(bytearray(data), SPLIT, 1, 2))
    assert sc.SerializeToString() == data                         # the message is not modified


# ---- unknown and ignored fields ----------------------------------------------------------------

def test_unknown_fields_flag():
    sc = mp.tiny_scenario(3, 10)
    data = sc.SerializeToString()
    assert not parse_scenario(data, SPLIT, 0, 0).flags & FLAG_UNKNOWN_FIELDS
    feature = sc.map_features[1].SerializeToString() + UNKNOWN_FIELD
    lane_data = sc.map_features[0].lane.SerializeToString() + UNKNOWN_FIELD
    track_with_new_type = b"\x08\x05\x10\x09"                     # Track{id: 5, object_type: 9 (not in the enum)}
    cases = {
        "top level": data + UNKNOWN_FIELD,
        "map feature": data + top_level_field(8, feature),
        "lane message": data + top_level_field(
            8, b"\x08\x63" + varint((3 << 3) | 2) + varint(len(lane_data)) + lane_data),   # MapFeature{id: 99, lane}
        "track": data + top_level_field(2, track_with_new_type),
    }
    for name, blob in cases.items():
        for with_map in (True, False):                            # the flag does not depend on with_map
            s = parse_scenario(blob, SPLIT, 0, 0, with_map=with_map)
            assert s.flags & FLAG_UNKNOWN_FIELDS, (name, with_map)
    s = parse_scenario(cases["track"], SPLIT, 0, 0)
    assert s.n_tracks == 4 and s.object_id[3] == 5 and s.object_type[3] == 0   # proto2: unknown enum -> default
    assert s.flags & FLAG_LEN_MISMATCH                            # the appended track has no states


def test_lidar_and_camera_fields_are_ignored():
    sc = mp.tiny_scenario(3, 10)
    plain = parse(sc)
    frame = sc.compressed_frame_laser_data.add()
    frame.lasers.add(name=1).ri_return1.range_image_delta_compressed = b"\x00" * 64
    frame.pose.transform.extend([1.0] * 16)
    sc.frame_camera_tokens.add().camera_tokens.add(camera_name=1).tokens.extend([1, 2, 3])
    with_sensors = parse(sc)
    assert not with_sensors.flags & FLAG_UNKNOWN_FIELDS
    mp.assert_scenarios_identical(plain, with_sensors, check_extra=True)


# ---- degenerate inputs -------------------------------------------------------------------------

def test_degenerate_scenarios():
    s = parse_scenario(b"", SPLIT, 0, 0)                          # an empty message
    assert (s.n_tracks, s.n_steps, s.sdc_track_index, s.current_time_index, s.scenario_id) == (0, 0, -1, -1, "")
    assert s.flags == FLAG_TS_IRREGULAR | FLAG_SDC_INVALID
    assert s.xyz.shape == (0, 0, 3) and s.valid.shape == (0, 0) and s.fp_sdc.shape == (0,)
    assert s.map.n_features == 0
    store.validate_scenario(s)

    sc = mp.build_scenario(vehicles(0, 91), sdc_index=None)       # timestamps but no track
    s = parse(sc)
    assert (s.n_tracks, s.n_steps) == (0, 91) and s.flags == FLAG_SDC_INVALID
    assert s.vel.shape == (0, 91, 2) and not s.fp_dims.any() and not s.fp_sdc.any()
    store.validate_scenario(s)

    s = parse(mp.build_scenario(vehicles(1, 1)))                  # one track, one step
    assert s.flags == 0 and s.xyz.shape == (1, 1, 3) and s.valid.all()
    store.validate_scenario(s)


# ---- speed -------------------------------------------------------------------------------------

def best_of(fn, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def test_parse_speed_and_map_free_path_is_faster():
    """150 tracks x 199 steps, 400 lanes x 200 points. Target: at most 0.3 s per parse with the map."""
    data = mp.big_scenario().SerializeToString()
    s = parse_scenario(data, SPLIT, 0, 0)
    assert s.xyz.shape == (150, 199, 3) and s.map.points.shape == (80000, 3) and len(s.map.sig_t) == 199 * 20
    t_map = best_of(lambda: parse_scenario(data, SPLIT, 0, 0), 5)
    t_bare = best_of(lambda: parse_scenario(data, SPLIT, 0, 0, with_map=False), 5)
    print(f"\nparse_scenario: {t_map:.4f} s with map, {t_bare:.4f} s without ({len(data) / 1e6:.1f} MB record)")
    assert t_bare < 0.8 * t_map
    assert t_map < 1.0      # the 0.3 s target with a wide margin for a loaded machine (best of 5)
