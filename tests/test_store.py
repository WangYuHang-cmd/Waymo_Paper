"""Tests of womdcut.store: lossless Parquet round trip, file layout, validation, index, single-scenario load.

Every file is written under pytest's tmp_path; nothing touches the real store or the repository.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_protos as mp  # noqa: E402

from womdcut import paths, store  # noqa: E402
from womdcut.proto_io import parse_scenario  # noqa: E402
from womdcut.scenario import FLAG_LEN_MISMATCH, FLAG_SDC_INVALID, MapArrays, ScenarioArrays, make_uid  # noqa: E402

SPLIT = "synthetic"


def parsed(rec: int, n_tracks: int = 4, n_steps: int = 91, *, shard: int = 0, with_map: bool = True, **kwargs):
    """A parsed tiny scenario; with_map=False gives `map is None`."""
    sc = mp.tiny_scenario(n_tracks, n_steps, seed=rec, **kwargs)
    return parse_scenario(sc, SPLIT, shard, rec, with_map=with_map)


def random_map(rng: np.random.Generator, n_feat: int, n_nb: int, n_sig: int) -> MapArrays:
    """A MapArrays with consistent shapes and arbitrary content (not produced by the parser)."""
    n_pts = rng.integers(0, 6, n_feat).astype(np.int32)
    n_points = int(n_pts.sum())

    def csr(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        counts = rng.integers(0, 4, n_rows)
        ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        return ptr, rng.integers(-(1 << 40), 1 << 40, int(ptr[-1])).astype(np.int64)

    def ints(n: int, dtype, high: int = 100) -> np.ndarray:
        return rng.integers(0, high, n).astype(dtype)

    entry_ptr, entry_ids = csr(n_feat)
    exit_ptr, exit_ids = csr(n_feat)
    nb_bnd_ptr, nbb_feat_id = csr(n_nb)
    n_q = len(nbb_feat_id)
    n_b = int(rng.integers(0, 7))
    n_ss = int(rng.integers(0, 3))
    ss_lane_ptr, ss_lane_ids = csr(n_ss)
    points = rng.normal(0.0, 300.0, (n_points, 3)).astype(np.float32)
    points[rng.random(n_points) < 0.1] = np.nan
    stop_xy = rng.normal(0.0, 300.0, (n_sig, 2)).astype(np.float32)
    stop_xy[rng.random(n_sig) < 0.5] = np.nan
    speed = rng.uniform(5.0, 70.0, n_feat).astype(np.float32)
    speed[rng.random(n_feat) < 0.5] = np.nan
    return MapArrays(
        feat_id=rng.integers(0, 1 << 40, n_feat).astype(np.int64), kind=ints(n_feat, np.uint8, 8),
        subtype=ints(n_feat, np.uint8, 9), speed_limit_mph=speed, interpolating=rng.random(n_feat) < 0.5,
        pt_start=(np.cumsum(n_pts) - n_pts).astype(np.int32), n_pts=n_pts, points=points,
        entry_ptr=entry_ptr, entry_ids=entry_ids, exit_ptr=exit_ptr, exit_ids=exit_ids,
        nb_lane=ints(n_nb, np.int32), nb_side=ints(n_nb, np.uint8, 2), nb_feat_id=ints(n_nb, np.int64, 1 << 40),
        nb_self_start=ints(n_nb, np.int32), nb_self_end=ints(n_nb, np.int32), nb_nbr_start=ints(n_nb, np.int32),
        nb_nbr_end=ints(n_nb, np.int32), nb_bnd_ptr=nb_bnd_ptr,
        nbb_start=ints(n_q, np.int32), nbb_end=ints(n_q, np.int32), nbb_feat_id=nbb_feat_id,
        nbb_type=ints(n_q, np.uint8, 9),
        lb_lane=ints(n_b, np.int32), lb_side=ints(n_b, np.uint8, 2), lb_start=ints(n_b, np.int32),
        lb_end=ints(n_b, np.int32), lb_feat_id=ints(n_b, np.int64, 1 << 40), lb_type=ints(n_b, np.uint8, 9),
        ss_feat=ints(n_ss, np.int32), ss_lane_ptr=ss_lane_ptr, ss_lane_ids=ss_lane_ids,
        sig_t=ints(n_sig, np.uint16, 60000), sig_lane=ints(n_sig, np.int64, 1 << 40),
        sig_state=ints(n_sig, np.uint8, 9), sig_stop_xy=stop_xy,
    )


def random_scenario(seed: int, rec: int, n: int, t: int, with_map: bool = True, shard: int = 1) -> ScenarioArrays:
    """A ScenarioArrays with arbitrary content built directly (every component gets different values)."""
    rng = np.random.default_rng(seed)
    valid = rng.random((n, t)) < 0.7

    def field(*tail: int) -> np.ndarray:
        a = rng.normal(0.0, 50.0, (n, t, *tail)).astype(np.float32)
        a[~valid] = np.nan
        return a

    return ScenarioArrays(
        uid=make_uid(SPLIT, shard, rec), scenario_id=f"random-{seed}-é", split=SPLIT, shard=shard, rec=rec,
        timestamps=np.cumsum(rng.uniform(0.05, 0.15, t)), current_time_index=int(rng.integers(-1, max(t, 1))),
        sdc_track_index=int(rng.integers(-1, n)) if n else -1,
        objects_of_interest=rng.integers(-5, 5000, int(rng.integers(0, 4))).astype(np.int32),
        ttp_index=np.arange(min(n, 2), dtype=np.int32),
        ttp_difficulty=np.arange(min(n, 2), dtype=np.int32)[::-1].copy(),
        origin=np.floor(rng.normal(0.0, 5000.0, 3)),
        object_id=rng.permutation(10 * n)[:n].astype(np.int32), object_type=rng.integers(0, 5, n).astype(np.uint8),
        valid=valid, xyz=field(3), size=field(3), heading=field(), vel=field(2),
        fp_sdc=rng.integers(0, np.iinfo(np.uint64).max, t, dtype=np.uint64, endpoint=True),
        fp_dims=rng.integers(0, np.iinfo(np.uint64).max, t, dtype=np.uint64, endpoint=True),
        flags=int(rng.integers(0, 32)),
        map=random_map(rng, *(int(rng.integers(0, k)) for k in (9, 5, 30))) if with_map else None,
    )


def round_trip(scenarios, tmp_path, part: int = 0, with_map: bool = True) -> list[ScenarioArrays]:
    store.write_part(scenarios, SPLIT, part, root=tmp_path)
    return list(store.read_part(SPLIT, part, root=tmp_path, with_map=with_map))


def never_valid_track() -> ScenarioArrays:
    arr = mp.track_arrays(4, 91, seed=11)
    mp.invalidate(arr, 2, slice(0, 91))
    return parse_scenario(mp.build_scenario(arr, objects_of_interest=[102]), SPLIT, 0, 0)


def all_invalid() -> ScenarioArrays:
    arr = mp.track_arrays(2, 20, seed=12)
    for i in range(2):
        mp.invalidate(arr, i, slice(0, 20))
    return parse_scenario(mp.build_scenario(arr), SPLIT, 0, 0)


def zero_neighbours() -> ScenarioArrays:
    sc = mp.build_scenario(mp.track_arrays(3, 91, seed=13))
    mp.add_map(sc, neighbors=False)
    return parse_scenario(sc, SPLIT, 0, 0)


def flagged() -> ScenarioArrays:
    arr = mp.track_arrays(3, 20, seed=14)
    return parse_scenario(mp.build_scenario(arr, sdc_index=None, timestamps=None, n_states={1: 12}), SPLIT, 0, 0)


EDGE_CASES = {
    "T91": lambda: parsed(0, 4, 91),
    "T199": lambda: parsed(0, 4, 199),
    "single_track": lambda: parsed(0, 1, 91),
    "never_valid_track": never_valid_track,
    "all_states_invalid": all_invalid,
    "empty_objects_of_interest": lambda: parsed(0, 3, 91, objects_of_interest=(), tracks_to_predict=()),
    "zero_map_features": lambda: parse_scenario(mp.build_scenario(mp.track_arrays(3, 91)), SPLIT, 0, 0),
    "zero_neighbours": zero_neighbours,
    "map_none": lambda: parsed(0, 3, 91, with_map=False),
    "no_tracks": lambda: parse_scenario(mp.build_scenario(mp.track_arrays(0, 91), sdc_index=None), SPLIT, 0, 0),
    "empty_message": lambda: parse_scenario(b"", SPLIT, 0, 0),
    "flags_set": flagged,
    "random_with_map": lambda: random_scenario(1, 0, 5, 17, shard=0),
    "random_no_tracks": lambda: random_scenario(2, 0, 0, 9, shard=0),
    "random_no_steps": lambda: random_scenario(3, 0, 4, 0, shard=0),
}


# ---- lossless round trip -----------------------------------------------------------------------

@pytest.mark.parametrize("case", sorted(EDGE_CASES))
def test_round_trip_edge_cases(case, tmp_path):
    original = EDGE_CASES[case]()
    expectations = {      # the case really is what its name says
        "T91": lambda s: s.n_steps == 91, "T199": lambda s: s.n_steps == 199,
        "single_track": lambda s: s.n_tracks == 1,
        "never_valid_track": lambda s: not s.valid[2].any() and s.valid[0].all(),
        "all_states_invalid": lambda s: not s.valid.any(),
        "empty_objects_of_interest": lambda s: s.objects_of_interest.size == 0 and s.ttp_index.size == 0,
        "zero_map_features": lambda s: s.map is not None and s.map.n_features == 0,
        "zero_neighbours": lambda s: s.map.n_features > 0 and s.map.nb_lane.size == 0 and s.map.lb_lane.size == 0,
        "map_none": lambda s: s.map is None,
        "no_tracks": lambda s: s.n_tracks == 0 and s.n_steps == 91,
        "empty_message": lambda s: s.n_tracks == 0 and s.n_steps == 0,
        "flags_set": lambda s: s.flags & FLAG_LEN_MISMATCH and s.flags & FLAG_SDC_INVALID and s.sdc_track_index == -1,
    }
    if case in expectations:
        assert expectations[case](original)
    info = store.write_part([original], SPLIT, 0, root=tmp_path)
    (back,) = store.read_part(SPLIT, 0, root=tmp_path)
    mp.assert_scenarios_identical(original, back)
    assert back.extra == {}                                        # not persisted
    assert (info["maps_path"] is None) == (original.map is None)
    # and through the index, which is how later stages load scenarios
    store.write_index(SPLIT, root=tmp_path)
    mp.assert_scenarios_identical(original, store.load_scenario(original.uid, root=tmp_path))
    for a in (back.xyz, back.valid, back.timestamps, back.heading):
        assert a.flags.writeable and a.flags.c_contiguous         # ordinary arrays, not views of Arrow buffers


def test_round_trip_many_scenarios_and_row_groups(tmp_path):
    originals = [parsed(i, 1 + i % 5, (91, 199, 12)[i % 3], with_map=i % 4 != 3) for i in range(30)]
    originals += [random_scenario(100 + i, 30 + i, i % 4, 3 + i, with_map=i % 2 == 0, shard=0) for i in range(7)]
    info = store.write_part(originals, SPLIT, 5, root=tmp_path)
    assert info["tracks_rows"] == info["maps_rows"] == 37
    assert info["n_with_map"] == sum(s.map is not None for s in originals)
    assert info["tracks_path"] == tmp_path / SPLIT / "tracks" / "part-005.parquet"
    assert info["maps_path"] == tmp_path / SPLIT / "maps" / "part-005.parquet"
    assert info["tracks_bytes"] == info["tracks_path"].stat().st_size > 0
    assert info["maps_bytes"] == info["maps_path"].stat().st_size > 0
    back = list(store.read_part(SPLIT, 5, root=tmp_path))
    assert len(back) == 37
    for a, b in zip(originals, back, strict=True):                 # same order, identical content
        mp.assert_scenarios_identical(a, b)
    bare = list(store.read_part(SPLIT, 5, root=tmp_path, with_map=False))
    for a, b in zip(originals, bare, strict=True):
        mp.assert_scenarios_identical(dataclasses.replace(a, map=None), b)
    for kind in ("tracks", "maps"):
        md = pq.ParquetFile(store.part_path(SPLIT, 5, kind, tmp_path)).metadata
        assert [md.row_group(g).num_rows for g in range(md.num_row_groups)] == [16, 16, 5]


def test_first_map_after_several_row_groups(tmp_path):
    """Scenarios without a map followed by scenarios with one: the maps file stays row-aligned."""
    originals = [parsed(i, 2, 8, with_map=i >= 35 and i % 2 == 1) for i in range(41)]
    info = store.write_part(iter(originals), SPLIT, 0, root=tmp_path)      # an iterator is accepted
    assert info["maps_rows"] == 41 and info["n_with_map"] == 3
    back = list(store.read_part(SPLIT, 0, root=tmp_path))
    assert [s.map is not None for s in back] == [i >= 35 and i % 2 == 1 for i in range(41)]
    for a, b in zip(originals, back, strict=True):
        mp.assert_scenarios_identical(a, b)
    maps = pq.read_table(store.part_path(SPLIT, 0, "maps", tmp_path))
    assert maps.column("uid").to_pylist() == [s.uid for s in originals]
    assert maps.column("n_features").null_count == 38 and maps.column("points").null_count == 38


def test_maps_file_is_skipped_when_no_scenario_has_a_map(tmp_path):
    originals = [parsed(i, 3, 10, with_map=False) for i in range(3)]
    info = store.write_part(originals, SPLIT, 2, root=tmp_path)
    assert info["maps_path"] is None and info["maps_rows"] == 0 and info["maps_bytes"] == 0 and info["n_with_map"] == 0
    assert info["tracks_rows"] == 3
    assert not (tmp_path / SPLIT / "maps").exists()
    for a, b in zip(originals, store.read_part(SPLIT, 2, root=tmp_path, with_map=True), strict=True):
        assert b.map is None
        mp.assert_scenarios_identical(a, b)


def test_empty_part(tmp_path):
    info = store.write_part([], SPLIT, 0, root=tmp_path)
    assert info["tracks_rows"] == 0 and info["maps_path"] is None
    assert list(store.read_part(SPLIT, 0, root=tmp_path)) == []
    index = store.build_index(SPLIT, root=tmp_path)
    assert index.num_rows == 0 and index.schema.equals(store.INDEX_SCHEMA)


# ---- file layout -------------------------------------------------------------------------------

# docs/DATA_SPEC.md, written out independently of the schema objects in womdcut.store
SPEC_TRACK_COLUMNS = {
    "uid": pa.uint32(), "scenario_id": pa.string(), "shard": pa.uint16(), "rec": pa.uint16(),
    "n_tracks": pa.uint16(), "n_steps": pa.uint16(), "current_time_index": pa.int16(),
    "sdc_track_index": pa.int16(), "flags": pa.uint16(),
    "origin": pa.list_(pa.float64()), "timestamps": pa.list_(pa.float64()),
    "objects_of_interest": pa.list_(pa.int32()), "ttp_index": pa.list_(pa.int32()),
    "ttp_difficulty": pa.list_(pa.int32()), "object_id": pa.list_(pa.int32()),
    "object_type": pa.list_(pa.uint8()), "valid": pa.list_(pa.uint8()),
    "x": pa.list_(pa.float32()), "y": pa.list_(pa.float32()), "z": pa.list_(pa.float32()),
    "length": pa.list_(pa.float32()), "width": pa.list_(pa.float32()), "height": pa.list_(pa.float32()),
    "heading": pa.list_(pa.float32()), "vx": pa.list_(pa.float32()), "vy": pa.list_(pa.float32()),
    "fp_sdc": pa.list_(pa.uint64()), "fp_dims": pa.list_(pa.uint64()),
}


def test_parquet_layout_follows_the_spec(tmp_path):
    originals = [parsed(i, 3, 20) for i in range(20)]
    store.write_part(originals, SPLIT, 0, root=tmp_path)
    tracks = pq.ParquetFile(store.part_path(SPLIT, 0, "tracks", tmp_path))
    maps = pq.ParquetFile(store.part_path(SPLIT, 0, "maps", tmp_path))
    assert {f.name: f.type for f in tracks.schema_arrow} == SPEC_TRACK_COLUMNS
    map_fields = [f.name for f in dataclasses.fields(MapArrays)]
    assert maps.schema_arrow.names == ["uid", "n_features", "n_points", *map_fields]
    assert all(pa.types.is_list(maps.schema_arrow.field(name).type) for name in map_fields)

    n_float = 0
    for pf in (tracks, maps):
        md = pf.metadata
        assert md.num_rows == 20
        assert [md.row_group(g).num_rows for g in range(md.num_row_groups)] == [16, 4]
        for g in range(md.num_row_groups):
            for c in range(md.num_columns):
                col = md.row_group(g).column(c)
                assert col.compression == "ZSTD", col.path_in_schema
                is_float = col.physical_type in ("FLOAT", "DOUBLE")
                assert ("BYTE_STREAM_SPLIT" in col.encodings) == is_float, col.path_in_schema
                n_float += is_float
    assert n_float == 2 * (11 + 3)       # origin, timestamps, 9 state columns; 3 float map fields

    # one row holds the C-order flattening of the [N, T] arrays
    row = tracks.read_row_group(0).slice(3, 1).to_pydict()
    s = originals[3]
    assert row["uid"] == [s.uid] and row["n_tracks"] == [3] and row["n_steps"] == [20]
    assert row["origin"][0] == s.origin.tolist()
    np.testing.assert_array_equal(np.array(row["y"][0], np.float32).reshape(3, 20), s.xyz[..., 1])
    np.testing.assert_array_equal(np.array(row["vy"][0], np.float32).reshape(3, 20), s.vel[..., 1])
    np.testing.assert_array_equal(np.array(row["width"][0], np.float32).reshape(3, 20), s.size[..., 1])
    np.testing.assert_array_equal(np.array(row["valid"][0]).reshape(3, 20), s.valid.astype(np.uint8))
    map_row = maps.read_row_group(0).slice(3, 1).to_pydict()
    assert map_row["n_features"] == [s.map.n_features] and map_row["n_points"] == [len(s.map.points)]
    np.testing.assert_array_equal(np.array(map_row["points"][0], np.float32).reshape(-1, 3), s.map.points)


# ---- atomic writes and validation --------------------------------------------------------------

def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_write_is_atomic(tmp_path):
    good = [parsed(i, 2, 10) for i in range(20)]
    store.write_part(good, SPLIT, 0, root=tmp_path)
    before = tree(tmp_path)
    assert sorted(before) == [f"{SPLIT}/maps/part-000.parquet", f"{SPLIT}/tracks/part-000.parquet"]   # no .tmp left

    bad = [parsed(100 + i, 2, 10) for i in range(20)]
    bad[18].xyz = bad[18].xyz.astype(np.float64)                   # fails in the second row group
    with pytest.raises(TypeError, match="xyz"):
        store.write_part(bad, SPLIT, 0, root=tmp_path)
    assert tree(tmp_path) == before                                # old files intact, temporary files removed

    def failing():
        yield from bad[:17]
        raise RuntimeError("source failed")

    with pytest.raises(RuntimeError, match="source failed"):
        store.write_part(failing(), SPLIT, 1, root=tmp_path)
    assert tree(tmp_path) == before


def mutate(s: ScenarioArrays, name: str, value) -> ScenarioArrays:
    return dataclasses.replace(s, **{name: value})


def mutate_map(s: ScenarioArrays, name: str, value) -> ScenarioArrays:
    return dataclasses.replace(s, map=dataclasses.replace(s.map, **{name: value}))


BAD_SCENARIOS = {
    "xyz float64": lambda s: mutate(s, "xyz", s.xyz.astype(np.float64)),
    "heading shape": lambda s: mutate(s, "heading", s.heading[:, :-1]),
    "vel shape": lambda s: mutate(s, "vel", s.vel[..., :1]),
    "valid uint8": lambda s: mutate(s, "valid", s.valid.astype(np.uint8)),
    "timestamps float32": lambda s: mutate(s, "timestamps", s.timestamps.astype(np.float32)),
    "timestamps length": lambda s: mutate(s, "timestamps", s.timestamps[:-1]),
    "origin not integer": lambda s: mutate(s, "origin", s.origin + 0.5),
    "origin shape": lambda s: mutate(s, "origin", s.origin[:2]),
    "objects_of_interest int64": lambda s: mutate(s, "objects_of_interest", s.objects_of_interest.astype(np.int64)),
    "ttp lengths differ": lambda s: mutate(s, "ttp_difficulty", s.ttp_difficulty[:-1]),
    "object_type int32": lambda s: mutate(s, "object_type", s.object_type.astype(np.int32)),
    "fp_sdc length": lambda s: mutate(s, "fp_sdc", s.fp_sdc[:-1]),
    "fp_dims int64": lambda s: mutate(s, "fp_dims", s.fp_dims.astype(np.int64)),
    "size is a list": lambda s: mutate(s, "size", s.size.tolist()),
    "sdc index out of range": lambda s: mutate(s, "sdc_track_index", s.n_tracks),
    "sdc index below -1": lambda s: mutate(s, "sdc_track_index", -2),
    "flags too large": lambda s: mutate(s, "flags", 1 << 16),
    "current_time_index float": lambda s: mutate(s, "current_time_index", 10.0),
    "uid does not match": lambda s: mutate(s, "uid", s.uid + 1),
    "scenario_id bytes": lambda s: mutate(s, "scenario_id", b"abc"),
    "map feat_id int32": lambda s: mutate_map(s, "feat_id", s.map.feat_id.astype(np.int32)),
    "map points [P, 2]": lambda s: mutate_map(s, "points", s.map.points[:, :2]),
    "map points flat": lambda s: mutate_map(s, "points", s.map.points.ravel()),
    "map kind length": lambda s: mutate_map(s, "kind", s.map.kind[:-1]),
    "map interpolating uint8": lambda s: mutate_map(s, "interpolating", s.map.interpolating.astype(np.uint8)),
    "map entry_ptr length": lambda s: mutate_map(s, "entry_ptr", s.map.entry_ptr[:-1]),
    "map exit_ptr inconsistent": lambda s: mutate_map(s, "exit_ids", s.map.exit_ids[:-1]),
    "map nb_side length": lambda s: mutate_map(s, "nb_side", s.map.nb_side[:-1]),
    "map nbb_type length": lambda s: mutate_map(s, "nbb_type", s.map.nbb_type[:-1]),
    "map sig_stop_xy shape": lambda s: mutate_map(s, "sig_stop_xy", s.map.sig_stop_xy[:, :1]),
    "map sig_t int32": lambda s: mutate_map(s, "sig_t", s.map.sig_t.astype(np.int32)),
    "map points too few": lambda s: mutate_map(s, "points", s.map.points[:-1]),
    "map is a dict": lambda s: mutate(s, "map", {}),
}


@pytest.mark.parametrize("case", sorted(BAD_SCENARIOS))
def test_write_rejects_contract_violations(case, tmp_path):
    good = parsed(0, 3, 12)
    store.validate_scenario(good)
    bad = BAD_SCENARIOS[case](good)
    with pytest.raises((TypeError, ValueError)):
        store.write_part([bad], SPLIT, 0, root=tmp_path)
    assert tree(tmp_path) == {}


def test_write_rejects_wrong_split_duplicates_and_bad_arguments(tmp_path):
    a, b = parsed(0, 2, 5), parsed(1, 2, 5)
    with pytest.raises(ValueError, match="split"):
        store.write_part([a], "validation", 0, root=tmp_path)
    with pytest.raises(ValueError, match="duplicate uid"):
        store.write_part([a, b, a], SPLIT, 0, root=tmp_path)
    with pytest.raises(ValueError):
        store.write_part([a], "no_such_split", 0, root=tmp_path)
    with pytest.raises(ValueError):
        store.write_part([a], SPLIT, -1, root=tmp_path)
    assert tree(tmp_path) == {}


def test_default_root_and_repository_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "STORE", tmp_path / "default_store")
    s = parsed(0, 2, 5)
    info = store.write_part([s], SPLIT, 0)                          # root=None -> womdcut.paths.STORE
    assert info["tracks_path"] == tmp_path / "default_store" / SPLIT / "tracks" / "part-000.parquet"
    assert store.write_index(SPLIT) == tmp_path / "default_store" / "index" / f"{SPLIT}.parquet"
    mp.assert_scenarios_identical(s, store.load_scenario(s.uid))
    mp.assert_scenarios_identical(s, next(store.read_part(SPLIT, 0)))
    assert store.read_index(SPLIT).num_rows == 1

    inside = paths.CODE / "womdcut" / "_store_must_not_exist"       # data never goes into the repository
    with pytest.raises(RuntimeError, match="refusing"):
        store.write_part([s], SPLIT, 0, root=inside)
    with pytest.raises(RuntimeError, match="refusing"):
        store.write_index(SPLIT, root=inside)
    assert not inside.exists()


def test_stale_maps_file_is_detected(tmp_path):
    store.write_part([parsed(i, 2, 5) for i in range(3)], SPLIT, 0, root=tmp_path)
    replacement = [parsed(10 + i, 2, 5, with_map=False) for i in range(3)]
    info = store.write_part(replacement, SPLIT, 0, root=tmp_path)   # tracks replaced, old maps file stays
    assert info["maps_path"] is None and store.part_path(SPLIT, 0, "maps", tmp_path).exists()
    with pytest.raises(ValueError, match="not aligned"):
        list(store.read_part(SPLIT, 0, root=tmp_path))
    with pytest.raises(ValueError, match="not row-aligned"):
        store.build_index(SPLIT, root=tmp_path)
    for a, b in zip(replacement, store.read_part(SPLIT, 0, root=tmp_path, with_map=False), strict=True):
        mp.assert_scenarios_identical(a, b)


# ---- index -------------------------------------------------------------------------------------

def brute_force_summary(s: ScenarioArrays) -> tuple[int, float]:
    if s.sdc_track_index < 0:
        return 0, float("nan")
    i = s.sdc_track_index
    best = run = 0
    speeds = []
    for t in range(s.n_steps):
        if s.valid[i, t]:
            speeds.append(float(np.hypot(s.vel[i, t, 0], s.vel[i, t, 1])))
        run = run + 1 if s.valid[i, t] and np.hypot(s.vel[i, t, 0], s.vel[i, t, 1]) >= 5.0 else 0
        best = max(best, run)
    return best, float(np.mean(speeds)) if speeds else float("nan")


def with_sdc_speeds(s: ScenarioArrays, speeds, invalid=()) -> ScenarioArrays:
    """Replace the SDC's velocity by (speed, 0) for the given speeds and invalidate some steps."""
    i = s.sdc_track_index
    s.vel[i, :, 0] = np.asarray(speeds, dtype=np.float32)
    s.vel[i, :, 1] = 0.0
    for t in invalid:
        s.valid[i, t] = False
        for a in (s.xyz, s.size, s.vel, s.heading):
            a[i, t] = np.nan
    return s


def test_sdc_speed_summary():
    f4 = np.float32
    valid = np.ones(8, dtype=bool)
    assert store.sdc_speed_summary(valid, np.full(8, 3, f4), np.full(8, 4, f4)) == (8, 5.0)       # 5.0 counts
    assert store.sdc_speed_summary(valid, np.full(8, 4.99, f4), np.zeros(8, f4))[0] == 0
    vx = np.array([6, 6, 6, 1, 6, 6, 6, 6], f4)
    assert store.sdc_speed_summary(valid, vx, np.zeros(8, f4)) == (4, pytest.approx(43 / 8))
    gap = valid.copy()
    gap[5] = False                                                 # an invalid state breaks the run
    vx_gap = vx.copy()
    vx_gap[5] = np.nan
    assert store.sdc_speed_summary(gap, vx_gap, np.zeros(8, f4)) == (3, pytest.approx(37 / 7))
    # `valid` decides, also where an invalid state carries a finite velocity
    assert store.sdc_speed_summary(gap, np.full(8, 6, f4), np.zeros(8, f4)) == (5, 6.0)
    assert store.sdc_speed_summary(gap, np.array([6, 6, 6, 6, 6, 90, 6, 6], f4), np.zeros(8, f4)) == (5, 6.0)
    run, mean = store.sdc_speed_summary(np.zeros(8, bool), np.full(8, np.nan, f4), np.full(8, np.nan, f4))
    assert run == 0 and np.isnan(mean)
    assert store.sdc_speed_summary(np.array([True]), np.array([7], f4), np.array([0], f4)) == (1, 7.0)


def build_two_parts(tmp_path) -> tuple[list[ScenarioArrays], list[ScenarioArrays]]:
    part0 = [parsed(i, 2 + i % 3, 41, with_map=i % 5 != 0) for i in range(18)]
    # SDC speed patterns with known answers (41 steps)
    fast_slow = [6.0] * 10 + [4.0] * 5 + [7.0] * 26
    with_sdc_speeds(part0[1], fast_slow, invalid=[30])              # runs 10, 15 (15..29), 10 (31..40)
    with_sdc_speeds(part0[2], [4.0] * 41)                           # never fast
    with_sdc_speeds(part0[3], [5.0] * 41)                           # exactly at the threshold, whole window
    with_sdc_speeds(part0[4], fast_slow, invalid=range(41))         # SDC never valid
    part1 = [parsed(i, 3, 12, shard=1) for i in range(3)]
    part1.append(parse_scenario(mp.build_scenario(mp.track_arrays(4, 12), sdc_index=None), SPLIT, 1, 3))   # no SDC
    arr = mp.track_arrays(4, 41, seed=21)
    arr["types"][:] = 1
    part1.append(parse_scenario(mp.build_scenario(arr, sdc_index=2), SPLIT, 1, 4))   # the SDC is not track 0
    with_sdc_speeds(part1[4], [6.0] * 7 + [3.0] * 34)               # the other tracks are fast throughout
    store.write_part(part0, SPLIT, 0, root=tmp_path)
    store.write_part(part1, SPLIT, 7, root=tmp_path)
    return part0, part1


def test_index_contents(tmp_path):
    part0, part1 = build_two_parts(tmp_path)
    assert store.list_parts(SPLIT, tmp_path) == [0, 7]
    index = store.build_index(SPLIT, root=tmp_path)
    assert index.schema.equals(store.INDEX_SCHEMA)
    assert index.column_names == ["uid", "scenario_id", "part", "row", "n_tracks", "n_steps", "n_features",
                                  "sdc_track_index", "flags", "n_vehicles", "sdc_max_run_ge5", "sdc_mean_speed"]
    rows = index.to_pylist()
    assert len(rows) == 23
    expected = [(0, r, s) for r, s in enumerate(part0)] + [(7, r, s) for r, s in enumerate(part1)]
    for row, (part, r, s) in zip(rows, expected, strict=True):
        run, mean = brute_force_summary(s)
        assert (row["uid"], row["scenario_id"], row["part"], row["row"]) == (s.uid, s.scenario_id, part, r)
        assert (row["n_tracks"], row["n_steps"], row["flags"]) == (s.n_tracks, s.n_steps, s.flags)
        assert row["n_features"] == (s.map.n_features if s.map is not None else -1)
        assert row["sdc_track_index"] == s.sdc_track_index
        assert row["n_vehicles"] == int(s.is_vehicle.sum())
        assert row["sdc_max_run_ge5"] == run
        if np.isnan(mean):
            assert np.isnan(row["sdc_mean_speed"])
        else:
            assert row["sdc_mean_speed"] == pytest.approx(mean, rel=1e-12)
    assert [r["sdc_max_run_ge5"] for r in rows[1:5]] == [15, 0, 41, 0]
    assert rows[1]["sdc_mean_speed"] == pytest.approx((60 + 20 + 25 * 7) / 40) and np.isnan(rows[4]["sdc_mean_speed"])
    assert rows[0]["n_features"] == -1 and rows[1]["n_features"] == 9
    assert rows[21]["sdc_track_index"] == -1 and rows[21]["sdc_max_run_ge5"] == 0
    assert np.isnan(rows[21]["sdc_mean_speed"])
    assert [rows[k]["n_vehicles"] for k in (3, 5, 21)] == [2, 2, 2]      # tracks 2 and 3 are not vehicles
    assert rows[22]["sdc_track_index"] == 2 and rows[22]["sdc_max_run_ge5"] == 7 and rows[22]["n_vehicles"] == 4
    assert rows[22]["sdc_mean_speed"] == pytest.approx((7 * 6 + 34 * 3) / 41)

    path = store.write_index(SPLIT, root=tmp_path)
    assert path == tmp_path / "index" / f"{SPLIT}.parquet" and path == store.index_path(SPLIT, tmp_path)
    assert [p.name for p in path.parent.iterdir()] == [f"{SPLIT}.parquet"]      # no temporary file left
    stored = store.read_index(SPLIT, root=tmp_path)
    assert stored.schema.equals(store.INDEX_SCHEMA)
    assert stored.drop_columns("sdc_mean_speed").equals(index.drop_columns("sdc_mean_speed"))
    np.testing.assert_array_equal(stored.column("sdc_mean_speed").to_numpy(), index.column("sdc_mean_speed").to_numpy())


def test_index_needs_parts_and_distinct_uids(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.build_index(SPLIT, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        store.read_index(SPLIT, root=tmp_path)
    store.write_part([parsed(0, 2, 5), parsed(1, 2, 5)], SPLIT, 0, root=tmp_path)
    store.write_part([parsed(2, 2, 5), parsed(1, 2, 5)], SPLIT, 1, root=tmp_path)    # rec 1 again
    with pytest.raises(ValueError, match="duplicate uids"):
        store.build_index(SPLIT, root=tmp_path)


# ---- load_scenario -----------------------------------------------------------------------------

def test_load_scenario(tmp_path):
    part0, part1 = build_two_parts(tmp_path)
    store.write_index(SPLIT, root=tmp_path)
    index = store.read_index(SPLIT, root=tmp_path)
    for s in (part0[0], part0[5], part0[15], part0[16], part0[17], part1[0], part1[3], part1[4]):
        mp.assert_scenarios_identical(s, store.load_scenario(s.uid, root=tmp_path))
        mp.assert_scenarios_identical(s, store.load_scenario(np.uint32(s.uid), root=tmp_path, index=index))
        bare = store.load_scenario(s.uid, root=tmp_path, with_map=False, index=index)
        mp.assert_scenarios_identical(dataclasses.replace(s, map=None), bare)
    with pytest.raises(KeyError):
        store.load_scenario(make_uid(SPLIT, 2, 0), root=tmp_path, index=index)
    with pytest.raises(FileNotFoundError):                         # another split: no index there
        store.load_scenario(make_uid("validation", 0, 0), root=tmp_path)


def test_load_scenario_reads_one_row_group(tmp_path, monkeypatch):
    part0, _ = build_two_parts(tmp_path)
    store.write_index(SPLIT, root=tmp_path)
    index = store.read_index(SPLIT, root=tmp_path)
    calls = []
    original = pq.ParquetFile.read_row_group

    def spy(self, i, *args, **kwargs):
        calls.append(i)
        return original(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *a, **k: pytest.fail("whole file read"))
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("whole file read"))
    mp.assert_scenarios_identical(part0[17], store.load_scenario(part0[17].uid, root=tmp_path, index=index))
    assert calls == [1, 1]                                         # row 17 -> second row group of tracks and maps
    calls.clear()
    store.load_scenario(part0[3].uid, root=tmp_path, index=index, with_map=False)
    assert calls == [0]


def test_stale_index_is_detected(tmp_path):
    old = [parsed(i, 2, 5) for i in range(3)]
    store.write_part(old, SPLIT, 0, root=tmp_path)
    store.write_index(SPLIT, root=tmp_path)
    store.write_part([parsed(10 + i, 2, 5) for i in range(3)], SPLIT, 0, root=tmp_path)   # index not rebuilt
    with pytest.raises(ValueError, match="stale index"):
        store.load_scenario(old[1].uid, root=tmp_path)
    store.write_part(old[:1], SPLIT, 0, root=tmp_path)
    with pytest.raises(IndexError):
        store.load_scenario(old[2].uid, root=tmp_path)


def test_corrupt_schema_is_rejected(tmp_path):
    path = store.part_path(SPLIT, 0, "tracks", tmp_path)
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"uid": pa.array([1], pa.uint32())}), path)
    with pytest.raises(ValueError, match="schema"):
        store.read_part(SPLIT, 0, root=tmp_path)                    # raised at the call, before any iteration
    with pytest.raises(FileNotFoundError):
        store.read_part(SPLIT, 1, root=tmp_path)
