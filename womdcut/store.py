"""Compact Parquet store of ScenarioArrays (layout in docs/DATA_SPEC.md; `womdcut/scenario.py` is the contract).

    <root>/<split>/tracks/part-NNN.parquet   one row per scenario, track arrays
    <root>/<split>/maps/part-NNN.parquet     one row per scenario, MapArrays fields (row-aligned with tracks)
    <root>/index/<split>.parquet             one row per scenario: where it is, plus a few summaries

Array fields are flattened in C order into list columns; bool arrays are stored as uint8. Files are
zstd-compressed, float columns use BYTE_STREAM_SPLIT, and every row group holds ROW_GROUP scenarios so
that one scenario can be read without loading its part. The round trip ScenarioArrays -> Parquet ->
ScenarioArrays is lossless (same dtype, shape and values, NaN included); only `extra` is not persisted.

Row alignment: row r of the maps file belongs to row r of the tracks file (checked through `uid` on
every read). A scenario without a map (`map is None`) is a row of nulls in the maps file; when no
scenario of a part has a map the maps file is not written at all.

Index-versus-id conventions are those of the contract and are not changed by the store.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import fields as dataclass_fields
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from womdcut import paths
from womdcut.scenario import SPLIT_CODES, TYPE_VEHICLE, MapArrays, ScenarioArrays, make_uid, split_uid

ROW_GROUP = 16        # scenarios per Parquet row group
ZSTD_LEVEL = 3
SPEED_RUN_MIN = 5.0   # m/s, threshold of `sdc_max_run_ge5`

_U16_MAX = np.iinfo(np.uint16).max
_I16_MIN, _I16_MAX = np.iinfo(np.int16).min, np.iinfo(np.int16).max

# ---- schemas ----------------------------------------------------------------------------------

_TRACK_SCALARS = (
    ("uid", pa.uint32()), ("scenario_id", pa.string()), ("shard", pa.uint16()), ("rec", pa.uint16()),
    ("n_tracks", pa.uint16()), ("n_steps", pa.uint16()), ("current_time_index", pa.int16()),
    ("sdc_track_index", pa.int16()), ("flags", pa.uint16()),
)
# list columns of the tracks file: (column, numpy dtype of the stored values)
_TRACK_LISTS = (
    ("origin", np.float64), ("timestamps", np.float64), ("objects_of_interest", np.int32),
    ("ttp_index", np.int32), ("ttp_difficulty", np.int32), ("object_id", np.int32), ("object_type", np.uint8),
    ("valid", np.uint8), ("x", np.float32), ("y", np.float32), ("z", np.float32), ("length", np.float32),
    ("width", np.float32), ("height", np.float32), ("heading", np.float32), ("vx", np.float32),
    ("vy", np.float32), ("fp_sdc", np.uint64), ("fp_dims", np.uint64),
)
# MapArrays fields: (field, in-memory dtype, size key). Size keys: F features, P points (rows of 3),
# K neighbour entries, Q neighbour boundary segments, B lane boundary segments, S stop signs, G signal
# rows (sig_stop_xy has rows of 2); "+1" marks a CSR pointer; None = length given by its CSR pointer.
_MAP_FIELDS = (
    ("feat_id", np.int64, "F"), ("kind", np.uint8, "F"), ("subtype", np.uint8, "F"),
    ("speed_limit_mph", np.float32, "F"), ("interpolating", np.bool_, "F"), ("pt_start", np.int32, "F"),
    ("n_pts", np.int32, "F"), ("points", np.float32, "P"),
    ("entry_ptr", np.int32, "F+1"), ("entry_ids", np.int64, None),
    ("exit_ptr", np.int32, "F+1"), ("exit_ids", np.int64, None),
    ("nb_lane", np.int32, "K"), ("nb_side", np.uint8, "K"), ("nb_feat_id", np.int64, "K"),
    ("nb_self_start", np.int32, "K"), ("nb_self_end", np.int32, "K"), ("nb_nbr_start", np.int32, "K"),
    ("nb_nbr_end", np.int32, "K"), ("nb_bnd_ptr", np.int32, "K+1"),
    ("nbb_start", np.int32, "Q"), ("nbb_end", np.int32, "Q"), ("nbb_feat_id", np.int64, "Q"),
    ("nbb_type", np.uint8, "Q"),
    ("lb_lane", np.int32, "B"), ("lb_side", np.uint8, "B"), ("lb_start", np.int32, "B"),
    ("lb_end", np.int32, "B"), ("lb_feat_id", np.int64, "B"), ("lb_type", np.uint8, "B"),
    ("ss_feat", np.int32, "S"), ("ss_lane_ptr", np.int32, "S+1"), ("ss_lane_ids", np.int64, None),
    ("sig_t", np.uint16, "G"), ("sig_lane", np.int64, "G"), ("sig_state", np.uint8, "G"),
    ("sig_stop_xy", np.float32, "G"),
)
_MAP_2D = {"points": 3, "sig_stop_xy": 2}                    # trailing dimension of the 2-D fields
_MAP_CSR = (("entry_ptr", "entry_ids"), ("exit_ptr", "exit_ids"), ("nb_bnd_ptr", "nbb_start"),
            ("ss_lane_ptr", "ss_lane_ids"))                  # (pointer, array it indexes)
_NO_DICTIONARY = {"uid", "scenario_id", "fp_sdc", "fp_dims"}  # all-distinct values


def _stored(dtype) -> np.dtype:
    return np.dtype(np.uint8) if np.dtype(dtype) == np.bool_ else np.dtype(dtype)


TRACK_SCHEMA = pa.schema(
    [pa.field(name, typ) for name, typ in _TRACK_SCALARS]
    + [pa.field(name, pa.list_(pa.from_numpy_dtype(dt))) for name, dt in _TRACK_LISTS]
)
MAP_SCHEMA = pa.schema(
    [pa.field("uid", pa.uint32()), pa.field("n_features", pa.int32()), pa.field("n_points", pa.int32())]
    + [pa.field(name, pa.list_(pa.from_numpy_dtype(_stored(dt)))) for name, dt, _ in _MAP_FIELDS]
)
INDEX_SCHEMA = pa.schema([
    ("uid", pa.uint32()), ("scenario_id", pa.string()), ("part", pa.uint16()), ("row", pa.uint32()),
    ("n_tracks", pa.uint16()), ("n_steps", pa.uint16()), ("n_features", pa.int32()),
    ("sdc_track_index", pa.int16()), ("flags", pa.uint16()), ("n_vehicles", pa.uint16()),
    ("sdc_max_run_ge5", pa.uint16()), ("sdc_mean_speed", pa.float64()),
])

# The store must cover the contract exactly; fail at import if scenario.py gained or lost a field.
_SCENARIO_FIELDS = {
    "uid", "scenario_id", "split", "shard", "rec", "timestamps", "current_time_index", "sdc_track_index",
    "objects_of_interest", "ttp_index", "ttp_difficulty", "origin", "object_id", "object_type", "valid", "xyz",
    "size", "heading", "vel", "fp_sdc", "fp_dims", "flags", "map", "extra",
}
if {f.name for f in dataclass_fields(ScenarioArrays)} != _SCENARIO_FIELDS:
    raise ImportError("womdcut.store is out of date with ScenarioArrays in womdcut/scenario.py")
if [f.name for f in dataclass_fields(MapArrays)] != [name for name, _, _ in _MAP_FIELDS]:
    raise ImportError("womdcut.store is out of date with MapArrays in womdcut/scenario.py")


# ---- paths ------------------------------------------------------------------------------------

def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else paths.STORE


def part_path(split: str, part: int, kind: str = "tracks", root: Path | None = None) -> Path:
    """File of one part; kind is "tracks" or "maps"."""
    if kind not in ("tracks", "maps"):
        raise ValueError(f"kind must be 'tracks' or 'maps', got {kind!r}")
    if not 0 <= int(part) <= _U16_MAX:
        raise ValueError(f"part out of range: {part}")
    return _root(root) / split / kind / f"part-{int(part):03d}.parquet"


def index_path(split: str, root: Path | None = None) -> Path:
    return _root(root) / "index" / f"{split}.parquet"


def list_parts(split: str, root: Path | None = None) -> list[int]:
    """Part numbers that have a tracks file, ascending."""
    directory = _root(root) / split / "tracks"
    found = (re.fullmatch(r"part-(\d+)\.parquet", p.name) for p in directory.glob("part-*.parquet"))
    return sorted(int(m.group(1)) for m in found if m)


# ---- validation -------------------------------------------------------------------------------

def _check_array(owner: str, name: str, a, dtype, shape: tuple) -> None:
    if not isinstance(a, np.ndarray):
        raise TypeError(f"{owner}: {name} must be a numpy array, got {type(a).__name__}")
    if a.dtype != np.dtype(dtype):
        raise TypeError(f"{owner}: {name} must be {np.dtype(dtype)}, got {a.dtype}")
    if a.shape != shape:
        raise ValueError(f"{owner}: {name} must have shape {shape}, got {a.shape}")


def _check_int(owner: str, name: str, v, lo: int, hi: int) -> None:
    if isinstance(v, bool) or not isinstance(v, int | np.integer):
        raise TypeError(f"{owner}: {name} must be an int, got {type(v).__name__}")
    if not lo <= v <= hi:
        raise ValueError(f"{owner}: {name} = {v} outside [{lo}, {hi}]")


def _map_sizes(m: MapArrays) -> dict[str, int]:
    return {"F": len(m.feat_id), "P": len(m.points), "K": len(m.nb_lane), "Q": len(m.nbb_start),
            "B": len(m.lb_lane), "S": len(m.ss_feat), "G": len(m.sig_t)}


def validate_map(m: MapArrays, owner: str = "map") -> None:
    """Raise TypeError / ValueError unless every MapArrays field has the contract's dtype and shape."""
    if not isinstance(m, MapArrays):
        raise TypeError(f"{owner}: expected MapArrays, got {type(m).__name__}")
    for name, _, _ in _MAP_FIELDS:           # type and rank first, so that the sizes below are defined
        a = getattr(m, name)
        if not isinstance(a, np.ndarray) or a.ndim != (2 if name in _MAP_2D else 1):
            raise TypeError(f"{owner}: {name} must be a {2 if name in _MAP_2D else 1}-D numpy array")
    sizes = _map_sizes(m)
    for name, dtype, key in _MAP_FIELDS:
        a = getattr(m, name)
        if key is None:
            n = len(a)
        elif key.endswith("+1"):
            n = sizes[key[:-2]] + 1
        else:
            n = sizes[key]
        _check_array(owner, name, a, dtype, (n, _MAP_2D[name]) if name in _MAP_2D else (n,))
    for ptr_name, ids_name in _MAP_CSR:
        ptr = getattr(m, ptr_name)
        if ptr[0] != 0 or ptr[-1] != len(getattr(m, ids_name)) or bool((np.diff(ptr) < 0).any()):
            raise ValueError(f"{owner}: {ptr_name} is not a valid CSR pointer into {ids_name}")
    if sizes["F"] and (int(m.pt_start.min()) < 0 or int(m.n_pts.min()) < 0
                       or int((m.pt_start.astype(np.int64) + m.n_pts).max()) > sizes["P"]):
        raise ValueError(f"{owner}: pt_start / n_pts point outside `points`")


def validate_scenario(s: ScenarioArrays) -> None:
    """Raise TypeError / ValueError unless `s` matches the contract's dtypes, shapes and value ranges."""
    if not isinstance(s, ScenarioArrays):
        raise TypeError(f"expected ScenarioArrays, got {type(s).__name__}")
    owner = f"scenario uid={s.uid!r}"
    if s.split not in SPLIT_CODES:
        raise ValueError(f"{owner}: unknown split {s.split!r}")
    _check_int(owner, "shard", s.shard, 0, _U16_MAX)
    _check_int(owner, "rec", s.rec, 0, _U16_MAX)
    _check_int(owner, "uid", s.uid, 0, np.iinfo(np.uint32).max)
    if s.uid != make_uid(s.split, int(s.shard), int(s.rec)):
        raise ValueError(f"{owner}: uid does not match (split, shard, rec) = ({s.split}, {s.shard}, {s.rec})")
    if not isinstance(s.scenario_id, str):
        raise TypeError(f"{owner}: scenario_id must be str")
    for name in ("timestamps", "object_id"):
        if not isinstance(getattr(s, name), np.ndarray) or getattr(s, name).ndim != 1:
            raise TypeError(f"{owner}: {name} must be a 1-D numpy array")
    n, t = len(s.object_id), len(s.timestamps)
    if n > _U16_MAX or t > _U16_MAX:
        raise ValueError(f"{owner}: n_tracks = {n} or n_steps = {t} does not fit uint16")
    for name, dtype, shape in (
        ("timestamps", np.float64, (t,)), ("origin", np.float64, (3,)),
        ("objects_of_interest", np.int32, None), ("ttp_index", np.int32, None),
        ("ttp_difficulty", np.int32, np.shape(s.ttp_index)),
        ("object_id", np.int32, (n,)), ("object_type", np.uint8, (n,)), ("valid", np.bool_, (n, t)),
        ("xyz", np.float32, (n, t, 3)), ("size", np.float32, (n, t, 3)), ("heading", np.float32, (n, t)),
        ("vel", np.float32, (n, t, 2)), ("fp_sdc", np.uint64, (t,)), ("fp_dims", np.uint64, (t,)),
    ):
        a = getattr(s, name)
        _check_array(owner, name, a, dtype, shape if shape is not None else (np.size(a),))
    if not bool(np.all(np.isfinite(s.origin) & (s.origin == np.floor(s.origin)))):
        raise ValueError(f"{owner}: origin must be finite and integer-valued, got {s.origin}")
    _check_int(owner, "current_time_index", s.current_time_index, _I16_MIN, _I16_MAX)
    _check_int(owner, "sdc_track_index", s.sdc_track_index, -1, n - 1)   # -1 or a valid INDEX
    _check_int(owner, "flags", s.flags, 0, _U16_MAX)
    if s.map is not None:
        validate_map(s.map, owner + " map")


# ---- ScenarioArrays -> Arrow -------------------------------------------------------------------

def _track_cells(s: ScenarioArrays) -> dict[str, np.ndarray]:
    """Flat (C order) arrays of one scenario, keyed by the list columns of the tracks file."""
    return {
        "origin": s.origin, "timestamps": s.timestamps, "objects_of_interest": s.objects_of_interest,
        "ttp_index": s.ttp_index, "ttp_difficulty": s.ttp_difficulty, "object_id": s.object_id,
        "object_type": s.object_type, "valid": s.valid.astype(np.uint8).ravel(),
        "x": s.xyz[..., 0].ravel(), "y": s.xyz[..., 1].ravel(), "z": s.xyz[..., 2].ravel(),
        "length": s.size[..., 0].ravel(), "width": s.size[..., 1].ravel(), "height": s.size[..., 2].ravel(),
        "heading": s.heading.ravel(), "vx": s.vel[..., 0].ravel(), "vy": s.vel[..., 1].ravel(),
        "fp_sdc": s.fp_sdc, "fp_dims": s.fp_dims,
    }


def _list_array(cells: list[np.ndarray | None], dtype: np.dtype) -> pa.ListArray:
    """One list per cell (None -> null). Every cell is a 1-D array of `dtype`."""
    offsets = np.zeros(len(cells) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum([0 if c is None else c.size for c in cells])
    present = [c for c in cells if c is not None]
    values = np.concatenate(present) if present else np.empty(0, dtype=dtype)
    if values.dtype != dtype:
        raise TypeError(f"internal error: list values are {values.dtype}, expected {dtype}")
    mask = pa.array([c is None for c in cells], pa.bool_()) if len(present) < len(cells) else None
    return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(values, pa.from_numpy_dtype(dtype)),
                                    mask=mask)


def _tracks_table(batch: list[ScenarioArrays]) -> pa.Table:
    scalars = {
        "uid": [s.uid for s in batch], "scenario_id": [s.scenario_id for s in batch],
        "shard": [s.shard for s in batch], "rec": [s.rec for s in batch],
        "n_tracks": [s.n_tracks for s in batch], "n_steps": [s.n_steps for s in batch],
        "current_time_index": [s.current_time_index for s in batch],
        "sdc_track_index": [s.sdc_track_index for s in batch], "flags": [s.flags for s in batch],
    }
    cells = [_track_cells(s) for s in batch]
    columns = [pa.array(scalars[name], typ) for name, typ in _TRACK_SCALARS]
    columns += [_list_array([c[name] for c in cells], np.dtype(dt)) for name, dt in _TRACK_LISTS]
    return pa.Table.from_arrays(columns, schema=TRACK_SCHEMA)


def _maps_table(uids: list[int], maps: list[MapArrays | None]) -> pa.Table:
    columns = [
        pa.array(uids, pa.uint32()),
        pa.array([None if m is None else m.n_features for m in maps], pa.int32()),
        pa.array([None if m is None else len(m.points) for m in maps], pa.int32()),
    ]
    for name, dt, _ in _MAP_FIELDS:
        stored = _stored(dt)
        cells = [None if m is None else getattr(m, name).astype(stored, copy=False).ravel() for m in maps]
        columns.append(_list_array(cells, stored))
    return pa.Table.from_arrays(columns, schema=MAP_SCHEMA)


def _writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    """zstd everywhere; BYTE_STREAM_SPLIT on float columns, dictionary encoding on the low-cardinality rest."""
    split_cols, dict_cols = [], []
    for f in schema:
        is_list = pa.types.is_list(f.type)
        column = f"{f.name}.list.element" if is_list else f.name
        if pa.types.is_floating(f.type.value_type if is_list else f.type):
            split_cols.append(column)
        elif f.name not in _NO_DICTIONARY:
            dict_cols.append(column)
    return pq.ParquetWriter(path, schema, compression="zstd", compression_level=ZSTD_LEVEL,
                            use_dictionary=dict_cols, use_byte_stream_split=split_cols, write_statistics=["uid"])


def write_part(scenarios: Iterable[ScenarioArrays], split: str, part: int, root: Path | None = None) -> dict:
    """Write the scenarios of one part to `<root>/<split>/{tracks,maps}/part-NNN.parquet`.

    scenarios: a list (or any iterable; it is consumed ROW_GROUP scenarios at a time, so a generator
        keeps memory flat). Every scenario must belong to `split` and pass validate_scenario; uids must
        be distinct. Row r of the files is the r-th scenario.
    Atomic: each file is written as `<name>.tmp` and moved into place with os.replace only after
    everything was written (maps first, then tracks); on any error the temporary files are removed and
    existing files are left as they were. The maps file is not written when every scenario has
    `map is None`; an existing maps file of that part is then left untouched, and because readers
    check its uids against the tracks file, a maps file of other scenarios is reported, never used.

    Returns {"split", "part", "tracks_path", "maps_path" (None if skipped), "tracks_rows", "maps_rows",
    "n_with_map", "tracks_bytes", "maps_bytes"} (rows = scenarios; sizes in bytes on disk).
    """
    if split not in SPLIT_CODES:
        raise ValueError(f"unknown split {split!r}")
    tracks_path, maps_path = part_path(split, part, "tracks", root), part_path(split, part, "maps", root)
    paths.assert_not_in_repo(tracks_path)
    tracks_tmp = tracks_path.with_name(tracks_path.name + ".tmp")
    maps_tmp = maps_path.with_name(maps_path.name + ".tmp")
    tracks_path.parent.mkdir(parents=True, exist_ok=True)

    uids: list[int] = []
    seen: set[int] = set()
    n_with_map = 0
    tracks_writer = maps_writer = None
    try:
        tracks_writer = _writer(tracks_tmp, TRACK_SCHEMA)
        it = iter(scenarios)
        while batch := list(islice(it, ROW_GROUP)):
            for s in batch:
                validate_scenario(s)
                if s.split != split:
                    raise ValueError(f"scenario uid={s.uid} belongs to split {s.split!r}, not {split!r}")
                if s.uid in seen:
                    raise ValueError(f"duplicate uid {s.uid} in part {part} of {split}")
                seen.add(s.uid)
            tracks_writer.write_table(_tracks_table(batch), row_group_size=ROW_GROUP)
            maps = [s.map for s in batch]
            batch_uids = [int(s.uid) for s in batch]
            if maps_writer is None and any(m is not None for m in maps):
                maps_path.parent.mkdir(parents=True, exist_ok=True)
                maps_writer = _writer(maps_tmp, MAP_SCHEMA)
                for start in range(0, len(uids), ROW_GROUP):     # earlier row groups had no map at all
                    earlier = uids[start:start + ROW_GROUP]
                    maps_writer.write_table(_maps_table(earlier, [None] * len(earlier)), row_group_size=ROW_GROUP)
            if maps_writer is not None:
                maps_writer.write_table(_maps_table(batch_uids, maps), row_group_size=ROW_GROUP)
            n_with_map += sum(m is not None for m in maps)
            uids.extend(batch_uids)
        tracks_writer.close()
        if maps_writer is not None:
            maps_writer.close()
            os.replace(maps_tmp, maps_path)
        os.replace(tracks_tmp, tracks_path)
    except BaseException:
        for writer in (tracks_writer, maps_writer):
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
        for tmp in (tracks_tmp, maps_tmp):
            tmp.unlink(missing_ok=True)
        raise
    has_maps = maps_writer is not None
    return {
        "split": split, "part": int(part),
        "tracks_path": tracks_path, "maps_path": maps_path if has_maps else None,
        "tracks_rows": len(uids), "maps_rows": len(uids) if has_maps else 0, "n_with_map": n_with_map,
        "tracks_bytes": tracks_path.stat().st_size, "maps_bytes": maps_path.stat().st_size if has_maps else 0,
    }


# ---- Arrow -> ScenarioArrays -------------------------------------------------------------------

def _open(path: Path, schema: pa.Schema) -> pq.ParquetFile:
    pf = pq.ParquetFile(path)
    if not pf.schema_arrow.equals(schema):
        pf.close()
        raise ValueError(f"{path} does not have the expected schema")
    return pf


def _columns(table: pa.Table) -> dict:
    """Column name -> Python list (scalar columns) or (values, offsets) numpy arrays (list columns)."""
    out = {}
    for name in table.column_names:
        col = table.column(name).combine_chunks()
        if pa.types.is_list(col.type):
            out[name] = (col.values.to_numpy(zero_copy_only=False), col.offsets.to_numpy())
        else:
            out[name] = col.to_pylist()
    return out


def _cell(cols: dict, name: str, r: int, n: int | None = None) -> np.ndarray:
    """Values of list column `name` in row r (a view); `n` is the required length."""
    values, offsets = cols[name]
    cell = values[offsets[r]:offsets[r + 1]]
    if n is not None and cell.size != n:
        raise ValueError(f"corrupt store: column {name} holds {cell.size} values in row {r}, expected {n}")
    return cell


def _map_from_row(cols: dict, r: int) -> MapArrays | None:
    if cols["n_features"][r] is None:
        return None
    out = {}
    for name, dt, _ in _MAP_FIELDS:
        a = _cell(cols, name, r)
        a = a != 0 if np.dtype(dt) == np.bool_ else np.array(a)
        out[name] = a.reshape(-1, _MAP_2D[name]) if name in _MAP_2D else a
    m = MapArrays(**out)
    if m.n_features != cols["n_features"][r] or len(m.points) != cols["n_points"][r]:
        raise ValueError(f"corrupt store: map row {r} disagrees with its n_features / n_points")
    return m


def _scenario_from_row(cols: dict, r: int, split: str, map_cols: dict | None, map_r: int) -> ScenarioArrays:
    uid = cols["uid"][r]
    shard, rec = cols["shard"][r], cols["rec"][r]
    if split_uid(uid) != (split, shard, rec):
        raise ValueError(f"corrupt store: uid {uid} does not decode to ({split}, {shard}, {rec})")
    n, t = cols["n_tracks"][r], cols["n_steps"][r]
    if map_cols is not None and map_cols["uid"][map_r] != uid:
        raise ValueError(f"maps file is not aligned with the tracks file: uid {map_cols['uid'][map_r]} != {uid}")

    def grid(*names: str) -> np.ndarray:
        """[N, T] from one column, [N, T, C] from C columns (always a fresh array)."""
        parts = [_cell(cols, name, r, n * t) for name in names]
        if len(parts) == 1:
            return np.array(parts[0]).reshape(n, t)
        return np.stack(parts, axis=-1).reshape(n, t, len(parts))

    return ScenarioArrays(
        uid=uid,
        scenario_id=cols["scenario_id"][r],
        split=split,
        shard=shard,
        rec=rec,
        timestamps=np.array(_cell(cols, "timestamps", r, t)),
        current_time_index=cols["current_time_index"][r],
        sdc_track_index=cols["sdc_track_index"][r],
        objects_of_interest=np.array(_cell(cols, "objects_of_interest", r)),
        ttp_index=np.array(_cell(cols, "ttp_index", r)),
        ttp_difficulty=np.array(_cell(cols, "ttp_difficulty", r)),
        origin=np.array(_cell(cols, "origin", r, 3)),
        object_id=np.array(_cell(cols, "object_id", r, n)),
        object_type=np.array(_cell(cols, "object_type", r, n)),
        valid=grid("valid") != 0,
        xyz=grid("x", "y", "z"),
        size=grid("length", "width", "height"),
        heading=grid("heading"),
        vel=grid("vx", "vy"),
        fp_sdc=np.array(_cell(cols, "fp_sdc", r, t)),
        fp_dims=np.array(_cell(cols, "fp_dims", r, t)),
        flags=cols["flags"][r],
        map=_map_from_row(map_cols, map_r) if map_cols is not None else None,
    )


def _group_rows(pf: pq.ParquetFile) -> list[int]:
    return [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]


def _locate(pf: pq.ParquetFile, row: int, path: Path) -> tuple[int, int]:
    """(row group, row inside it) of row `row` of the file."""
    start = 0
    for g, n in enumerate(_group_rows(pf)):
        if row < start + n:
            return g, row - start
        start += n
    raise IndexError(f"row {row} is beyond the {start} rows of {path}")


def _iter_part(tracks: pq.ParquetFile, maps: pq.ParquetFile | None, split: str) -> Iterator[ScenarioArrays]:
    try:
        for g in range(tracks.metadata.num_row_groups):
            cols = _columns(tracks.read_row_group(g))
            map_cols = _columns(maps.read_row_group(g)) if maps is not None else None
            for r in range(len(cols["uid"])):
                yield _scenario_from_row(cols, r, split, map_cols, r)
    finally:
        tracks.close()
        if maps is not None:
            maps.close()


def read_part(split: str, part: int, root: Path | None = None, with_map: bool = True) -> Iterator[ScenarioArrays]:
    """Iterate over the scenarios of one part in file order, one row group in memory at a time.

    with_map=False never opens the maps file (`map` is None). With with_map=True, `map` is None for
    scenarios stored without a map, and for all of them when the part has no maps file.
    The files are opened and checked here, so a missing or malformed part raises at the call, not at
    the first `next()`; a maps file that belongs to other scenarios raises ValueError during iteration.
    """
    tracks_path, maps_path = part_path(split, part, "tracks", root), part_path(split, part, "maps", root)
    tracks = _open(tracks_path, TRACK_SCHEMA)
    maps = None
    try:
        if with_map and maps_path.exists():
            maps = _open(maps_path, MAP_SCHEMA)
            if _group_rows(maps) != _group_rows(tracks):
                raise ValueError(f"{maps_path} is not row-aligned with {tracks_path}")
    except BaseException:
        tracks.close()
        if maps is not None:
            maps.close()
        raise
    return _iter_part(tracks, maps, split)


# ---- index ------------------------------------------------------------------------------------

def sdc_speed_summary(valid: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> tuple[int, float]:
    """Speed summary of one track (used for the SDC).

    valid: bool [T]; vx, vy: float32 [T] in m/s along the global axes. Speed is np.hypot(vx, vy) in
    float32, exactly as ScenarioArrays.speed(); states with valid False never count, whatever they hold.
    Returns
    - the longest run, in frames, of consecutive valid states with speed >= 5 m/s (0 if none);
    - the mean speed over the valid states in m/s (float64; NaN if no state is valid).
    """
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        return 0, float("nan")
    with np.errstate(invalid="ignore"):
        speed = np.hypot(vx, vy)
        fast = valid & (speed >= np.float32(SPEED_RUN_MIN))
    edges = np.diff(np.concatenate(([0], fast.astype(np.int8), [0])))
    run_lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(run_lengths.max()) if run_lengths.size else 0, float(np.mean(speed[valid], dtype=np.float64))


_INDEX_READ = ["uid", "scenario_id", "n_tracks", "n_steps", "sdc_track_index", "flags", "object_type", "valid",
               "vx", "vy"]


def _index_part(split: str, part: int, root: Path | None) -> pa.Table:
    """Index rows of one part (schema INDEX_SCHEMA), in file order."""
    tracks_path, maps_path = part_path(split, part, "tracks", root), part_path(split, part, "maps", root)
    map_uids = n_features = None
    if maps_path.exists():
        maps = pq.read_table(maps_path, columns=["uid", "n_features"])
        map_uids = maps.column("uid").to_pylist()
        n_features = [-1 if v is None else v for v in maps.column("n_features").to_pylist()]
    out: dict[str, list] = {name: [] for name in INDEX_SCHEMA.names}
    tracks = _open(tracks_path, TRACK_SCHEMA)
    try:
        if map_uids is not None and len(map_uids) != tracks.metadata.num_rows:
            raise ValueError(f"{maps_path} is not row-aligned with {tracks_path}: "
                             f"{len(map_uids)} rows against {tracks.metadata.num_rows}")
        row = 0
        for g in range(tracks.metadata.num_row_groups):
            cols = _columns(tracks.read_row_group(g, columns=_INDEX_READ))
            for r, uid in enumerate(cols["uid"]):
                n, t, sdc = cols["n_tracks"][r], cols["n_steps"][r], cols["sdc_track_index"][r]
                if map_uids is not None and map_uids[row] != uid:
                    raise ValueError(f"{maps_path} is not row-aligned with {tracks_path} at row {row}")
                if sdc >= 0:
                    one = slice(sdc * t, (sdc + 1) * t)           # the SDC's block in the [N * T] cells
                    valid, vx, vy = (_cell(cols, name, r, n * t)[one] for name in ("valid", "vx", "vy"))
                    run, mean = sdc_speed_summary(valid != 0, vx, vy)
                else:
                    run, mean = 0, float("nan")
                is_vehicle = _cell(cols, "object_type", r, n) == TYPE_VEHICLE
                out["uid"].append(uid)
                out["scenario_id"].append(cols["scenario_id"][r])
                out["part"].append(part)
                out["row"].append(row)
                out["n_tracks"].append(n)
                out["n_steps"].append(t)
                out["n_features"].append(n_features[row] if n_features is not None else -1)
                out["sdc_track_index"].append(sdc)
                out["flags"].append(cols["flags"][r])
                out["n_vehicles"].append(int(np.count_nonzero(is_vehicle)))
                out["sdc_max_run_ge5"].append(run)
                out["sdc_mean_speed"].append(mean)
                row += 1
    finally:
        tracks.close()
    return pa.table({name: pa.array(out[name], INDEX_SCHEMA.field(name).type) for name in INDEX_SCHEMA.names},
                    schema=INDEX_SCHEMA)


def build_index(split: str, root: Path | None = None) -> pa.Table:
    """Scan every part of `split` and return the index table (schema INDEX_SCHEMA), sorted by (part, row).

    Columns: uid, scenario_id, part, row (position inside the part file), n_tracks, n_steps,
    n_features (-1 when the scenario is stored without a map), sdc_track_index (an INDEX, -1 if absent),
    flags, n_vehicles (tracks of type vehicle, the SDC included, valid or not), sdc_max_run_ge5 (frames)
    and sdc_mean_speed (m/s), see sdc_speed_summary; the last two are 0 and NaN without an SDC.
    Raises FileNotFoundError when the split has no part, ValueError when a maps file does not belong to
    its tracks file or a uid occurs twice.
    """
    parts = list_parts(split, root)
    if not parts:
        raise FileNotFoundError(f"no part files under {_root(root) / split / 'tracks'}")
    index = pa.concat_tables([_index_part(split, part, root) for part in parts]).combine_chunks()
    if pc.count_distinct(index.column("uid")).as_py() != index.num_rows:
        raise ValueError(f"duplicate uids across the parts of {split}")
    return index


def write_index(split: str, root: Path | None = None) -> Path:
    """Build the index of `split` and write it atomically to `<root>/index/<split>.parquet`."""
    path = index_path(split, root)
    paths.assert_not_in_repo(path)
    table = build_index(split, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(table, tmp, compression="zstd", compression_level=ZSTD_LEVEL)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_index(split: str, root: Path | None = None) -> pa.Table:
    """The index written by write_index (schema INDEX_SCHEMA)."""
    table = pq.read_table(index_path(split, root))
    if not table.schema.equals(INDEX_SCHEMA):
        raise ValueError(f"{index_path(split, root)} does not have the expected schema")
    return table


def load_scenario(uid: int, root: Path | None = None, with_map: bool = True,
                  index: pa.Table | None = None) -> ScenarioArrays:
    """Load one scenario by its key, reading only the row group that holds it.

    index: the table of read_index for the scenario's split; read from disk when None (pass it when
    loading many scenarios). Raises KeyError if the uid is not in the index and ValueError if the index
    is stale (the row it points to holds another uid).
    """
    uid = int(uid)
    split = split_uid(uid)[0]
    if index is None:
        index = read_index(split, root)
    pos = pc.index(index.column("uid"), pa.scalar(uid, pa.uint32())).as_py()
    if pos < 0:
        raise KeyError(f"uid {uid} is not in the index of {split}")
    part, row = index.column("part")[pos].as_py(), index.column("row")[pos].as_py()
    tracks_path, maps_path = part_path(split, part, "tracks", root), part_path(split, part, "maps", root)

    def row_group(path: Path, schema: pa.Schema) -> tuple[dict, int]:
        pf = _open(path, schema)
        try:
            g, r = _locate(pf, row, path)
            return _columns(pf.read_row_group(g)), r
        finally:
            pf.close()

    cols, r = row_group(tracks_path, TRACK_SCHEMA)
    if cols["uid"][r] != uid:
        raise ValueError(f"stale index: row {row} of {tracks_path} holds uid {cols['uid'][r]}, not {uid}")
    map_cols, map_r = row_group(maps_path, MAP_SCHEMA) if with_map and maps_path.exists() else (None, 0)
    return _scenario_from_row(cols, r, split, map_cols, map_r)
