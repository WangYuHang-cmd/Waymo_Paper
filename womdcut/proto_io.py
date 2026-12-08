"""Scenario proto -> ScenarioArrays. `womdcut/scenario.py` is the contract; read it first.

Conventions fixed here (in addition to the contract)
- Frame: the scenario's global frame, metres. `origin` is the floor (integer metres, float64) of the first
  valid SDC centre; if the SDC has no valid state it is the floor of the first valid state of the lowest
  track index that has one; `[0, 0, 0]` if no state is valid at all. Track positions, map points and
  signal stop points are stored as float32 `raw - origin`, so `origin + stored` reproduces the raw
  float64 value to about 6e-5 m within 2 km of the origin.
- Index versus id: `sdc_track_index` and `ttp_index` are INDICES into the track arrays;
  `objects_of_interest` and `object_id` are object IDS (Track.id). In the map, `nb_lane`, `lb_lane` and
  `ss_feat` are feature INDICES; every `*_feat_id`, `*_ids` and `sig_lane` is a MapFeature.id.
- `sdc_track_index` is -1 when the proto has no value or the value is not a valid index (the raw value
  is then kept in `extra["sdc_track_index_raw"]`), so a non-negative value can always be used to index.
- Fingerprints are computed from the raw proto values: float64 (x, y) of the SDC and float32 box sizes.
- `compressed_frame_laser_data` and `frame_camera_tokens` are never read.

Speed: all per-state and per-point work runs in C (attrgetter -> chain -> np.fromiter); Python loops are
per track and per map feature only.
"""
from __future__ import annotations

from itertools import chain
from operator import attrgetter

import numpy as np
from google.protobuf import unknown_fields
from waymo_open_dataset.protos import map_pb2, scenario_pb2

from womdcut import fphash
from womdcut.scenario import (
    FLAG_LEN_MISMATCH,
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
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
    TS_STEP,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    timestamp_flags,
    wrap_angle,
)

DT = TS_STEP    # s, nominal sampling interval (timestamps are synthesised on this grid when none are stored)

# Columns of the raw state table, in this order (ObjectState fields; `valid` becomes 1.0 / 0.0).
_STATE_GET = attrgetter("center_x", "center_y", "center_z", "length", "width", "height", "heading",
                        "velocity_x", "velocity_y", "valid")
_N_STATE = 10
_POINT_GET = attrgetter("x", "y", "z")
_NEIGHBOR_GET = attrgetter("feature_id", "self_start_index", "self_end_index", "neighbor_start_index",
                           "neighbor_end_index")
_SEGMENT_GET = attrgetter("lane_start_index", "lane_end_index", "boundary_feature_id", "boundary_type")
_SIGNAL_GET = attrgetter("lane", "state")
_STOP_XY_GET = attrgetter("stop_point.x", "stop_point.y")

# MapFeature.feature_data member -> (KIND_*, name of its point list). A feature whose oneof is not set
# (a feature type unknown to the compiled schema) is kept with kind 0 and no points.
_POLY_FEATURES = {
    "road_line": (KIND_ROAD_LINE, "polyline"),
    "road_edge": (KIND_ROAD_EDGE, "polyline"),
    "crosswalk": (KIND_CROSSWALK, "polygon"),
    "speed_bump": (KIND_SPEED_BUMP, "polygon"),
    "driveway": (KIND_DRIVEWAY, "polygon"),
}
_NAN_POINT = map_pb2.MapPoint(x=float("nan"), y=float("nan"), z=float("nan"))

# float32 neighbours of pi: float32(pi) is slightly LARGER than pi, the value below it slightly smaller.
_PI32 = np.float32(np.pi)
_PI32_BELOW = np.nextafter(_PI32, np.float32(0.0))


def _has_unknown(msg) -> bool:
    return len(unknown_fields.UnknownFieldSet(msg)) > 0


def _features_have_unknown(features) -> bool:
    """Unknown fields on a MapFeature or on its feature_data sub-message (not on points or segments)."""
    for f in features:
        if _has_unknown(f):
            return True
        which = f.WhichOneof("feature_data")
        if which is not None and _has_unknown(getattr(f, which)):
            return True
    return False


def _raw_states(tracks, n_steps: int | None) -> tuple[np.ndarray, int, np.ndarray]:
    """Raw state table float64 [N, T, 10] (columns as in _STATE_GET) and the per-track state counts.

    T is `n_steps`, or the largest state count when `n_steps` is None. Tracks with more states are
    truncated, tracks with fewer are padded with all-zero rows (valid = 0).
    """
    n = len(tracks)
    counts = np.fromiter((len(t.states) for t in tracks), dtype=np.int64, count=n)
    total = int(counts.sum())
    flat = np.fromiter(
        chain.from_iterable(map(_STATE_GET, chain.from_iterable(t.states for t in tracks))),
        dtype=np.float64, count=total * _N_STATE,
    ).reshape(total, _N_STATE)
    if n_steps is None:
        n_steps = int(counts.max()) if n else 0
    if bool((counts == n_steps).all()):
        return flat.reshape(n, n_steps, _N_STATE), n_steps, counts
    raw = np.zeros((n, n_steps, _N_STATE), dtype=np.float64)
    starts = np.cumsum(counts) - counts
    for i in range(n):
        k = min(int(counts[i]), n_steps)
        raw[i, :k] = flat[starts[i]:starts[i] + k]
    return raw, n_steps, counts


def _wrap_heading32(heading: np.ndarray) -> np.ndarray:
    """Radians (float64, any range) -> float32 in [-pi, pi), also when the float32 is read back as float64.

    Values already inside the range are returned bit-exactly (the raw heading is a float32); only the
    others go through wrap_angle. NaN stays NaN.
    """
    outside = ~((heading >= -np.pi) & (heading < np.pi))
    with np.errstate(invalid="ignore"):          # an infinite raw heading becomes NaN without a warning
        h = np.where(outside, wrap_angle(heading), heading).astype(np.float32)
    # Rounding a wrapped value to float32 can land on +-float32(pi), which lies just outside [-pi, pi);
    # both are the same direction as the float32 next to pi on the other side, to float32 resolution.
    h[h >= _PI32] = -_PI32_BELOW
    h[h <= -_PI32] = _PI32_BELOW
    return h


def _origin(raw: np.ndarray, valid: np.ndarray, sdc: int) -> np.ndarray:
    """float64 [3], integer-valued: floor of the reference position described in the module docstring."""
    usable = valid & np.isfinite(raw[..., :3]).all(axis=-1)
    if sdc >= 0 and usable[sdc].any():
        i, t = sdc, int(np.argmax(usable[sdc]))
    elif usable.any():
        i = int(np.argmax(usable.any(axis=1)))
        t = int(np.argmax(usable[i]))
    else:
        return np.zeros(3, dtype=np.float64)
    return np.floor(raw[i, t, :3])


def _ptr(counts: list[int]) -> np.ndarray:
    """CSR row pointer int32 [len(counts) + 1]."""
    ptr = np.zeros(len(counts) + 1, dtype=np.int32)
    ptr[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    return ptr


def _int_table(flat: list[int], n_col: int) -> np.ndarray:
    return np.array(flat, dtype=np.int64).reshape(-1, n_col)


def _parse_map(sc, origin: np.ndarray) -> MapArrays:
    """All map features and traffic-signal states of `sc`; coordinates relative to `origin` (float32).

    Row order: features as in the proto. Neighbour rows (nb_*) and boundary rows (lb_*) are ordered by
    lane feature index, left side before right side, then proto order. Polyline indices are the
    ORIGINAL ones because polylines are stored unchanged.
    """
    features = sc.map_features
    n_feat = len(features)
    feat_id = np.fromiter((f.id for f in features), dtype=np.int64, count=n_feat)
    kind = np.zeros(n_feat, dtype=np.uint8)
    subtype = np.zeros(n_feat, dtype=np.uint8)
    speed_limit = np.full(n_feat, np.nan, dtype=np.float32)
    interpolating = np.zeros(n_feat, dtype=np.bool_)
    point_lists: list = []                       # per feature: a sequence of MapPoint
    entry_n = [0] * n_feat
    exit_n = [0] * n_feat
    entry_ids: list[int] = []
    exit_ids: list[int] = []
    nb_lane: list[int] = []
    nb_side: list[int] = []
    nb_flat: list[int] = []                      # 5 per neighbour, see _NEIGHBOR_GET
    nb_bnd_n: list[int] = []
    nbb_flat: list[int] = []                     # 4 per segment, see _SEGMENT_GET
    lb_lane: list[int] = []
    lb_side: list[int] = []
    lb_flat: list[int] = []                      # 4 per segment
    ss_feat: list[int] = []
    ss_lane_n: list[int] = []
    ss_lane_ids: list[int] = []

    for i, f in enumerate(features):
        which = f.WhichOneof("feature_data")
        if which == "lane":
            lane = f.lane
            kind[i] = KIND_LANE
            subtype[i] = lane.type
            if lane.HasField("speed_limit_mph"):
                speed_limit[i] = lane.speed_limit_mph
            interpolating[i] = lane.interpolating
            point_lists.append(lane.polyline)
            entry_n[i] = len(lane.entry_lanes)
            entry_ids.extend(lane.entry_lanes)
            exit_n[i] = len(lane.exit_lanes)
            exit_ids.extend(lane.exit_lanes)
            for side, neighbors in ((SIDE_LEFT, lane.left_neighbors), (SIDE_RIGHT, lane.right_neighbors)):
                for nb in neighbors:
                    nb_lane.append(i)
                    nb_side.append(side)
                    nb_flat.extend(_NEIGHBOR_GET(nb))
                    segments = nb.boundaries
                    nb_bnd_n.append(len(segments))
                    nbb_flat.extend(chain.from_iterable(map(_SEGMENT_GET, segments)))
            for side, segments in ((SIDE_LEFT, lane.left_boundaries), (SIDE_RIGHT, lane.right_boundaries)):
                n_seg = len(segments)
                if n_seg:
                    lb_lane.extend([i] * n_seg)
                    lb_side.extend([side] * n_seg)
                    lb_flat.extend(chain.from_iterable(map(_SEGMENT_GET, segments)))
        elif which == "stop_sign":
            sign = f.stop_sign
            kind[i] = KIND_STOP_SIGN
            point_lists.append((sign.position if sign.HasField("position") else _NAN_POINT,))
            ss_feat.append(i)
            ss_lane_n.append(len(sign.lane))
            ss_lane_ids.extend(sign.lane)
        elif which is not None:
            kind[i], point_field = _POLY_FEATURES[which]
            sub = getattr(f, which)
            if which in ("road_line", "road_edge"):
                subtype[i] = sub.type
            point_lists.append(getattr(sub, point_field))
        else:
            point_lists.append(())

    n_pts = np.fromiter(map(len, point_lists), dtype=np.int64, count=n_feat)
    n_points = int(n_pts.sum())
    points = np.fromiter(
        chain.from_iterable(map(_POINT_GET, chain.from_iterable(point_lists))),
        dtype=np.float64, count=3 * n_points,
    ).reshape(n_points, 3)

    nb = _int_table(nb_flat, 5)
    nbb = _int_table(nbb_flat, 4)
    lb = _int_table(lb_flat, 4)

    # traffic signals: one row per (dynamic map state index, lane state)
    dyn = sc.dynamic_map_states
    if len(dyn) > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"{len(dyn)} dynamic map states do not fit the uint16 time index")
    sig_n = np.fromiter((len(d.lane_states) for d in dyn), dtype=np.intp, count=len(dyn))
    lane_states = list(chain.from_iterable(d.lane_states for d in dyn))
    n_sig = len(lane_states)
    sig = np.fromiter(chain.from_iterable(map(_SIGNAL_GET, lane_states)), dtype=np.int64,
                      count=2 * n_sig).reshape(n_sig, 2)
    has_stop = np.fromiter((s.HasField("stop_point") for s in lane_states), dtype=np.bool_, count=n_sig)
    stop_xy = np.fromiter(chain.from_iterable(map(_STOP_XY_GET, lane_states)), dtype=np.float64,
                          count=2 * n_sig).reshape(n_sig, 2) - origin[:2]
    stop_xy[~has_stop] = np.nan

    return MapArrays(
        feat_id=feat_id,
        kind=kind,
        subtype=subtype,
        speed_limit_mph=speed_limit,
        interpolating=interpolating,
        pt_start=(np.cumsum(n_pts) - n_pts).astype(np.int32),
        n_pts=n_pts.astype(np.int32),
        points=(points - origin).astype(np.float32),
        entry_ptr=_ptr(entry_n),
        entry_ids=np.array(entry_ids, dtype=np.int64),
        exit_ptr=_ptr(exit_n),
        exit_ids=np.array(exit_ids, dtype=np.int64),
        nb_lane=np.array(nb_lane, dtype=np.int32),
        nb_side=np.array(nb_side, dtype=np.uint8),
        nb_feat_id=nb[:, 0].copy(),
        nb_self_start=nb[:, 1].astype(np.int32),
        nb_self_end=nb[:, 2].astype(np.int32),
        nb_nbr_start=nb[:, 3].astype(np.int32),
        nb_nbr_end=nb[:, 4].astype(np.int32),
        nb_bnd_ptr=_ptr(nb_bnd_n),
        nbb_start=nbb[:, 0].astype(np.int32),
        nbb_end=nbb[:, 1].astype(np.int32),
        nbb_feat_id=nbb[:, 2].copy(),
        nbb_type=nbb[:, 3].astype(np.uint8),
        lb_lane=np.array(lb_lane, dtype=np.int32),
        lb_side=np.array(lb_side, dtype=np.uint8),
        lb_start=lb[:, 0].astype(np.int32),
        lb_end=lb[:, 1].astype(np.int32),
        lb_feat_id=lb[:, 2].copy(),
        lb_type=lb[:, 3].astype(np.uint8),
        ss_feat=np.array(ss_feat, dtype=np.int32),
        ss_lane_ptr=_ptr(ss_lane_n),
        ss_lane_ids=np.array(ss_lane_ids, dtype=np.int64),
        sig_t=np.repeat(np.arange(len(dyn), dtype=np.uint16), sig_n),
        sig_lane=sig[:, 0].copy(),
        sig_state=sig[:, 1].astype(np.uint8),
        sig_stop_xy=stop_xy.astype(np.float32),
    )


def parse_scenario(data: bytes | scenario_pb2.Scenario, split: str, shard: int, rec: int,
                   with_map: bool = True) -> ScenarioArrays:
    """Convert one WOMD Scenario (serialised bytes or a parsed message) into ScenarioArrays.

    split, shard, rec: location of the record in the raw data; they define `uid` (see make_uid).
    with_map: False skips the map features and the traffic-signal states (`map` is None); the track
        arrays, `origin` and `flags` are identical either way.

    Track arrays are [N, T] with T = len(timestamps_seconds). A track with a different number of states
    is truncated or padded with invalid states and FLAG_LEN_MISMATCH is set (on real data the timestamps are
    then the incomplete side, so truncation misaligns states and times: such scenarios must be excluded).
    FLAG_TS_IRREGULAR and FLAG_TS_DROPPED come from womdcut.scenario.timestamp_flags. Without any timestamps,
    T is the largest state count, timestamps are 0.1 * t and FLAG_TS_IRREGULAR is set. Invalid states are NaN
    in xyz, size, heading and vel. Units: metres, seconds, radians (heading wrapped to [-pi, pi)), m/s;
    `speed_limit_mph` stays in miles per hour as in the proto (NaN when the lane has no value).

    FLAG_UNKNOWN_FIELDS is set when the Scenario message, a Track, a MapFeature or the feature_data
    sub-message of a MapFeature carries unknown fields (object states and map points are not inspected).
    In these proto2 messages an enum value unknown to the compiled schema is such an unknown field.

    `extra` (not persisted) holds diagnostics: `n_states_min` / `n_states_max` when FLAG_LEN_MISMATCH is
    set, `sdc_track_index_raw` when the proto's value is not a valid index.
    """
    uid = int(make_uid(split, shard, rec))
    if isinstance(data, scenario_pb2.Scenario):
        sc = data
    else:
        sc = scenario_pb2.Scenario()
        sc.ParseFromString(data)

    flags = 0
    extra: dict = {}
    tracks = sc.tracks
    n = len(tracks)

    n_ts = len(sc.timestamps_seconds)
    raw, n_steps, counts = _raw_states(tracks, n_ts if n_ts else None)
    if n_ts:
        timestamps = np.fromiter(sc.timestamps_seconds, dtype=np.float64, count=n_ts)
        flags |= timestamp_flags(timestamps)
    else:
        timestamps = DT * np.arange(n_steps, dtype=np.float64)
        flags |= FLAG_TS_IRREGULAR
    if not bool((counts == n_steps).all()):
        flags |= FLAG_LEN_MISMATCH
        extra["n_states_min"] = int(counts.min())
        extra["n_states_max"] = int(counts.max())

    object_id = np.fromiter((t.id for t in tracks), dtype=np.int32, count=n)
    object_type = np.fromiter((t.object_type for t in tracks), dtype=np.uint8, count=n)
    valid = raw[..., 9] != 0.0

    sdc = -1
    if sc.HasField("sdc_track_index"):
        if 0 <= sc.sdc_track_index < n:
            sdc = sc.sdc_track_index
        else:
            extra["sdc_track_index_raw"] = sc.sdc_track_index
    if sdc < 0 or object_type[sdc] != TYPE_VEHICLE:
        flags |= FLAG_SDC_INVALID
    if sdc >= 0 and not bool(valid[sdc].all()):
        flags |= FLAG_SDC_GAPS

    if _has_unknown(sc) or any(map(_has_unknown, tracks)) or _features_have_unknown(sc.map_features):
        flags |= FLAG_UNKNOWN_FIELDS

    # fingerprints from the raw values, before masking and before any float32 conversion of positions
    # (proto `float` fields are float32, so widening to float64 and back is exact)
    size = raw[..., 3:6].astype(np.float32)
    if sdc >= 0:
        fp_sdc = fphash.fp_sdc_series(raw[sdc, :, 0], raw[sdc, :, 1], valid[sdc])
    else:
        fp_sdc = np.zeros(n_steps, dtype=np.uint64)
    fp_dims = fphash.fp_dims_series(size, valid, object_type == TYPE_VEHICLE)

    origin = _origin(raw, valid, sdc)
    invalid = ~valid
    raw[invalid, :9] = np.nan
    size[invalid] = np.nan

    return ScenarioArrays(
        uid=uid,
        scenario_id=sc.scenario_id,
        split=split,
        shard=int(shard),
        rec=int(rec),
        timestamps=timestamps,
        current_time_index=sc.current_time_index if sc.HasField("current_time_index") else -1,
        sdc_track_index=sdc,
        objects_of_interest=np.fromiter(sc.objects_of_interest, dtype=np.int32, count=len(sc.objects_of_interest)),
        ttp_index=np.fromiter((p.track_index for p in sc.tracks_to_predict), dtype=np.int32,
                              count=len(sc.tracks_to_predict)),
        ttp_difficulty=np.fromiter((p.difficulty for p in sc.tracks_to_predict), dtype=np.int32,
                                   count=len(sc.tracks_to_predict)),
        origin=origin,
        object_id=object_id,
        object_type=object_type,
        valid=valid,
        xyz=(raw[..., 0:3] - origin).astype(np.float32),
        size=size,
        heading=_wrap_heading32(raw[..., 6]),
        vel=raw[..., 7:9].astype(np.float32),
        fp_sdc=fp_sdc,
        fp_dims=fp_dims,
        flags=flags,
        map=_parse_map(sc, origin) if with_map else None,
        extra=extra,
    )
