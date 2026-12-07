"""Hand-built tiny Scenario protos for the proto_io and store tests.

Independent of womdcut.synth and womdcut.tfrecord. Coordinates are metres in a made-up global frame
whose magnitude (thousands of metres) resembles WOMD, so the origin handling is exercised.
Track ids start at 100 and map feature ids at 10, so an id can never be mistaken for an index.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from waymo_open_dataset.protos import scenario_pb2

X0, Y0, Z0 = 8123.456, -4321.987, 12.3    # global position of track 0 at t = 0
LANE_W = 3.7

LANE_ID0 = 10          # lane k has feature id LANE_ID0 + k
ROAD_LINE_ID, ROAD_EDGE_ID, STOP_SIGN_ID, CROSSWALK_ID, SPEED_BUMP_ID, DRIVEWAY_ID = 50, 60, 70, 80, 81, 82

STATE_FLOAT_FIELDS = ("length", "width", "height", "heading", "vx", "vy")


def track_arrays(n_tracks: int, n_steps: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Raw per-state values exactly as they are written into the proto.

    x, y, z: float64 [N, T]; length, width, height, heading, vx, vy: float32 [N, T]; valid: bool [N, T]
    (all True); ids: int32 [N] (100, 101, ...); types: uint8 [N] (vehicles, except track 2 = pedestrian
    and track 3 = cyclist when present). Track i drives along +x in a lane 3.7 m to the left of track i-1.
    """
    rng = np.random.default_rng(seed)
    t = 0.1 * np.arange(n_steps)
    speed = rng.uniform(6.0, 20.0, size=(n_tracks, 1))
    shape = (n_tracks, n_steps)
    types = np.ones(n_tracks, dtype=np.uint8)
    types[2:3] = 2
    types[3:4] = 3
    return {
        "ids": (100 + np.arange(n_tracks)).astype(np.int32),
        "types": types,
        "x": X0 + speed * t[None, :] + rng.normal(0.0, 0.01, shape),
        "y": Y0 + LANE_W * np.arange(n_tracks)[:, None] + rng.normal(0.0, 0.01, shape),
        "z": Z0 + rng.normal(0.0, 0.01, shape),
        "length": rng.uniform(4.0, 5.5, (n_tracks, 1)).astype(np.float32) + np.zeros(shape, np.float32),
        "width": rng.uniform(1.8, 2.2, (n_tracks, 1)).astype(np.float32) + np.zeros(shape, np.float32),
        "height": rng.uniform(1.4, 1.9, (n_tracks, 1)).astype(np.float32) + np.zeros(shape, np.float32),
        "heading": rng.normal(0.0, 0.02, shape).astype(np.float32),
        "vx": (speed + rng.normal(0.0, 0.05, shape)).astype(np.float32),
        "vy": rng.normal(0.0, 0.05, shape).astype(np.float32),
        "valid": np.ones(shape, dtype=bool),
    }


def invalidate(arr: dict[str, np.ndarray], track: int, steps) -> None:
    """Mark states invalid and fill them with WOMD-like garbage (-1) that must not survive parsing."""
    arr["valid"][track, steps] = False
    for name in ("x", "y", "z", *STATE_FLOAT_FIELDS):
        arr[name][track, steps] = -1.0


def window(arr: dict[str, np.ndarray], start: int, stop: int) -> dict[str, np.ndarray]:
    """Time steps start..stop-1 of every track (per-track arrays are kept)."""
    return {k: (v if v.ndim == 1 else v[:, start:stop].copy()) for k, v in arr.items()}


def build_scenario(arr: dict[str, np.ndarray], *, scenario_id: str = "mini", timestamps="auto",
                   current_time_index: int | None = 10, sdc_index: int | None = 0, objects_of_interest=(),
                   tracks_to_predict=(), n_states: dict[int, int] | None = None) -> scenario_pb2.Scenario:
    """Scenario proto holding the tracks of `arr` (see track_arrays).

    timestamps: "auto" = 0.1 * t, None = leave the field empty, or an explicit sequence of seconds.
    sdc_index / current_time_index: None leaves the field unset.
    objects_of_interest: object IDS. tracks_to_predict: (track INDEX, difficulty) pairs.
    n_states: {track index: number of states to write}; shorter tracks drop their last states, longer
        ones get extra invalid states appended. Tracks not listed get T states.
    """
    n_tracks, n_steps = arr["valid"].shape
    sc = scenario_pb2.Scenario()
    sc.scenario_id = scenario_id
    if isinstance(timestamps, str):
        sc.timestamps_seconds.extend((0.1 * np.arange(n_steps)).tolist())
    elif timestamps is not None:
        sc.timestamps_seconds.extend(float(v) for v in timestamps)
    if current_time_index is not None:
        sc.current_time_index = current_time_index
    if sdc_index is not None:
        sc.sdc_track_index = sdc_index
    sc.objects_of_interest.extend(int(v) for v in objects_of_interest)
    for index, difficulty in tracks_to_predict:
        sc.tracks_to_predict.add(track_index=index, difficulty=difficulty)
    cols = [arr[k].tolist() for k in ("x", "y", "z", "length", "width", "height", "heading", "vx", "vy", "valid")]
    for i in range(n_tracks):
        track = sc.tracks.add(id=int(arr["ids"][i]), object_type=int(arr["types"][i]))
        k = n_steps if n_states is None else n_states.get(i, n_steps)
        x, y, z, length, width, height, heading, vx, vy, valid = (c[i] for c in cols)
        for t in range(min(k, n_steps)):
            track.states.add(center_x=x[t], center_y=y[t], center_z=z[t], length=length[t], width=width[t],
                             height=height[t], heading=heading[t], velocity_x=vx[t], velocity_y=vy[t],
                             valid=valid[t])
        for _ in range(n_steps, k):
            track.states.add(valid=False)
    return sc


def _line(feature_points, x_start: float, y: float, n_pts: int, step: float = 0.5) -> None:
    for j in range(n_pts):
        feature_points.add(x=x_start + step * j, y=y, z=Z0 - 0.2)


def add_map(sc: scenario_pb2.Scenario, n_lanes: int = 3, n_pts: int = 20, neighbors: bool = True) -> None:
    """Append a small map with every feature kind (lanes first, then one feature of each other kind).

    Lane k (feature id 10 + k) runs along +x at y = Y0 + 3.7 k with `n_pts` points 0.5 m apart. Lane 1
    has no speed limit and the last lane is `interpolating`. With `neighbors`, lane k has lane k+1 as
    left neighbour (one or two boundary segments) and lane k-1 as right neighbour (no boundary
    segment), plus left/right boundary segments that reference the road line and the road edge.
    """
    for k in range(n_lanes):
        f = sc.map_features.add(id=LANE_ID0 + k)
        lane = f.lane
        lane.type = 2 if k % 2 == 0 else 1
        if k != 1:
            lane.speed_limit_mph = 25.0 + 10.0 * k
        lane.interpolating = k == n_lanes - 1
        _line(lane.polyline, X0 - 3.0, Y0 + LANE_W * k, n_pts)
        lane.entry_lanes.extend([1000 + k] * (k % 3))
        lane.exit_lanes.extend([2000 + k, 3000 + k][: (k + 1) % 3])
        if not neighbors:
            continue
        if k + 1 < n_lanes:
            nb = lane.left_neighbors.add(feature_id=LANE_ID0 + k + 1, self_start_index=1, self_end_index=n_pts - 2,
                                         neighbor_start_index=2, neighbor_end_index=n_pts - 1)
            nb.boundaries.add(lane_start_index=1, lane_end_index=n_pts // 2, boundary_feature_id=ROAD_LINE_ID,
                              boundary_type=1)
            if k == 0:
                nb.boundaries.add(lane_start_index=n_pts // 2, lane_end_index=n_pts - 2,
                                  boundary_feature_id=ROAD_LINE_ID + 1, boundary_type=2)
        if k > 0:
            lane.right_neighbors.add(feature_id=LANE_ID0 + k - 1, self_start_index=0, self_end_index=n_pts - 1,
                                     neighbor_start_index=0, neighbor_end_index=n_pts - 1)
        lane.left_boundaries.add(lane_start_index=0, lane_end_index=n_pts - 1, boundary_feature_id=ROAD_LINE_ID,
                                 boundary_type=1)
        if k == 0:
            lane.right_boundaries.add(lane_start_index=0, lane_end_index=n_pts // 2,
                                      boundary_feature_id=ROAD_EDGE_ID, boundary_type=0)
            lane.right_boundaries.add(lane_start_index=n_pts // 2, lane_end_index=n_pts - 1,
                                      boundary_feature_id=ROAD_EDGE_ID, boundary_type=6)
    f = sc.map_features.add(id=ROAD_LINE_ID)
    f.road_line.type = 1
    _line(f.road_line.polyline, X0 - 3.0, Y0 + LANE_W / 2, n_pts + 3)
    f = sc.map_features.add(id=ROAD_EDGE_ID)
    f.road_edge.type = 2
    _line(f.road_edge.polyline, X0 - 3.0, Y0 - LANE_W / 2, n_pts - 1)
    f = sc.map_features.add(id=STOP_SIGN_ID)
    f.stop_sign.lane.extend([LANE_ID0, LANE_ID0 + 1])
    f.stop_sign.position.x, f.stop_sign.position.y, f.stop_sign.position.z = X0 + 40.25, Y0 - 3.5, Z0 + 2.0
    for feature_id, name, n_corner in ((CROSSWALK_ID, "crosswalk", 4), (SPEED_BUMP_ID, "speed_bump", 5),
                                       (DRIVEWAY_ID, "driveway", 3)):
        f = sc.map_features.add(id=feature_id)
        polygon = getattr(f, name).polygon
        for j in range(n_corner):
            a = 2.0 * np.pi * j / n_corner
            polygon.add(x=X0 + 30.0 + 2.0 * np.cos(a), y=Y0 + 2.0 * np.sin(a), z=Z0 - 0.2)


def add_signals(sc: scenario_pb2.Scenario, n_steps: int) -> None:
    """One DynamicMapState per step. Step t holds t % 3 lane states; the first of them has a stop point."""
    for t in range(n_steps):
        d = sc.dynamic_map_states.add()
        for j in range(t % 3):
            state = d.lane_states.add(lane=LANE_ID0 + j, state=1 + (t + j) % 8)
            if j == 0:
                state.stop_point.x, state.stop_point.y, state.stop_point.z = X0 + 25.5 + 0.001 * t, Y0 + 0.25, Z0


def tiny_scenario(n_tracks: int = 4, n_steps: int = 91, seed: int = 0, *, with_map: bool = True,
                  **kwargs) -> scenario_pb2.Scenario:
    """A complete small scenario: tracks (track 1 has a gap at steps 3..5), map and signals."""
    arr = track_arrays(n_tracks, n_steps, seed)
    if n_tracks > 1 and n_steps > 6:
        invalidate(arr, 1, slice(3, 6))
    kwargs.setdefault("current_time_index", min(10, n_steps - 1))
    kwargs.setdefault("objects_of_interest", [int(v) for v in arr["ids"][:2]])
    kwargs.setdefault("tracks_to_predict", [(i, 1 + i % 2) for i in range(min(n_tracks, 3))])
    sc = build_scenario(arr, **kwargs)
    if with_map:
        add_map(sc)
        add_signals(sc, n_steps)
    return sc


def big_scenario(n_tracks: int = 150, n_steps: int = 199, n_lanes: int = 400, n_pts: int = 200,
                 seed: int = 0) -> scenario_pb2.Scenario:
    """Benchmark-sized scenario: n_tracks x n_steps states and n_lanes lanes of n_pts points each."""
    arr = track_arrays(n_tracks, n_steps, seed)
    arr["valid"][:, ::7] = False
    arr["valid"][3] = True
    sc = build_scenario(arr, scenario_id="bench", sdc_index=3)
    rng = np.random.default_rng(seed + 1)
    pts = rng.normal(0.0, 100.0, size=(n_lanes, n_pts, 3)).tolist()
    for k in range(n_lanes):
        f = sc.map_features.add(id=LANE_ID0 + k)
        lane = f.lane
        lane.type = 2
        lane.speed_limit_mph = 35.0
        for px, py, pz in pts[k]:
            lane.polyline.add(x=X0 + px, y=Y0 + py, z=Z0 + 0.01 * pz)
        lane.entry_lanes.append(LANE_ID0 + (k - 1) % n_lanes)
        lane.exit_lanes.append(LANE_ID0 + (k + 1) % n_lanes)
        nb = lane.left_neighbors.add(feature_id=LANE_ID0 + (k + 2) % n_lanes, self_start_index=0,
                                     self_end_index=n_pts - 1, neighbor_start_index=0, neighbor_end_index=n_pts - 1)
        nb.boundaries.add(lane_start_index=0, lane_end_index=n_pts - 1, boundary_feature_id=5, boundary_type=1)
        lane.left_boundaries.add(lane_start_index=0, lane_end_index=n_pts - 1, boundary_feature_id=5, boundary_type=1)
    for _ in range(n_steps):
        d = sc.dynamic_map_states.add()
        for j in range(20):
            state = d.lane_states.add(lane=LANE_ID0 + j, state=4)
            if j % 2:
                state.stop_point.x, state.stop_point.y = X0 + j, Y0 - j
    return sc


def assert_arrays_identical(a: np.ndarray, b: np.ndarray, name: str) -> None:
    """Same type, dtype, shape and values (NaN equals NaN), and the same bits in C order."""
    assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), name
    assert a.dtype == b.dtype, f"{name}: dtype {a.dtype} != {b.dtype}"
    assert a.shape == b.shape, f"{name}: shape {a.shape} != {b.shape}"
    assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{name}: values differ"
    assert a.tobytes() == b.tobytes(), f"{name}: bit patterns differ (NaN payload or signed zero)"


def assert_scenarios_identical(a, b, check_extra: bool = False) -> None:
    """Field-by-field equality of two ScenarioArrays (and of their MapArrays); `extra` is not persisted."""
    for f in dataclasses.fields(a):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name == "map":
            assert (va is None) == (vb is None), "map presence differs"
            if va is not None:
                for g in dataclasses.fields(va):
                    assert_arrays_identical(getattr(va, g.name), getattr(vb, g.name), f"map.{g.name}")
        elif f.name == "extra":
            if check_extra:
                assert va == vb
        elif isinstance(va, np.ndarray):
            assert_arrays_identical(va, vb, f.name)
        else:
            assert type(va) is type(vb) and va == vb, f"{f.name}: {va!r} != {vb!r}"
