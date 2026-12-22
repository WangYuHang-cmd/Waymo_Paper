"""Tiny nuPlan files for the tests: a city GeoPackage and log databases with the layout of the v1.1 release, filled from a
synthetic road and vehicles (womdcut.synth) whose geometry and motion are known exactly.

Written without womdcut.nuplan: the GeoPackage header, the map projection, the quaternions and the shift from the box centre
to the rear axle are coded here a second time. Feature ids are large and unordered and lane_index starts at 1, as in the
release, so an id, an index and a position cannot be mistaken for each other.
"""
from __future__ import annotations

import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from womdcut import synth

CITY, EPSG = "us-nv-las-vegas-strip", 32611
ORIGIN = (664_430.25, 3_996_500.75, 620.0)        # start of the leftmost lane: UTM zone 11, on the Las Vegas Strip
T0_US = 1_623_710_177_850_704                     # time of the first lidar frame
AXLE = 1.461                                      # m, rear axle behind the box centre
EGO = {"length": 5.176, "width": 2.297, "height": 1.777}
LOG = "2021.06.14.18.33.41_veh-35_03901_04264"
CATEGORIES = ("vehicle", "bicycle", "pedestrian", "traffic_cone", "barrier", "czone_sign", "generic_object")


@dataclass
class LaneSpec:
    """One row of lanes_polygons with its baseline path xy [n, 2] in UTM metres."""

    fid: int
    group: int
    index: int                 # lane_index: 1 = leftmost
    xy: np.ndarray
    lane_type: int = 0
    speed_mps: float | None = 11.176


@dataclass
class ConnectorSpec:
    """One row of lane_connectors with its baseline path: it leaves exit_lane and leads into entry_lane."""

    fid: int
    exit_lane: int
    entry_lane: int
    group: int                 # lane_group_connector_fid
    xy: np.ndarray
    speed_mps: float | None = None
    turn: int = 0              # turn_type_fid: 0 straight, 1 left, 2 right
    stop_lines: str = ""       # traffic_light_stop_line_fids


@dataclass
class LogSpec:
    """What goes into one log database besides the vehicles."""

    name: str = LOG
    duration_s: float = 20.0
    frame_jitter_us: int = 0          # uniform jitter of the lidar times
    drop_frames: Sequence[int] = ()   # lidar frames left out
    pose_offset_us: int = 3_700       # ego_pose times run this much behind the lidar times
    drop_poses_s: tuple[float, float] | None = None     # no ego pose in this interval (seconds from the first frame)
    seed: int = 0
    token_order: Sequence[int] | None = None            # ranks of the vehicles' track tokens (default: random)
    extra: dict = field(default_factory=dict)


def line(curve: synth.Curve, s0: float, s1: float, spacing: float = 0.25) -> np.ndarray:
    """The curve from arc length s0 to s1 as a baseline path: points every `spacing` metres and the end point."""
    s = np.append(np.arange(s0, s1 - 1e-9, spacing), s1)
    x, y, _, _ = curve.eval(s)
    return np.stack([x, y], axis=-1)


def cut_road(road: synth.Road, a: float, b: float) -> tuple[list[LaneSpec], list[ConnectorSpec]]:
    """Every logical lane of a road of parallel lanes as lane [0, a], connector [a, b], lane [b, end]: two lane groups (fids
    900 and 901) joined by one lane-group connector (950). Lane k has the fids 710 - 10 k and 810 - 10 k, its connector
    510 - 10 k, so that ascending fids run from right to left."""
    lanes, conns = [], []
    for k, ln in enumerate(road.lanes):
        end = ln.curve.length
        lanes += [LaneSpec(710 - 10 * k, 900, k + 1, line(ln.curve, 0.0, a)),
                  LaneSpec(810 - 10 * k, 901, k + 1, line(ln.curve, b, end))]
        conns.append(ConnectorSpec(510 - 10 * k, 710 - 10 * k, 810 - 10 * k, 950, line(ln.curve, a, b)))
    return lanes, conns


def _blob(xy: np.ndarray, to_lonlat: Transformer, envelope: bool) -> bytes:
    """GeoPackage geometry blob of a line string: header (little endian, srs 4326), optional xy envelope, WKB."""
    lon, lat = to_lonlat.transform(xy[:, 0], xy[:, 1])
    head = struct.pack("<2sBBi", b"GP", 0, 0b11 if envelope else 0b01, 4326)
    if envelope:
        head += struct.pack("<4d", lon.min(), lon.max(), lat.min(), lat.max())
    return head + shapely.to_wkb(shapely.LineString(np.stack([lon, lat], axis=-1)))


def write_gpkg(path: Path, lanes: Sequence[LaneSpec], conns: Sequence[ConnectorSpec], epsg: int = EPSG) -> Path:
    """A GeoPackage with the layers womdcut.nuplan reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    to_lonlat = Transformer.from_crs(epsg, 4326, always_xy=True)
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE meta (fid INTEGER PRIMARY KEY, key TEXT, value TEXT);
        CREATE TABLE lanes_polygons (fid INTEGER PRIMARY KEY, geom BLOB, lane_group_fid INTEGER, lane_fid INTEGER,
            lane_index MEDIUMINT, road_type_fid INTEGER, lane_type_fid INTEGER, speed_limit_mps REAL);
        CREATE TABLE lane_connectors (fid INTEGER PRIMARY KEY, geom BLOB, exit_lane_group_fid INTEGER,
            exit_lane_fid INTEGER, entry_lane_group_fid INTEGER, lane_group_connector_fid INTEGER, entry_lane_fid INTEGER,
            intersection_fid INTEGER, turn_type_fid INTEGER, traffic_light_stop_line_fids TEXT, speed_limit_mps REAL);
        CREATE TABLE baseline_paths (fid INTEGER PRIMARY KEY, geom BLOB, path_type_fid INTEGER, lane_fid INTEGER,
            lane_connector_fid INTEGER);""")
    con.executemany("INSERT INTO meta (key, value) VALUES (?, ?)",
                    [("X-map_cli-version", "9.17.0"), ("geographicCoordSystem", "epsg:4326"),
                     ("projectedCoordSystem", f"epsg:{epsg}")])
    group = {ln.fid: ln.group for ln in lanes}
    con.executemany("INSERT INTO lanes_polygons VALUES (?, NULL, ?, ?, ?, 1, ?, ?)",
                    [(ln.fid, ln.group, ln.fid, ln.index, ln.lane_type, ln.speed_mps) for ln in lanes])
    con.executemany("INSERT INTO lane_connectors VALUES (?, NULL, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
                    [(c.fid, group.get(c.exit_lane), c.exit_lane, group.get(c.entry_lane), c.group, c.entry_lane, c.turn,
                      c.stop_lines, c.speed_mps) for c in conns])
    paths = [(ln.xy, ln.fid, None) for ln in lanes] + [(c.xy, None, c.fid) for c in conns]
    con.executemany("INSERT INTO baseline_paths (geom, path_type_fid, lane_fid, lane_connector_fid) VALUES (?, 0, ?, ?)",
                    [(_blob(xy, to_lonlat, envelope=bool(i % 2)), lane, conn) for i, (xy, lane, conn) in enumerate(paths)])
    con.commit()
    con.close()
    return path


def frame_times(spec: LogSpec) -> np.ndarray:
    """Lidar times (us): 20 Hz over duration_s, jittered, without the dropped frames."""
    n = round(spec.duration_s * 20)
    jitter = np.random.default_rng(spec.seed).integers(-spec.frame_jitter_us, spec.frame_jitter_us + 1, n)
    jitter[0] = 0
    return np.delete(T0_US + 50_000 * np.arange(n) + jitter, list(spec.drop_frames))


def write_db(path: Path, road: synth.Road, vehicles: Sequence[synth.VehicleSpec], spec: LogSpec | None = None) -> Path:
    """One log database. vehicles[0] is the ego: it has no boxes, and its rear axle goes to ego_pose at 100 Hz, from 1 s
    before the first to 1 s after the last lidar frame. The others get a box in every lidar frame between their valid_from
    and valid_to (10 Hz steps), in random row order. A pedestrian, a bicycle and a traffic cone ride along beside the ego."""
    spec = LogSpec() if spec is None else spec
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed + 1)
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER, logfile TEXT,
            location TEXT, map_version TEXT);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width FLOAT, length FLOAT, height FLOAT);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x FLOAT, y FLOAT, z FLOAT, qw FLOAT, qx FLOAT,
            qy FLOAT, qz FLOAT, vx FLOAT, vy FLOAT, epsg INTEGER, log_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB, x FLOAT, y FLOAT, z FLOAT,
            width FLOAT, length FLOAT, height FLOAT, vx FLOAT, vy FLOAT, vz FLOAT, yaw FLOAT, confidence FLOAT);""")

    def token(n: int = 1) -> list[bytes]:
        return [rng.bytes(8) for _ in range(n)]

    log_token = token()[0]
    con.execute("INSERT INTO log VALUES (?, 'veh-35', '2021-06-14', ?, ?, 'las_vegas', ?)",
                (log_token, T0_US, spec.name, spec.extra.get("map_version", CITY)))
    cat = dict(zip(CATEGORIES, token(len(CATEGORIES)), strict=True))
    con.executemany("INSERT INTO category VALUES (?, ?, '')", [(t, name) for name, t in cat.items()])

    frames = frame_times(spec)
    pose_us = np.arange(T0_US - 1_000_000, int(frames[-1]) + 1_000_000, 10_000) - spec.pose_offset_us
    if spec.drop_poses_s is not None:
        a, b = (T0_US + round(1e6 * v) for v in spec.drop_poses_s)
        pose_us = pose_us[(pose_us < a) | (pose_us > b)]
    e = synth.vehicle_state(road, vehicles[0], (pose_us - T0_US) / 1e6)
    yaw = e["heading"]
    sign = np.where(rng.random(yaw.size) < 0.5, -1.0, 1.0)              # q and -q are the same rotation
    pose_tokens = token(pose_us.size)
    con.executemany(f"INSERT INTO ego_pose VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, 0, {EPSG}, ?)", zip(
        pose_tokens, pose_us.tolist(), (e["x"] - AXLE * np.cos(yaw)).tolist(), (e["y"] - AXLE * np.sin(yaw)).tolist(),
        (e["z"] - 0.5 * vehicles[0].height + 0.37).tolist(), (sign * np.cos(yaw / 2)).tolist(),
        (sign * np.sin(yaw / 2)).tolist(), e["speed"].tolist(), [log_token] * pose_us.size, strict=True))
    frame_tokens = token(frames.size)
    con.executemany("INSERT INTO lidar_pc VALUES (?, ?, X'00', X'01', ?)",
                    [(t, pose_tokens[0], int(us)) for t, us in zip(frame_tokens, frames, strict=True)])

    others = list(vehicles[1:])
    track_tokens = sorted(token(len(others)))
    order = rng.permutation(len(others)) if spec.token_order is None else np.asarray(spec.token_order)
    boxes = []
    t = (frames - T0_US) / 1e6
    for rank, v in zip(order, others, strict=True):
        tok = track_tokens[int(rank)]
        con.execute("INSERT INTO track VALUES (?, ?, ?, ?, ?)", (tok, cat["vehicle"], v.width, v.length, v.height))
        st = synth.vehicle_state(road, v, t)
        on = t >= 0.1 * v.valid_from - 1e-6
        if v.valid_to is not None:
            on &= t <= 0.1 * v.valid_to + 1e-6
        boxes += [(frame_tokens[i], tok, float(st["x"][i]), float(st["y"][i]), float(st["z"][i]), v.width, v.length, v.height,
                   float(st["vx"][i]), float(st["vy"][i]), float(st["heading"][i])) for i in np.flatnonzero(on)]
    for name in ("pedestrian", "bicycle", "traffic_cone"):
        tok = token()[0]
        con.execute("INSERT INTO track VALUES (?, ?, 0.7, 0.7, 1.7)", (tok, cat[name]))
        st = synth.vehicle_state(road, vehicles[0], t)
        boxes += [(frame_tokens[i], tok, float(st["x"][i]) + 4.0, float(st["y"][i]), 620.0, 0.7, 0.7, 1.7, 0.0, 0.0, 0.0)
                  for i in range(t.size)]
    rng.shuffle(boxes)
    con.executemany("INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0.9)",
                    [(tok, *b) for tok, b in zip(token(len(boxes)), boxes, strict=True)])
    con.commit()
    con.close()
    return path


def vehicle_ids(db: Path, vehicles: Sequence[synth.VehicleSpec]) -> list[int]:
    """Object id expected for each vehicle of write_db: 0 for the ego, else 1 + the rank of its track token among the
    vehicle tracks; a vehicle is recognised by its box length, which must be unique."""
    con = sqlite3.connect(db)
    rows = con.execute("SELECT t.token, t.length FROM track t JOIN category c ON c.token = t.category_token "
                       "WHERE c.name = 'vehicle'").fetchall()
    con.close()
    rank = {length: 1 + i for i, (_, length) in enumerate(sorted(rows))}
    if len(rank) != len(rows):
        raise ValueError("the test vehicles need different lengths")
    return [0] + [rank[v.length] for v in vehicles[1:]]
