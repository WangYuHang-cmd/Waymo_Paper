"""nuPlan logs as ScenarioArrays: the adapter of the negative control (prereg/EXTERNAL_PLAN.md, section 3).

nuPlan v1.1 stores one SQLite file per log and one GeoPackage per city. This module reads both without the
nuplan-devkit and returns 20 s segments that mean the same as WOMD's (womdcut/scenario.py is the contract), so that the
event and opportunity builders run on them unchanged. scripts/s60_nuplan_ingest.py writes them to the store split
`nuplan_seg`.

    Archive(path)                         the logs of one archive (zip, or databases fetched from it), one at a time
    read_city(gpkg, name) -> CityMap      lanes and lane connectors of one city; save_city / load_city: compact file
    read_log(db) -> Log                   time grid, ego poses and vehicle boxes of one log
    segment(log, k, city, part, slot)     segment k of the log -> ScenarioArrays
    segment_map(city, path, origin)       the map around an ego path -> MapArrays
    log_slots, segment_uid, split_segment_uid     the scenario key of a segment

Time
T1  Frames are the rows of lidar_pc in time order, 20 Hz (NuPlanError if the median step is not NATIVE_S within 10%). A
    stretch is a run of frames in which consecutive frames are at most MAX_GAP_S apart; a longer gap ends it, and no segment
    runs across it. (mini: 64 logs, no step above 0.058 s, so one stretch per log.)
T2  Every frame gets a tick: the count of native periods since the start of the log, each step rounded to a whole number of
    them, so that slow drift and jitter of the clock do not accumulate and a missing frame leaves its tick empty. From the
    first frame of a stretch on, consecutive segments take the frames at ticks 0, 2, ..., 398 from their first frame: STEPS =
    200 steps on a 0.1 s grid, i.e. every second frame. A step whose tick is empty is left out, as a frame missing from a
    WOMD log (FLAG_TS_DROPPED). The next segment starts at tick 400 (at the first later frame if that one is missing). What
    is left of a stretch after its last full segment is not used. No frame belongs to two segments.
T3  `timestamps` are the lidar times of the frames in seconds from the segment's first frame, not the grid times.

Ego
E1  ego_pose (about 100 Hz) gives the pose of the REAR AXLE, whatever the schema text says ("center"): the no-slip test
    (qc/nuplan_structure.py) finds the point without lateral velocity within about 0.2 m of it.
E2  The ego is track 0 and object EGO_ID: position and yaw are interpolated linearly to the lidar times on ego_pose's own
    timestamps (the poses linked by token are up to 0.03 s off), then the point is moved REAR_AXLE_TO_CENTRE forward along
    the yaw to the box centre. A step between two poses more than POSE_GAP_S apart, or outside them, is invalid
    (FLAG_SDC_GAPS).
E3  Its velocity is the central difference of that centre over +-0.05 s, because the stored lateral velocity has an offset
    of 0.1-0.2 m/s. womdcut.kinematics recomputes every velocity from the positions; the stored ones only enter the speed
    summary of the store index.
E4  Its size is constant, EGO_SIZE, like the size of WOMD's SDC box.

Vehicles
V1  Every track of the category 'vehicle' (four or more wheels; trailers have boxes of their own) with a box in one of the
    segment's frames is a track of the segment, valid at the steps where it has a box. No box is dropped for its
    confidence. Other categories are left out. The sizes are those of the boxes, which vary from frame to frame as WOMD's do
    (womdcut.kinematics takes their median); the one size per track of the table `track` is about their 90% quantile, 0.1 m
    longer, and is not used.
V2  object_id is 1 + the rank of the track token among the log's vehicle track tokens (ascending bytes): the same vehicle has
    the same id in every segment of a log. `Log.track_token` keeps the tokens.
V3  Nothing is mined: objects_of_interest and tracks_to_predict are empty and current_time_index is -1.

Map (2D: the z of every map point is NaN, so the height gate of the lane association never applies)
M1  A feature is a lane or a lane connector with its baseline path, resampled to equal steps of about 0.5 m with both end
    points kept; its id is the GeoPackage fid (unique over the two layers). Baseline paths run in the direction of travel.
    Lanes of lane type 1 (28 strips, most of them 1.2-2.4 m wide, at the right edge of roads in Boston and Pittsburgh) and
    the connectors between two of them are bike lanes, which the lane graph leaves out as it does WOMD's.
M2  Successors and predecessors run lane -> connector -> lane, from exit_lane_fid and entry_lane_fid of the connector.
M3  Connectors are marked `interpolating`, lanes are not (M5 lifts the mark from connectors that run straight).
M4  Lateral neighbours are lanes of one lane group (same direction, side by side) with consecutive lane_index, which grows
    from left to right (also in Singapore). The index range on each of the two polylines is the longest run of points
    whose foot on the other polyline lies on it (within END_TOL of its ends), i.e. the stretch the two lanes share.
M5  nuPlan gives connectors no neighbours, and by default they get none here. connector_neighbours=True treats them as WOMD's
    maps treat the lanes inside junctions (qc/nuplan_structure.py, block m5_on_womd, tests this on WOMD's own maps):
    - Parallel connectors (same lane-group connector, neighbouring exit lanes and, on the same side, neighbouring entry lanes)
      get M4 rows over the longest stretch on which they are less than CONNECTOR_REACH apart. WOMD lists nearly all pairs of
      this kind as neighbours, and none of them where they are farther apart.
    - Only connectors that turn by JUNCTION_TURN or more are marked `interpolating`. Lanes that run straight through a junction
      are ordinary lanes in WOMD; the analyses leave out lane changes on marked lanes.
    Connectors that fan out of one lane or merge into one get no rows. WOMD lists such lanes too, where they lie on each other.
M6  The map of a segment holds, uncut, every feature with a point within MAP_MARGIN of the ego's path; links and
    neighbours to features outside it are left out.
M7  Speed limits are converted to mph, NaN where the map has none (Singapore, most of Boston). Boundaries, stop signs and
    signals are left empty: no later stage reads them, and nuPlan infers its signal states from the vehicles' motion.

Scenario key. uid = make_uid('nuplan_seg', part, slot * SEGMENTS_PER_LOG + k): the log's archive and its rank among the sorted
file names of the archive fix the part (LOGS_PER_PART logs each, numbered from ARCHIVE_PARTS[archive]) and the slot; k is the
number of the segment in the log. The key therefore does not depend on which logs are ingested. The same log has different
keys in `mini` and in `val` or `test`; its name, kept in the link table, identifies it.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sqlite3
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from urllib.parse import quote

import numpy as np
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from womdcut import fphash
from womdcut.scenario import (
    FLAG_SDC_GAPS,
    KIND_LANE,
    LANE_BIKE,
    LANE_SURFACE_STREET,
    SIDE_LEFT,
    SIDE_RIGHT,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    split_uid,
    timestamp_flags,
    wrap_angle,
)

SPLIT = "nuplan_seg"
ADAPTER_VERSION = 2            # raised whenever the content of a segment changes (2: reach and mark of rule M5)

# map_version of the log table -> city
CITIES = {"us-nv-las-vegas-strip": "las_vegas", "us-ma-boston": "boston",
          "us-pa-pittsburgh-hazelwood": "pittsburgh", "sg-one-north": "singapore"}

# time
NATIVE_S = 0.05                # s, period of the lidar frames
EVERY = 2                      # native periods per step of a segment: 0.1 s
STEPS = 200                    # steps per segment: 20 s
MAX_GAP_S = 0.25               # s, a longer step between consecutive lidar frames ends a stretch

# ego vehicle: Chrysler Pacifica, vehicle parameters of the nuplan-devkit
EGO_ID = 0
EGO_SIZE = (5.176, 2.297, 1.777)      # m, length, width, height
REAR_AXLE_TO_CENTRE = 1.461           # m, box centre ahead of the rear axle: 4.049 m to the front bumper - 5.176 m / 2
REAR_AXLE_HEIGHT = 0.37               # m, height of the pose above the road (tyre radius; nearby boxes stand 0.3-0.4 m lower)
POSE_GAP_S = 0.25                     # s, no ego state is interpolated across a longer step of ego_pose

# map
MAP_SPACING = 0.5              # m, target spacing of the polyline points (WOMD: 0.5 m)
MAP_MARGIN = 200.0             # m, features with a point this close to the ego's path belong to a segment's map
END_TOL = 0.25                 # m, a foot point this far past the end of a polyline still counts as beside it
JOINT_TOL = 0.5                # m, largest distance between the ends of linked features (0 in the released maps)
CONNECTOR_REACH = 4.25         # m, M5: neighbour rows of WOMD's maps end where two lanes are this far apart
JUNCTION_TURN = np.radians(30.0)      # rad, M5: a connector whose direction changes by less runs straight
MPS_TO_MPH = 3600.0 / 1609.344
BIKE_LANE_TYPE = 1             # lane_type_fid

# scenario keys
LOGS_PER_PART = 8
SEGMENTS_PER_LOG = 2048
ARCHIVE_PARTS = {"mini": 0, "val": 100, "test": 300, "train_boston": 500}    # first part number of each archive

_PI32 = np.float32(np.pi)
_PI32_BELOW = np.nextafter(_PI32, np.float32(0.0))


class NuPlanError(ValueError):
    """A nuPlan file does not have the structure this adapter relies on."""


# ---- scenario keys ------------------------------------------------------------------------------

def log_slots(archive: str, names: Iterable[str]) -> dict[str, tuple[int, int]]:
    """(part, slot) of every log of an archive. `names`: the names (without .db) of ALL logs of the archive; the rank of
    a name in their sorted order fixes its place."""
    if archive not in ARCHIVE_PARTS:
        raise ValueError(f"unknown archive {archive!r}; known: {', '.join(ARCHIVE_PARTS)}")
    ordered = sorted(names)
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"{archive}: a log name occurs twice")
    first = ARCHIVE_PARTS[archive]
    limit = min([p for p in ARCHIVE_PARTS.values() if p > first], default=1 << 10)
    if first + (len(ordered) + LOGS_PER_PART - 1) // LOGS_PER_PART > limit:
        raise ValueError(f"{archive}: {len(ordered)} logs do not fit the parts {first}-{limit - 1}")
    return {name: (first + i // LOGS_PER_PART, i % LOGS_PER_PART) for i, name in enumerate(ordered)}


def segment_uid(part: int, slot: int, k: int) -> int:
    """Scenario key of segment k of the log in `slot` of `part`."""
    if not (0 <= slot < LOGS_PER_PART and 0 <= k < SEGMENTS_PER_LOG):
        raise ValueError(f"slot or segment out of range: {slot}, {k}")
    return make_uid(SPLIT, part, slot * SEGMENTS_PER_LOG + k)


def split_segment_uid(uid: int) -> tuple[int, int, int]:
    """(part, slot, k) of a key made by segment_uid."""
    split, part, rec = split_uid(int(uid))
    if split != SPLIT:
        raise ValueError(f"uid {uid} belongs to {split}, not to {SPLIT}")
    return part, rec // SEGMENTS_PER_LOG, rec % SEGMENTS_PER_LOG


def drive_name(log_name: str) -> str:
    """The drive a log was cut from: its name without the first and last second, "2021.06.14.18.33.41_veh-35"."""
    m = re.fullmatch(r"(.+_veh-\d+)_\d+_\d+", log_name)
    if m is None:
        raise NuPlanError(f"not a nuPlan log name: {log_name!r}")
    return m.group(1)


# ---- files --------------------------------------------------------------------------------------

class Archive:
    """The logs of one nuPlan archive, by name (file name without .db): the zip itself, or a directory with databases fetched
    from it (scripts/s59_nuplan_fetch.py). A directory may hold any subset of the logs; it must hold the listing of the whole
    zip as well (zipdir_<archive>.json), because the scenario keys follow from the names of ALL logs of the archive."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.in_place = self.path.is_dir()
        if self.in_place:
            listings = sorted(self.path.glob("zipdir_*.json"))
            if len(listings) != 1:
                raise NuPlanError(f"{self.path}: {len(listings)} listings zipdir_<archive>.json, expected one")
            entries = [(m["name"], int(m["usize"])) for m in json.loads(listings[0].read_text())]
        else:
            with zipfile.ZipFile(self.path) as z:
                entries = [(i.filename, i.file_size) for i in z.infolist()]
        self._members: dict[str, tuple[str, int]] = {}
        for member, size in entries:
            name = Path(member).name
            if name.endswith(".db"):
                if name[:-3] in self._members:
                    raise NuPlanError(f"{self.path} holds two files named {name}")
                self._members[name[:-3]] = (member, size)

    def names(self) -> list[str]:
        """Every log of the archive, ascending, whether its database is at hand or not."""
        return sorted(self._members)

    def size(self, name: str) -> int:
        """Bytes of the (uncompressed) database file."""
        return self._members[name][1]

    def at_hand(self, name: str) -> bool:
        """True unless the database still has to be fetched (its file is missing from the directory or incomplete)."""
        path = self.path / f"{name}.db"
        return not self.in_place or (path.is_file() and path.stat().st_size == self.size(name))

    @contextlib.contextmanager
    def log_file(self, name: str, tmp: Path) -> Iterator[Path]:
        """The database file of one log. From the zip it is extracted to `tmp` and deleted on leaving the block; a file of a
        directory is used in place and never deleted."""
        member, size = self._members[name]
        if self.in_place:
            if not self.at_hand(name):
                raise NuPlanError(f"{name}.db is missing from {self.path} or incomplete")
            yield self.path / f"{name}.db"
            return
        with extracted(self.path, member, tmp / f"{name}.db") as out:
            if out.stat().st_size != size:
                raise NuPlanError(f"{member}: {out.stat().st_size} bytes extracted, {size} expected")
            yield out


@contextlib.contextmanager
def extracted(archive: Path, member: str, out: Path) -> Iterator[Path]:
    """One member of a zip as the temporary file `out`, deleted on leaving the block, also after an error."""
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as z, z.open(member) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        yield out
    finally:
        out.unlink(missing_ok=True)


def _connect(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Read-only connection that neither locks the file nor looks for a journal."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(f"file:{quote(str(path))}?mode=ro&immutable=1", uri=True)


# ---- polylines ----------------------------------------------------------------------------------

def resample(xy: np.ndarray, spacing: float = MAP_SPACING) -> np.ndarray:
    """The polyline [n, 2] at equal arc-length steps of about `spacing` (length / round(length / spacing)); the first and
    the last point are kept exactly. Repeated points are ignored."""
    xy = np.asarray(xy, dtype=np.float64)
    step = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.concatenate([[True], step > 0.0])
    xy, s = xy[keep], np.concatenate([[0.0], np.cumsum(step[step > 0.0])])
    if xy.shape[0] < 2:
        raise NuPlanError("a baseline path without length")
    u = np.linspace(0.0, s[-1], max(1, round(s[-1] / spacing)) + 1)
    out = np.stack([np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])], axis=-1)
    out[0], out[-1] = xy[0], xy[-1]
    return out


def foot_points(p: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position of the points p [n, 2] relative to a polyline [m, 2], from the segment nearest to each: (along, left).

    along: arc length of the foot point, below 0 for a point before the first segment and above the length for one past
    the last (the end segments are extended); left: signed distance from that segment's line, positive to its left."""
    a, v = line[:-1], np.diff(line, axis=0)
    ln = np.hypot(v[:, 0], v[:, 1])
    s0 = np.concatenate([[0.0], np.cumsum(ln)[:-1]])
    w = p[:, None, :] - a[None, :, :]
    u = (w * v).sum(-1) / (ln * ln)                                       # [n, m - 1], 0..1 on the segment
    foot = np.clip(u, 0.0, 1.0)[..., None] * v
    j = np.argmin(((w - foot) ** 2).sum(-1), axis=1)
    i = np.arange(p.shape[0])
    uj = u[i, j]
    uj = np.where((j > 0) & (uj < 0.0), 0.0, uj)                          # only the end segments extend
    uj = np.where((j < len(ln) - 1) & (uj > 1.0), 1.0, uj)
    left = (v[j, 0] * w[i, j, 1] - v[j, 1] * w[i, j, 0]) / ln[j]
    return s0[j] + uj * ln[j], left


def shared_range(a: np.ndarray, b: np.ndarray, tol: float = END_TOL, reach: float = np.inf) -> tuple[int, int] | None:
    """Inclusive index range of the points of polyline a that lie beside polyline b: the longest run of points whose foot
    on b is not more than `tol` past one of its ends and less than `reach` away. None if there is no such point."""
    along, left = foot_points(a, b)
    length = float(np.hypot(*np.diff(b, axis=0).T).sum())
    beside = np.concatenate([[False], (along >= -tol) & (along <= length + tol) & (np.abs(left) < reach), [False]])
    edge = np.flatnonzero(np.diff(beside.astype(np.int8)))
    if edge.size == 0:
        return None
    start, stop = edge[0::2], edge[1::2]
    k = int(np.argmax(stop - start))
    return int(start[k]), int(stop[k]) - 1


# ---- city maps ----------------------------------------------------------------------------------

@dataclass
class CityMap:
    """Lanes and lane connectors of one city in its projected frame (the frame of the logs' positions), rules M1-M5.

    F features (lanes by ascending fid, then connectors by ascending fid), P polyline points, E links, K neighbour rows.
    `link_*` and `nb_*` hold feature INDICES; index ranges are inclusive."""

    name: str                    # map_version
    epsg: int
    feat_id: np.ndarray          # int64 [F]  GeoPackage fid
    connector: np.ndarray        # bool [F]
    bike: np.ndarray             # bool [F]
    turn: np.ndarray             # int8 [F]   turn_type_fid of a connector: 0 straight, 1 left, 2 right, 3 U-turn; -1 = lane
    signal: np.ndarray           # bool [F]   connector with a traffic light (turn and signal: structure checks only)
    speed_limit_mps: np.ndarray  # float64 [F]  NaN where the map gives none
    pt_start: np.ndarray         # int64 [F]
    n_pts: np.ndarray            # int64 [F]
    xy: np.ndarray               # float64 [P, 2]
    link_from: np.ndarray        # int64 [E]  this feature leads into ...
    link_to: np.ndarray          # int64 [E]  ... this one
    nb_lane: np.ndarray          # int64 [K]  feature owning the row
    nb_side: np.ndarray          # uint8 [K]  side of the neighbour
    nb_other: np.ndarray         # int64 [K]
    nb_self_start: np.ndarray    # int64 [K]
    nb_self_end: np.ndarray      # int64 [K]
    nb_other_start: np.ndarray   # int64 [K]
    nb_other_end: np.ndarray     # int64 [K]
    nb_connector: np.ndarray     # bool [K]  row between two parallel connectors (M5)

    @property
    def n_features(self) -> int:
        return int(self.feat_id.shape[0])

    def polyline(self, i: int) -> np.ndarray:
        s = int(self.pt_start[i])
        return self.xy[s:s + int(self.n_pts[i])]

    def turned(self) -> np.ndarray:
        """Angle [F] between the first and the last piece of every polyline (rad, 0 to pi)."""
        first, last = self.pt_start, self.pt_start + self.n_pts - 1
        u, v = self.xy[first + 1] - self.xy[first], self.xy[last] - self.xy[last - 1]
        return np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(axis=1)))


_CITY_ARRAYS = tuple(f for f in CityMap.__dataclass_fields__ if f not in ("name", "epsg"))


def _wkb(blob: bytes) -> bytes:
    """The WKB geometry inside a GeoPackage geometry blob (header: magic, version, flags, srs_id, envelope)."""
    envelope = (blob[3] >> 1) & 7 if len(blob) > 8 and blob[:2] == b"GP" else 7
    if envelope > 4:
        raise NuPlanError("not a GeoPackage geometry")
    return blob[8 + (0, 32, 48, 48, 64)[envelope]:]


def _epsg(crs: str) -> int:
    m = re.fullmatch(r"epsg:(\d+)", crs.strip().lower())
    if m is None:
        raise NuPlanError(f"unknown coordinate system {crs!r}")
    return int(m.group(1))


def read_city(gpkg: str | os.PathLike[str], name: str) -> CityMap:
    """Lanes, connectors, links and neighbours of one city's GeoPackage (rules M1-M5; neighbour rows between connectors are
    always computed and marked `nb_connector`). Raises NuPlanError when the map breaks an assumption of the adapter: a
    feature without exactly one baseline path, an open joint, or a lane_index that does not grow to the right."""
    with contextlib.closing(_connect(gpkg)) as con:
        meta = dict(con.execute("SELECT key, value FROM meta"))
        lanes = con.execute("SELECT fid, lane_group_fid, lane_index, lane_type_fid, speed_limit_mps FROM lanes_polygons "
                            "ORDER BY fid").fetchall()
        conns = con.execute("SELECT fid, exit_lane_fid, entry_lane_fid, lane_group_connector_fid, speed_limit_mps, "
                            "turn_type_fid, traffic_light_stop_line_fids FROM lane_connectors ORDER BY fid").fetchall()
        paths = con.execute("SELECT lane_fid, lane_connector_fid, geom FROM baseline_paths").fetchall()
    epsg = _epsg(meta["projectedCoordSystem"])
    project = Transformer.from_crs(_epsg(meta["geographicCoordSystem"]), epsg, always_xy=True)
    ids = [r[0] for r in lanes] + [r[0] for r in conns]
    index = {fid: i for i, fid in enumerate(ids)}
    if len(index) != len(ids):
        raise NuPlanError(f"{name}: a fid is used by a lane and by a connector")
    lines: list[np.ndarray | None] = [None] * len(ids)
    for lane_fid, conn_fid, geom in paths:
        i = index.get(lane_fid if lane_fid is not None else conn_fid)
        if i is None or lines[i] is not None:
            raise NuPlanError(f"{name}: baseline path of lane {lane_fid} / connector {conn_fid} has no feature of its own")
        lon, lat = np.asarray(shapely.from_wkb(_wkb(geom)).coords)[:, :2].T
        lines[i] = resample(np.stack(project.transform(lon, lat), axis=-1))
    missing = [fid for fid, line in zip(ids, lines, strict=True) if line is None]
    if missing:
        raise NuPlanError(f"{name}: no baseline path for {len(missing)} features, e.g. {missing[0]}")

    link_from, link_to = [], []
    for fid, exit_lane, entry_lane, *_ in conns:
        for a, b in ((exit_lane, fid), (fid, entry_lane)):
            if a not in index or b not in index:
                raise NuPlanError(f"{name}: connector {fid} is linked to an unknown lane")
            a, b = index[a], index[b]
            gap = float(np.hypot(*(lines[b][0] - lines[a][-1])))
            if gap > JOINT_TOL:
                raise NuPlanError(f"{name}: {gap:.1f} m between the end of {ids[a]} and the start of {ids[b]}")
            link_from.append(a)
            link_to.append(b)

    pairs = _neighbour_pairs(lanes, conns)
    rows = [row for left, right, conn in pairs for row in _neighbour_rows(name, lines, index[left], index[right], conn)]
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    nb = np.array(rows, dtype=np.int64).reshape(-1, 8)
    n_pts = np.array([line.shape[0] for line in lines], dtype=np.int64)
    speed = [r[4] for r in lanes] + [r[4] for r in conns]
    bike = {r[0]: r[3] == BIKE_LANE_TYPE for r in lanes}
    return CityMap(
        name=name, epsg=epsg, feat_id=np.array(ids, dtype=np.int64),
        connector=np.arange(len(ids)) >= len(lanes),
        bike=np.array([*bike.values(), *(bike[r[1]] and bike[r[2]] for r in conns)], dtype=bool),
        turn=np.array([-1] * len(lanes) + [r[5] for r in conns], dtype=np.int8),
        signal=np.array([False] * len(lanes) + [bool(r[6]) for r in conns], dtype=bool),
        speed_limit_mps=np.array([np.nan if v is None else v for v in speed], dtype=np.float64),
        pt_start=np.cumsum(n_pts) - n_pts, n_pts=n_pts,
        xy=np.concatenate(lines) if lines else np.zeros((0, 2)),
        link_from=np.array(link_from, dtype=np.int64), link_to=np.array(link_to, dtype=np.int64),
        nb_lane=nb[:, 0], nb_side=nb[:, 1].astype(np.uint8), nb_other=nb[:, 2], nb_self_start=nb[:, 3],
        nb_self_end=nb[:, 4], nb_other_start=nb[:, 5], nb_other_end=nb[:, 6], nb_connector=nb[:, 7].astype(bool))


def _neighbour_pairs(lanes: list[tuple], conns: list[tuple]) -> list[tuple[int, int, bool]]:
    """(left fid, right fid, both are connectors) of every pair of neighbours, rules M4 and M5."""
    at = {(group, k): fid for fid, group, k, *_ in lanes}
    if len(at) != len(lanes):
        raise NuPlanError("two lanes of a lane group have the same lane_index")
    pairs = [(fid, at[group, k + 1], False) for (group, k), fid in at.items() if (group, k + 1) in at]
    right_of = {left: right for left, right, _ in pairs}
    by_lanes = {(exit_lane, entry_lane, group): fid for fid, exit_lane, entry_lane, group, *_ in conns}
    for (exit_lane, entry_lane, group), fid in by_lanes.items():
        other = by_lanes.get((right_of.get(exit_lane), right_of.get(entry_lane), group))
        if other is not None:
            pairs.append((fid, other, True))
    return pairs


def _neighbour_rows(name: str, lines: list[np.ndarray], left: int, right: int, conn: bool) -> list[tuple]:
    """The two rows (owner, side, other, range on the owner, range on the other, conn) of a pair of neighbours, none when
    the polylines share no stretch. The side, and that both ranges are the same stretch, are checked on the points the right
    one has beside the left one."""
    a, b = lines[left], lines[right]
    reach = CONNECTOR_REACH if conn else np.inf
    ra, rb = shared_range(a, b, reach=reach), shared_range(b, a, reach=reach)
    if ra is None or rb is None:
        return []
    along, offset = foot_points(b[rb[0]:rb[1] + 1], a)
    if np.median(offset) >= 0.0:
        raise NuPlanError(f"{name}: features {left} and {right} (indices) are not in left-to-right order")
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    if not s[ra[0]] - MAP_SPACING <= np.median(along) <= s[ra[1]] + MAP_SPACING:
        raise NuPlanError(f"{name}: features {left} and {right} (indices) are close on two stretches")
    return [(left, SIDE_RIGHT, right, *ra, *rb, int(conn)), (right, SIDE_LEFT, left, *rb, *ra, int(conn))]


def save_city(city: CityMap, path: Path) -> None:
    """The city map as a compressed .npz file, written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, meta=json.dumps({"name": city.name, "epsg": city.epsg, "version": ADAPTER_VERSION,
                                                     "spacing": MAP_SPACING}),
                                **{f: getattr(city, f) for f in _CITY_ARRAYS})
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_city(path: Path) -> CityMap:
    """A city map written by save_city; NuPlanError if another version of the adapter wrote it."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["version"] != ADAPTER_VERSION or meta["spacing"] != MAP_SPACING:
            raise NuPlanError(f"{path} was written by another version of the adapter: delete it")
        return CityMap(name=meta["name"], epsg=int(meta["epsg"]), **{f: z[f] for f in _CITY_ARRAYS})


def segment_map(city: CityMap, path_xy: np.ndarray, origin: np.ndarray, margin: float = MAP_MARGIN,
                connector_neighbours: bool = False) -> MapArrays:
    """The features near an ego path as MapArrays (rules M1-M7).

    path_xy [n, 2]: positions of the ego in the city's frame; origin [3]: the segment's origin, subtracted from the
    points; connector_neighbours: rule M5 (rows between parallel connectors, only turning connectors `interpolating`)."""
    path_xy = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
    owner = np.repeat(np.arange(city.n_features), city.n_pts)
    lo, hi = path_xy.min(axis=0) - margin, path_xy.max(axis=0) + margin
    box = np.flatnonzero(((city.xy >= lo) & (city.xy <= hi)).all(axis=1))
    dist = cKDTree(path_xy).query(city.xy[box], distance_upper_bound=margin * (1.0 + 1e-9))[0]
    keep = np.zeros(city.n_features, dtype=bool)
    keep[owner[box[np.isfinite(dist)]]] = True

    feat = np.flatnonzero(keep)
    new = np.full(city.n_features, -1, dtype=np.int64)
    new[feat] = np.arange(feat.size)
    xy = city.xy[keep[owner]] - np.asarray(origin, dtype=np.float64)[:2]
    points = np.column_stack([xy, np.full(xy.shape[0], np.nan)]).astype(np.float32)
    n_pts = city.n_pts[feat]

    link = keep[city.link_from] & keep[city.link_to]
    a, b = city.link_from[link], city.link_to[link]

    def csr(own: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.lexsort((other, own))
        ptr = np.concatenate([[0], np.cumsum(np.bincount(new[own], minlength=feat.size))])
        return ptr.astype(np.int32), city.feat_id[other[order]]

    entry_ptr, entry_ids = csr(b, a)
    exit_ptr, exit_ids = csr(a, b)
    nb = np.flatnonzero(keep[city.nb_lane] & keep[city.nb_other] & (connector_neighbours | ~city.nb_connector))
    junction = city.connector & (city.turned() >= JUNCTION_TURN) if connector_neighbours else city.connector
    empty_i, empty_u, empty_id = np.zeros(0, np.int32), np.zeros(0, np.uint8), np.zeros(0, np.int64)
    return MapArrays(
        feat_id=city.feat_id[feat], kind=np.full(feat.size, KIND_LANE, dtype=np.uint8),
        subtype=np.where(city.bike[feat], LANE_BIKE, LANE_SURFACE_STREET).astype(np.uint8),
        speed_limit_mph=(city.speed_limit_mps[feat] * MPS_TO_MPH).astype(np.float32),
        interpolating=junction[feat],
        pt_start=(np.cumsum(n_pts) - n_pts).astype(np.int32),
        n_pts=n_pts.astype(np.int32), points=points,
        entry_ptr=entry_ptr, entry_ids=entry_ids, exit_ptr=exit_ptr, exit_ids=exit_ids,
        nb_lane=new[city.nb_lane[nb]].astype(np.int32), nb_side=city.nb_side[nb].copy(),
        nb_feat_id=city.feat_id[city.nb_other[nb]],
        nb_self_start=city.nb_self_start[nb].astype(np.int32), nb_self_end=city.nb_self_end[nb].astype(np.int32),
        nb_nbr_start=city.nb_other_start[nb].astype(np.int32), nb_nbr_end=city.nb_other_end[nb].astype(np.int32),
        nb_bnd_ptr=np.zeros(nb.size + 1, dtype=np.int32),
        nbb_start=empty_i, nbb_end=empty_i, nbb_feat_id=empty_id, nbb_type=empty_u,
        lb_lane=empty_i, lb_side=empty_u, lb_start=empty_i, lb_end=empty_i, lb_feat_id=empty_id, lb_type=empty_u,
        ss_feat=empty_i, ss_lane_ptr=np.zeros(1, dtype=np.int32), ss_lane_ids=empty_id,
        sig_t=np.zeros(0, np.uint16), sig_lane=empty_id, sig_state=empty_u, sig_stop_xy=np.zeros((0, 2), np.float32))


# ---- logs ---------------------------------------------------------------------------------------

# 56 bytes per box: positions in float64 (UTM northings are millions of metres), the rest in the store's float32
_BOX = np.dtype([("step", np.int32), ("track", np.int32), ("x", np.float64), ("y", np.float64), ("z", np.float64),
                 ("length", np.float32), ("width", np.float32), ("height", np.float32), ("yaw", np.float32),
                 ("vx", np.float32), ("vy", np.float32)])


@dataclass
class Log:
    """One log, reduced to the frames of its segments. Times are Unix microseconds (int64)."""

    name: str                 # file name without .db
    token: str                # log.token, hexadecimal
    vehicle: str
    date: str
    map_version: str
    epsg: int                 # projected frame of the positions, as the ego poses give it
    frame_us: np.ndarray      # int64 [M]  time of every lidar frame of the log
    segments: list            # int64 arrays: frames (indices into frame_us) of each segment, in order
    stretch: list             # int: number of the stretch of each segment
    pose_us: np.ndarray       # int64 [E]
    pose: np.ndarray          # float64 [E, 4]  x, y, z, unwrapped yaw of the rear axle
    track_token: list         # bytes: tokens of the log's vehicle tracks; track i has the object id i + 1
    track_size: np.ndarray    # float64 [I, 3]  length, width, height of the track table
    boxes: np.ndarray         # _BOX [B], sorted by (step, track); step = STEPS * segment + position in the segment

    @property
    def n_segments(self) -> int:
        return len(self.segments)


def cut_segments(frame_us: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    """Rules T1 and T2: the frames of every segment (indices into the ascending times frame_us, one per step) and the
    number of the stretch each segment lies in."""
    t = np.asarray(frame_us, dtype=np.int64)
    gap = np.diff(t)
    if t.size < 2:
        return [], []
    if (gap <= 0).any():
        raise NuPlanError("frame times must increase")
    if abs(np.median(gap) / 1e6 - NATIVE_S) > 0.1 * NATIVE_S:
        raise NuPlanError(f"median frame step {np.median(gap) / 1e6:.4f} s, expected {NATIVE_S}")
    tick = np.concatenate([[0], np.cumsum(np.maximum(np.rint(gap / (NATIVE_S * 1e6)), 1.0))]).astype(np.int64)
    segments: list[np.ndarray] = []
    stretch: list[int] = []
    bounds = np.concatenate([[0], np.flatnonzero(gap > MAX_GAP_S * 1e6) + 1, [t.size]]).tolist()
    for n, (i, stop) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        while i < stop and tick[stop - 1] - tick[i] >= EVERY * (STEPS - 1):
            want = tick[i] + EVERY * np.arange(STEPS)
            j = np.searchsorted(tick, want)                       # < stop: the stretch reaches the last tick wanted
            segments.append(j[tick[j] == want])
            stretch.append(n)
            i = int(np.searchsorted(tick, tick[i] + EVERY * STEPS))
    return segments, stretch


def yaw_of(q: np.ndarray) -> np.ndarray:
    """Yaw (rad) of quaternions [n, 4] in the order w, x, y, z."""
    w, x, y, z = q.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def read_log(db: str | os.PathLike[str]) -> Log:
    """Read one log database (tables log, lidar_pc, ego_pose, track, category, lidar_box). One pass over the boxes."""
    with contextlib.closing(_connect(db)) as con:
        logs = con.execute("SELECT token, vehicle_name, date, logfile, map_version FROM log").fetchall()
        if len(logs) != 1:
            raise NuPlanError(f"{db}: {len(logs)} rows in the table log")
        token, vehicle, date, name, map_version = logs[0]
        map_version = map_version.removesuffix(".gpkg")                                     # as the devkit does
        frames = con.execute("SELECT timestamp, token FROM lidar_pc ORDER BY timestamp").fetchall()
        frame_us = np.array([t for t, _ in frames], dtype=np.int64)
        segments, stretch = cut_segments(frame_us)
        epsg = con.execute("SELECT DISTINCT epsg FROM ego_pose").fetchall()
        if len(epsg) != 1:
            raise NuPlanError(f"{db}: ego poses in {len(epsg)} coordinate systems")
        rows = con.execute("SELECT timestamp, x, y, z, qw, qx, qy, qz FROM ego_pose ORDER BY timestamp")
        poses = np.fromiter(chain.from_iterable(rows), dtype=np.float64).reshape(-1, 8)     # times < 2^53 us: exact
        if poses.shape[0] < 2:
            raise NuPlanError(f"{db}: no ego poses")
        poses = poses[np.concatenate([[True], np.diff(poses[:, 0]) > 0])]                   # a repeated time: the first
        tracks = sorted(con.execute("SELECT t.token, t.length, t.width, t.height FROM track AS t JOIN category AS c "
                                    "ON c.token = t.category_token WHERE c.name = 'vehicle'").fetchall())
        track_of = {r[0]: i for i, r in enumerate(tracks)}
        step_of = {frames[f][1]: STEPS * k + n for k, seg in enumerate(segments) for n, f in enumerate(seg.tolist())}
        rows = con.execute("SELECT lidar_pc_token, track_token, x, y, z, length, width, height, yaw, vx, vy "
                           "FROM lidar_box")
        boxes = np.fromiter(((step_of[r[0]], track_of[r[1]], *r[2:]) for r in rows if r[0] in step_of and r[1] in track_of),
                            dtype=_BOX)
    boxes = boxes[np.lexsort((boxes["track"], boxes["step"]))]
    if ((np.diff(boxes["step"]) == 0) & (np.diff(boxes["track"]) == 0)).any():
        raise NuPlanError(f"{db}: a track has two boxes in one frame")
    return Log(name=name, token=token.hex(), vehicle=vehicle, date=date, map_version=map_version, epsg=int(epsg[0][0]),
               frame_us=frame_us, segments=segments, stretch=stretch, pose_us=poses[:, 0].astype(np.int64),
               pose=np.column_stack([poses[:, 1:4], np.unwrap(yaw_of(poses[:, 4:8]))]),
               track_token=[r[0] for r in tracks],
               track_size=np.array([r[1:] for r in tracks], dtype=np.float64).reshape(-1, 3), boxes=boxes)


def ego_states(log: Log, t_us: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The ego at the times t_us (rules E1-E3): (box centre [n, 3], yaw [n], velocity [n, 2], valid [n]); NaN where not
    valid."""
    base = int(log.pose_us[0])
    tp = (log.pose_us - base) / 1e6

    def centre(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z, yaw = (np.interp(t, tp, log.pose[:, c]) for c in range(4))
        return np.stack([x + REAR_AXLE_TO_CENTRE * np.cos(yaw), y + REAR_AXLE_TO_CENTRE * np.sin(yaw),
                         z - REAR_AXLE_HEIGHT + 0.5 * EGO_SIZE[2]], axis=-1), yaw

    t = (np.asarray(t_us, dtype=np.int64) - base) / 1e6
    j = np.clip(np.searchsorted(tp, t), 1, tp.size - 1)
    valid = (t >= tp[0]) & (t <= tp[-1]) & (tp[j] - tp[j - 1] <= POSE_GAP_S)
    pos, yaw = centre(t)
    before, after = np.maximum(t - 0.05, tp[0]), np.minimum(t + 0.05, tp[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        vel = (centre(after)[0] - centre(before)[0])[:, :2] / (after - before)[:, None]
    for a in (pos, yaw, vel):
        a[~valid] = np.nan
    return pos, yaw, vel, valid


def _heading32(yaw: np.ndarray) -> np.ndarray:
    """Radians (any range) -> float32 in [-pi, pi), also when read back as float64 (as womdcut.proto_io): values inside the
    range are only rounded."""
    h = np.where((yaw >= -np.pi) & (yaw < np.pi), yaw, wrap_angle(yaw)).astype(np.float32)
    h[h >= _PI32] = -_PI32_BELOW
    h[h <= -_PI32] = _PI32_BELOW
    return h


def segment(log: Log, k: int, city: CityMap, part: int, slot: int, margin: float = MAP_MARGIN,
            connector_neighbours: bool = False) -> ScenarioArrays:
    """Segment k of a log as ScenarioArrays with its map. part, slot: the log's place in the store (log_slots)."""
    if (city.name, city.epsg) != (log.map_version, log.epsg):
        raise ValueError(f"log {log.name} belongs to the map {log.map_version} (EPSG {log.epsg}), not to {city.name} "
                         f"(EPSG {city.epsg})")
    t_us = log.frame_us[log.segments[k]]
    n_steps = t_us.size
    pos, yaw, vel, ego_ok = ego_states(log, t_us)
    if not ego_ok.any():
        raise NuPlanError(f"{log.name}: no ego pose in segment {k}")
    lo, hi = np.searchsorted(log.boxes["step"], [STEPS * k, STEPS * (k + 1)])
    box = log.boxes[lo:hi]
    tracks, row = np.unique(box["track"], return_inverse=True)
    row, step, n = row + 1, box["step"] - STEPS * k, tracks.size + 1

    def grid(ego: np.ndarray, *names: str) -> np.ndarray:
        """float64 [N, T, C]: the ego's values in row 0, the box columns `names` in the others, NaN where invalid."""
        out = np.full((n, n_steps, len(names)), np.nan)
        out[0] = np.where(ego_ok[:, None], ego, np.nan)
        for c, name in enumerate(names):
            out[row, step, c] = box[name]
        return out

    valid = np.zeros((n, n_steps), dtype=bool)
    valid[0] = ego_ok
    valid[row, step] = True
    xyz = grid(pos, "x", "y", "z")
    size = grid(np.tile(EGO_SIZE, (n_steps, 1)), "length", "width", "height").astype(np.float32)
    origin = np.floor(pos[ego_ok][0])
    object_type = np.full(n, TYPE_VEHICLE, dtype=np.uint8)
    timestamps = (t_us - t_us[0]) / 1e6
    flags = timestamp_flags(timestamps) | (0 if ego_ok.all() else FLAG_SDC_GAPS)
    uid = segment_uid(part, slot, k)
    return ScenarioArrays(
        uid=uid, scenario_id=f"{log.name}:{k:04d}", split=SPLIT, shard=part, rec=split_uid(uid)[2],
        timestamps=timestamps, current_time_index=-1, sdc_track_index=0,
        objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32), ttp_difficulty=np.zeros(0, np.int32),
        origin=origin, object_id=np.concatenate([[EGO_ID], tracks + 1]).astype(np.int32), object_type=object_type,
        valid=valid, xyz=(xyz - origin).astype(np.float32), size=size,
        heading=_heading32(grid(yaw[:, None], "yaw")[..., 0]), vel=grid(vel, "vx", "vy").astype(np.float32),
        fp_sdc=fphash.fp_sdc_series(xyz[0, :, 0], xyz[0, :, 1], ego_ok),
        fp_dims=fphash.fp_dims_series(size, valid, object_type == TYPE_VEHICLE), flags=flags,
        map=segment_map(city, pos[ego_ok][:, :2], origin, margin, connector_neighbours),
        extra={"log": log.name, "segment": k, "stretch": log.stretch[k], "start_us": int(t_us[0])})


def link_row(log: Log, k: int, archive: str, part: int, slot: int) -> dict:
    """The row of segment k in the link table: scenario key -> archive, log, drive, city, start time, segment number."""
    t_us = log.frame_us[log.segments[k]]
    return {"uid": segment_uid(part, slot, k), "scenario_id": f"{log.name}:{k:04d}", "archive": archive, "log": log.name,
            "log_token": log.token, "drive": drive_name(log.name), "vehicle": log.vehicle,
            "city": CITIES.get(log.map_version, log.map_version), "date": log.date, "segment": k,
            "stretch": int(log.stretch[k]), "start_us": int(t_us[0]), "duration_s": float((t_us[-1] - t_us[0]) / 1e6),
            "n_steps": int(t_us.size)}


def track_rows(log: Log, archive: str) -> list[dict]:
    """The log's vehicle tracks that have a box in a segment: object id in the store -> nuPlan track token."""
    used = np.unique(log.boxes["track"])
    return [{"archive": archive, "log": log.name, "object_id": int(i) + 1, "track_token": log.track_token[i].hex(),
             "length": float(log.track_size[i, 0]), "width": float(log.track_size[i, 1]),
             "height": float(log.track_size[i, 2])} for i in used.tolist()]


def time_summary(log: Log) -> dict:
    """What rules T1-T2 made of one log: native frame step (s), stretches, segments, missing steps, unused time (s)."""
    step = np.diff(log.frame_us) / 1e6
    span = float((log.frame_us[-1] - log.frame_us[0]) / 1e6) if log.frame_us.size else 0.0
    used = sum(log.frame_us[s[-1]] - log.frame_us[s[0]] + round(EVERY * NATIVE_S * 1e6) for s in log.segments) / 1e6
    return {"frames": int(log.frame_us.size), "span_s": round(span, 3),
            "native_step_s": [round(float(v), 5) for v in np.quantile(step, [0.0, 0.5, 1.0])] if step.size else [],
            "native_steps_over_75ms": int((step > 0.075).sum()), "gaps_over_max": int((step > MAX_GAP_S).sum()),
            "segments": log.n_segments, "steps_missing": int(sum(STEPS - s.size for s in log.segments)),
            "unused_s": round(max(0.0, span - float(used)), 3)}
