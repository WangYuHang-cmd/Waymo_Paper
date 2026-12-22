"""In-memory representation of one WOMD scenario. This module is the contract between the parser,
the compact store, the synthetic-scenario generator and every later stage.

Conventions
- Coordinates are metres in the scenario's global frame (x east, y north, z up), stored RELATIVE to
  `origin` as float32. `origin` is float64 and has integer-metre values, so `origin + xyz` reproduces the
  raw value to ~1e-4 m. Never compare relative coordinates across scenarios without adding the origin.
- Time index t runs over 0..T-1 at 10 Hz (T = 91 for 9.1 s windows, ~199 for 20 s segments). Step t is at
  `timestamps[t]`; frames can be missing from the log (FLAG_TS_DROPPED), so derivatives must use timestamps.
- `current_time_index` is -1 when the proto has none (all 20 s segments): never use it as an array index
  without checking.
- Track arrays are dense [N, T]; entries where `valid` is False are NaN (0 for integer arrays).
- `heading` is wrapped to [-pi, pi) at parse time (the raw data is not always normalised).
- `objects_of_interest` holds object IDS (Track.id); `sdc_track_index` and `ttp_index` are INDICES
  into the track arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---- enumerations (values match the WOMD protos) -------------------------------------------------
TYPE_UNSET, TYPE_VEHICLE, TYPE_PEDESTRIAN, TYPE_CYCLIST, TYPE_OTHER = 0, 1, 2, 3, 4

KIND_LANE, KIND_ROAD_LINE, KIND_ROAD_EDGE, KIND_STOP_SIGN = 1, 2, 3, 4
KIND_CROSSWALK, KIND_SPEED_BUMP, KIND_DRIVEWAY = 5, 6, 7

LANE_UNDEFINED, LANE_FREEWAY, LANE_SURFACE_STREET, LANE_BIKE = 0, 1, 2, 3

SIDE_LEFT, SIDE_RIGHT = 0, 1

SPLIT_CODES = {"training_20s": 1, "training": 2, "validation": 3, "validation_seg": 4, "nuplan_seg": 5, "tgsim": 6,
               "synthetic": 9}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}

# ---- flag bits ---------------------------------------------------------------------------------
# What the bits mean on real data (pilot, docs/PILOT_REPORT.md):
# - FLAG_LEN_MISMATCH (0.2% of 20 s segments): the tracks hold MORE states than there are timestamps and the
#   states stay on a regular 0.1 s grid, i.e. timestamps are missing rather than frames. The parser truncates
#   the tracks to the timestamps, which misaligns states and times after the first missing timestamp:
#   EXCLUDE these scenarios from every analysis.
# - FLAG_TS_IRREGULAR (about 10% of 20 s segments): mostly 1-5 ms jitter of the timestamp steps; harmless
#   when derivatives use the timestamps.
# - FLAG_TS_DROPPED (about 2.5% of 20 s segments): a step longer than 0.15 s; the states skip that frame too
#   (the displacement over the step is twice the usual one), so timestamps are right and must be used.
FLAG_LEN_MISMATCH = 1 << 0     # some track's number of states != number of timestamps
FLAG_TS_IRREGULAR = 1 << 1     # timestamps are not a regular 0.1 s grid (tolerance TS_TOL), or were synthesised
FLAG_SDC_INVALID = 1 << 2      # sdc_track_index missing, out of range, or not a vehicle
FLAG_UNKNOWN_FIELDS = 1 << 3   # the proto carried fields our compiled schema does not know
FLAG_SDC_GAPS = 1 << 4         # the SDC track has invalid states
FLAG_TS_DROPPED = 1 << 5       # some timestamp step exceeds TS_DROP: a frame is missing from the log

TS_STEP = 0.1    # s, nominal sampling interval
TS_TOL = 1e-3    # s, tolerated deviation of a timestamp step from TS_STEP (FLAG_TS_IRREGULAR)
TS_DROP = 0.15   # s, a longer timestamp step means a missing frame (FLAG_TS_DROPPED)


def timestamp_flags(timestamps: np.ndarray) -> int:
    """FLAG_TS_IRREGULAR and FLAG_TS_DROPPED of a vector of timestamps in seconds (0 for fewer than 2)."""
    t = np.asarray(timestamps, dtype=np.float64)
    if t.size < 2:
        return 0
    d = np.diff(t)
    flags = 0
    if not bool(np.all(np.abs(d - TS_STEP) <= TS_TOL)):    # NaN steps count as irregular
        flags |= FLAG_TS_IRREGULAR
    if bool((d > TS_DROP).any()):
        flags |= FLAG_TS_DROPPED
    return flags


def make_uid(split: str, shard: int, rec: int) -> int:
    """Deterministic 32-bit scenario key: split code (8 bits) | shard (10 bits) | record index (14 bits)."""
    code = SPLIT_CODES[split]
    if not (0 <= shard < 1 << 10 and 0 <= rec < 1 << 14):
        raise ValueError(f"shard/rec out of range: {shard}, {rec}")
    return (code << 24) | (shard << 14) | rec


def split_uid(uid: int) -> tuple[str, int, int]:
    return SPLIT_NAMES[(uid >> 24) & 0xFF], (uid >> 14) & 0x3FF, uid & 0x3FFF


def wrap_angle(a):
    """Wrap radians to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class MapArrays:
    """Static map and traffic-signal states of one scenario. F features, P polyline points."""

    # per feature
    feat_id: np.ndarray          # int64 [F]  MapFeature.id
    kind: np.ndarray             # uint8 [F]  KIND_*
    subtype: np.ndarray          # uint8 [F]  lane type / road-line type / road-edge type; 0 otherwise
    speed_limit_mph: np.ndarray  # float32 [F]  NaN unless a lane with a speed limit
    interpolating: np.ndarray    # bool [F]
    pt_start: np.ndarray         # int32 [F]  first row of this feature in `points`
    n_pts: np.ndarray            # int32 [F]  polyline / polygon length; 1 for a stop sign (its position)
    points: np.ndarray           # float32 [P, 3]  relative to the scenario origin

    # lane connectivity in CSR form over feature index (non-lane features have empty rows)
    entry_ptr: np.ndarray        # int32 [F + 1]
    entry_ids: np.ndarray        # int64  feature ids of lanes that lead into this lane
    exit_ptr: np.ndarray         # int32 [F + 1]
    exit_ids: np.ndarray         # int64  feature ids of lanes this lane leads into

    # lane neighbours: one row per LaneNeighbor entry (same-direction adjacent lanes only)
    nb_lane: np.ndarray          # int32 [K]  feature INDEX of the lane owning the entry
    nb_side: np.ndarray          # uint8 [K]  SIDE_LEFT / SIDE_RIGHT
    nb_feat_id: np.ndarray       # int64 [K]  feature id of the neighbour lane
    nb_self_start: np.ndarray    # int32 [K]  polyline index range on the owning lane (as given, original indices)
    nb_self_end: np.ndarray      # int32 [K]
    nb_nbr_start: np.ndarray     # int32 [K]  polyline index range on the neighbour lane
    nb_nbr_end: np.ndarray       # int32 [K]
    nb_bnd_ptr: np.ndarray       # int32 [K + 1]  rows of nbb_* belonging to each neighbour entry
    nbb_start: np.ndarray        # int32  boundary segment: lane_start_index
    nbb_end: np.ndarray          # int32  lane_end_index
    nbb_feat_id: np.ndarray      # int64  boundary_feature_id (a road line or road edge)
    nbb_type: np.ndarray         # uint8  boundary_type

    # lane boundaries: one row per BoundarySegment in left_boundaries / right_boundaries
    lb_lane: np.ndarray          # int32 [B]  feature INDEX of the lane
    lb_side: np.ndarray          # uint8 [B]
    lb_start: np.ndarray         # int32 [B]
    lb_end: np.ndarray           # int32 [B]
    lb_feat_id: np.ndarray       # int64 [B]
    lb_type: np.ndarray          # uint8 [B]

    # stop signs: lanes controlled by each stop-sign feature (CSR over stop-sign rows)
    ss_feat: np.ndarray          # int32 [S]  feature INDEX of the stop sign
    ss_lane_ptr: np.ndarray      # int32 [S + 1]
    ss_lane_ids: np.ndarray      # int64  lane feature ids

    # traffic signals: one row per (time step, lane state)
    sig_t: np.ndarray            # uint16 [G]
    sig_lane: np.ndarray         # int64 [G]  lane feature id
    sig_state: np.ndarray        # uint8 [G]  TrafficSignalLaneState.State
    sig_stop_xy: np.ndarray      # float32 [G, 2]  stop point relative to origin (NaN if absent)

    @property
    def n_features(self) -> int:
        return int(self.feat_id.shape[0])

    def polyline(self, i: int) -> np.ndarray:
        """Points [n, 3] of feature index i."""
        s = int(self.pt_start[i])
        return self.points[s:s + int(self.n_pts[i])]


@dataclass
class ScenarioArrays:
    """One scenario: N tracks over T time steps, plus (optionally) its map."""

    uid: int
    scenario_id: str
    split: str
    shard: int
    rec: int

    timestamps: np.ndarray           # float64 [T]  seconds
    current_time_index: int
    sdc_track_index: int             # -1 if absent
    objects_of_interest: np.ndarray  # int32  object ids
    ttp_index: np.ndarray            # int32  tracks_to_predict.track_index
    ttp_difficulty: np.ndarray       # int32  tracks_to_predict.difficulty
    origin: np.ndarray               # float64 [3]  integer-valued metres

    object_id: np.ndarray            # int32 [N]  Track.id
    object_type: np.ndarray          # uint8 [N]  TYPE_*
    valid: np.ndarray                # bool [N, T]
    xyz: np.ndarray                  # float32 [N, T, 3]  box centre relative to origin
    size: np.ndarray                 # float32 [N, T, 3]  length, width, height
    heading: np.ndarray              # float32 [N, T]  wrapped to [-pi, pi)
    vel: np.ndarray                  # float32 [N, T, 2]  velocity_x, velocity_y (global axes)

    fp_sdc: np.ndarray               # uint64 [T]  see womdcut.fphash
    fp_dims: np.ndarray              # uint64 [T]
    flags: int = 0
    map: MapArrays | None = None
    extra: dict = field(default_factory=dict)  # free-form diagnostics; not persisted

    @property
    def n_tracks(self) -> int:
        return int(self.object_id.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def is_vehicle(self) -> np.ndarray:
        return self.object_type == TYPE_VEHICLE

    def speed(self) -> np.ndarray:
        """Speed magnitude [N, T] (NaN where invalid)."""
        return np.hypot(self.vel[..., 0], self.vel[..., 1])

    def global_xy(self, track: int) -> np.ndarray:
        """Absolute float64 [T, 2] positions of one track."""
        return self.xyz[track, :, :2].astype(np.float64) + self.origin[:2]
