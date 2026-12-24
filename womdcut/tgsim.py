"""TGSIM highway recordings as ScenarioArrays: the adapter of the measurement bench (prereg/EXTERNAL_PLAN.md, section 4).

The Third Generation Simulation data (US DOT, public domain, data.transportation.gov) are vehicle trajectories taken from
aerial or overpass video: every vehicle is measured from outside, by one method. This module turns the released CSV files
into one table and one road geometry per site, and cuts 20 s scenes around single vehicles out of them that mean the same
as WOMD's segments (womdcut/scenario.py is the contract), so that the event and opportunity builders run on them unchanged.

    read_csv(path, spec), clean(raw, spec)      released rows -> clean rows, still in the released coordinates
    fit_road(rows, spec, run) -> Road           reference line and lane centrelines of one run, from the positions
    site_tables(path, spec)                     the normalised table and the roads of a site (scripts/s61_tgsim_tables.py)
    load_run(site, run) -> Run                  rows and road of one run, from the stored tables
    usable(road)                                whether a run can be used by the bench: its images hold still and are to scale
    build_scene(site, run, vehicle, t0)         20 s around one vehicle, the reference track -> ScenarioArrays
    candidate_windows(run), draw_windows(...)   windows of human-driven cars that can serve as reference, drawn with a seed

Rows (columns COLUMNS of the normalised table, one row per run, vehicle and step; the stored file has the site in front)
R1  step = 10 x the released time, an integer; time starts anew in every run. Released numbers carry thousands separators.
R2  Rows without a position are dropped (I-294 L1: 3,480 rows of three vehicles). I-395 lists every row of 78 vehicles
    twice, at the same position, once with speed 0 and for seven of them with a second box; one row is kept, with the larger
    speed and the larger box. Two rows of one vehicle and step at different positions are an error.
R3  x, y: the released position, i.e. the centre of the vehicle's box, in metres in a RIGHT-HANDED ground frame (seen from
    above, y points 90 degrees to the left of x). The release uses image axes (y down), so y is the released y negated, but
    some runs are released as a mirror image of the road (both I-90/I-94 sites, southbound I-294); there the released y is
    kept. The documented order of the lanes decides for each run (orientation()): the lanes must follow each other from
    right to left across the direction of travel. Without this, left and right would be swapped in those runs.
R4  s, d: metres along the run's reference line in the direction of travel (0 at the first recorded position) and across it,
    positive to the LEFT.
R5  label: the released lane label. lane: the number of the lane counted from the right, 0 = the rightmost label in the
    site's dictionary (SiteSpec.orders), after flicker was removed: a stay of at most FLICKER_S between two stays in one
    and the same lane gets that lane's number and is marked `flicker`.
R6  interp: the position was interpolated, not observed: it lies in one of the published ranges under overpasses (I-294 L1,
    I-395), or in a stretch of at least LINEAR_MIN rows in which the position of a moving vehicle is exactly linear in time
    (I-90/I-94, whose overpasses the documentation does not mention). I-294 L2 has no published range and is too coarsely
    rounded for the second rule: nothing is marked there.
R7  astray: the position is more than ASTRAY_M away from the centreline of the row's own lane, e.g. on the arcs, up to 37 m
    off the road, that I-294 L1 holds where a track was lost and found again. The released labels follow the positions late
    (0.65 s in the median on the development site), so a vehicle in the middle of a lane change would be marked too; the lanes
    of its label LABEL_LAG_S earlier and later therefore count as its own as well. False where no centreline is known.
R8  shifted: the vehicles around are displaced sideways together, i.e. the images were badly registered there and then. In
    blocks of SHIFT_S, the residuals d - centreline of the own lane of the SHIFT_K nearest OTHER vehicles (within SHIFT_NEAR_M
    along the road, at least SHIFT_MIN of them, observed rows) have a median beyond SHIFT_M. On the development site such
    displacements reach 2.3 m at the edge of the camera's view for up to half a minute, and dozens of vehicles seem to change
    lane in the same second, while their labels stay. The vehicle's own motion does not enter.
R9  length, width: the released box in metres, as released: 20 m is a cap, I-395 gives classes and the widths of 6a6e-vfvi
    are whole metres. typed_large: the release types this row as a lorry or bus; large: it does so in most rows of the vehicle.
    automated: one of the project's automated cars. speed: the released speed in m/s, for comparison only
    (womdcut.kinematics recomputes speeds from positions).

Road (one per run: every run has its own image)
G1  Reference line. Along the run's mean direction of travel, in bins of BIN_M, the lateral position of each lane is the
    median over its vehicles of their mean position in the bin (rows within STEADY_S of a change of lane and interpolated
    rows are left out). The line is what these medians have in common, whatever the lanes present: the weighted median over
    lanes of (median - offset of the lane), smoothed by local linear regression; PASSES passes, each in the coordinates of
    the line before. It carries the bends of the road and the distortions of the image that all lanes share.
G2  Lane centrelines: the same medians of d in bins of s, from bins with at least CELL_MIN vehicles, smoothed along s with a
    kernel that widens until it holds KERNEL_VEHICLES vehicles. They are where people drive, not where the paint is. Where a
    lane is only being entered or left (its first or last metres), the offset of the nearest such bin is kept.
G3  A lane is observed from the first to the last bin that holds at least CORE_SHARE of its usual number of vehicles (the
    90% quantile over bins). Labels of fewer than LANE_VEHICLES vehicles and shoulders (SiteSpec.shoulders) get no lane.
G4  Lane ends. `closed`: most vehicles of the last END_M metres go on in another lane, i.e. the lane ends there (an
    acceleration lane). Otherwise `open`: their tracks end, the road goes on unseen; the polyline then continues for
    EXTEND_M parallel to the reference line, so that the edge of the recording is not taken for the end of a lane. A start
    is continued backwards in the same way if some vehicle uses the lane within END_M of the start of the recorded road; a
    lane that starts later (an on-ramp) starts where its vehicles appear.
G5  Neighbours: two lanes with consecutive numbers are neighbours where both are observed and their centrelines are between
    NB_MIN and NB_MAX apart, so not across the gore of a ramp or a diverge.
G6  In MapArrays every lane is one freeway lane feature with the id FEATURE_BASE + lane, points every STATION_M (WOMD: 0.5 m)
    in the direction of travel, z = 0, no successors, not `interpolating`. A scene gets the part of the road from MAP_MARGIN
    behind its last vehicle to MAP_MARGIN ahead of its first one, which is farther than any later stage looks for a lane's
    end. Boundaries, stop signs and signals are empty.
G7  usable(): the positions of a run spread at most SPREAD_MAX (lateral_quality, stored with the road) about the centrelines of
    their lanes, and its lane spacing is within SPACING_TOL of LANE_M (12 ft). Spacing: the median over
    the pairs of neighbouring lanes (G5) of the median distance between their centrelines. Stationary
    runs 1, 2 and 6 fail the first condition: 20 s medians of single lanes wander by 1.5-6.2 m there, and part of it is a
    scale that changes by 10-20%, which no common shift repairs. The rule reads the road files only.

Scenes
S1  STEPS steps of 0.1 s from t0 on; timestamps start at 0; current_time_index = -1; no objects of interest, no tracks to
    predict; flags = 0 (FLAG_SDC_GAPS if the reference vehicle has missing steps).
S2  Tracks: the reference vehicle (sdc_track_index) and every vehicle that comes within `radius` of it at some step, sorted
    by vehicle number (= object_id), each with all its rows in the window; clip=True keeps only the states within `radius`,
    as in WOMD, which records hardly any vehicle beyond RECORD_M. A state is valid where the table has a row.
S3  xyz: table position (float32, relative to an integer origin), z = half the height; HEIGHT is nominal, the bottoms are at
    the height of the lanes. heading: the direction of the road at the vehicle (no box yaw is released); the kinematics use
    the direction of motion above 1 m/s. vel: the released speed in that direction.
S4  scenario_id = "<site>/<run>/<vehicle>/<first step>" (parse_scene_id). `extra` (not stored) holds the masks MASKS and
    the lane numbers [N, T] (-1 where invalid) and the flags large and automated [N]. touched() looks the masks up for an
    event, also from the ids and times of a stored event table.

Windows
W1  A window can start where the reference vehicle, a human-driven car, has STEPS consecutive rows without a mark (interp,
    astray, shifted), none of them typed as large. Nothing else is looked at: not the vehicle's lane, not its or any other
    vehicle's lane changes.
W2  draw_windows: cars in random order with equal chances, each at most once, the start uniform over the car's admissible
    starts; disjoint=True skips a window that overlaps one already drawn from the same run in time. The windows of the bench
    are drawn by womdcut/window_design.py.

Before the plan is frozen only the development site may be opened: load_run refuses the rows of the other sites unless
WOMD_EXTERNAL is final (womdcut/external.py) or the caller declares a structure check, which looks at no behaviour.
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from womdcut import paths
from womdcut.fphash import fp_dims_series, fp_sdc_series
from womdcut.scenario import (
    FLAG_SDC_GAPS,
    KIND_LANE,
    LANE_FREEWAY,
    SIDE_LEFT,
    SIDE_RIGHT,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    wrap_angle,
)

SPLIT = "tgsim"
ROOT = paths.DATA / "external" / "tgsim"               # released files
TABLES = paths.FAST / "external" / "tgsim" / "parquet"  # derived tables (scripts/s61_tgsim_tables.py)

STEP_S = 0.1            # s
STEPS = 200             # steps of a scene: 20 s
RECORD_M = 78.0         # m, distance from the SDC up to which WOMD records vehicles: the farthest state of a development segment
                        # lies at 77.6 m in the median, 79.9 m at the 95% quantile, 83.6 m at most (qc/tgsim_structure.py)

# rows
FLICKER_S = 2.0         # s (R5); on the development site such stays last at most 0.5 s or at least 4 s
LINEAR_TOL = 1e-5       # m, second difference of an exactly linear position (R6)
LINEAR_MIN = 10         # rows
MOVING_M = 0.1          # m per step: a vehicle slower than 1 m/s is not checked for linear motion
ASTRAY_M = 3.0          # m (R7)
LABEL_LAG_S = 2.0       # s
SHIFT_M = 1.0           # m (R8)
SHIFT_S = 1.0           # s
SHIFT_K, SHIFT_MIN = 8, 4    # vehicles
SHIFT_NEAR_M = 100.0    # m

# road
BIN_M = 5.0             # m, bins along the road
STEADY_S = 3.0          # s
CELL_MIN = 3            # vehicles
COUNT_CAP = 50.0        # vehicles of a bin that count as weight
KERNEL_VEHICLES = 150.0  # vehicles (kernel weight x vehicles, summed over bins) the smoothing kernel must hold
SIGMA_REF = 15.0        # m, narrowest kernel of the reference line
PASSES = 3              # passes of the fit of the reference line
SIGMA_LANE = 10.0       # m, narrowest kernel of a lane centreline
SIGMA_MAX = 160.0       # m
STATION_M = 0.5         # m, spacing of the stations of the reference line and of the points of a lane
CORE_SHARE = 0.05
LANE_VEHICLES = 5
END_M = 100.0           # m (G4)
EXTEND_M = 400.0        # m
BEYOND_M = 800.0        # m, straight continuation of the reference line past the recorded positions
NB_MIN, NB_MAX = 2.0, 5.5   # m, distance of neighbouring centrelines
SPREAD_MAX = 0.6        # m (G7)
LANE_M = 3.6576         # m, 12 ft, the design width of the sites' lanes
SPACING_TOL = 0.10
MAP_MARGIN = 320.0      # m, more than opportunity.CHAIN_CAP and lanechange.LANE_END_S
FEATURE_BASE = 100
HEIGHT = {False: 1.5, True: 3.5}     # m, nominal heights of cars and large vehicles (never measured)

COLUMNS = ("run", "vehicle", "step", "x", "y", "s", "d", "label", "lane", "length", "width", "large", "automated", "speed",
           "interp", "astray", "shifted", "flicker", "typed_large")
MASKS = ("interp", "astray", "shifted", "flicker")


@dataclass(frozen=True)
class SiteSpec:
    """What the documentation of one site says (data dictionaries; FHWA-JPO-24-133, pp. 36-38)."""

    site: str                              # dataset id on data.transportation.gov, the name of the CSV file
    name: str
    orders: tuple[tuple[int, ...], ...]    # lane labels from the RIGHTMOST to the LEFTMOST lane, one tuple per label set
    rows: int | None = None                # data rows of the released file (checked on reading)
    hidden_axis: str = "x"                 # released axis of the ranges below
    hidden: tuple[tuple[tuple[int, ...], tuple[tuple[float, float], ...]], ...] = ()   # (runs, ranges): no camera view (R6)
    shoulders: tuple[int, ...] = ()        # labels that are not lanes
    speed_limit_mph: float = float("nan")

    def hidden_ranges(self, run: int) -> tuple[tuple[float, float], ...]:
        return tuple(r for runs, ranges in self.hidden if run in runs for r in ranges)


_NORTH, _SOUTH = (6, 5, 4, 3, 2), (-6, -5, -4, -3, -2)      # I-294: 6 / -6 is the auxiliary lane on the right
_URBAN = (6, 5, 4, 3, 2, 1)                                 # I-90/I-94: 1 is the innermost lane
SITES = {s.site: s for s in (
    SiteSpec("7zjf-a4zf", "I-294 L1", (_NORTH, _SOUTH), 1_024_281, "x", (
        ((1,), ((2130, 2170), (3330, 3370), (3730, 3770))),
        ((3, 7, 9, 11, 19, 21), ((1530, 1570), (2730, 2770), (3130, 3170))),
        ((8, 18, 20), ((1760, 1800), (2160, 2200), (3360, 3400))))),
    SiteSpec("tpsq-zrwa", "I-294 L2", (_NORTH, _SOUTH), 137_928),
    SiteSpec("6a6e-vfvi", "I-90/I-94 moving", (_URBAN,), 1_784_748, speed_limit_mph=55.0),
    SiteSpec("9uas-hf8b", "I-90/I-94 stationary", (_URBAN, (15, 14, 13, 12, 11, 10)), 4_023_022, speed_limit_mph=55.0),
    # travel is down the image: -5 is the right lane, -2 the ramp that merges from the left, -1 its shoulder
    SiteSpec("97n2-kuqi", "I-395", ((-6, -5, -4, -3, -2, -1),), 4_323_461, "y",
             (((1,), ((200, 235), (380, 395), (555, 585))),), shoulders=(-1,)),
)}
DEV_SITE = "6a6e-vfvi"       # the only site opened before the freeze (prereg/EXTERNAL_PLAN.md)


# ---- released rows ------------------------------------------------------------------------------

_LARGE = {"small-vehicle": False, "large-vehicle": True, "1": False, "2": True, "3": True, "4": False}


def read_csv(path: Path, spec: SiteSpec, chunk: int = 500_000) -> pd.DataFrame:
    """The released rows of one site, typed, in file order: run, vehicle, step, x, y (RELEASED image coordinates), label,
    length, width, large, automated, speed. Raises if the number of rows is not spec.rows, a time is off the 0.1 s grid or
    a vehicle type is unknown."""
    parts = []
    for raw in pd.read_csv(path, thousands=",", chunksize=chunk):
        raw.columns = [c.lower() for c in raw.columns]
        tenths = raw["time"].to_numpy(float) * 10.0
        step = np.rint(tenths)
        if np.abs(tenths - step).max() > 1e-6:
            raise ValueError(f"{path}: times off the 0.1 s grid")
        kind = raw["type_most_common"].astype(str)
        if not kind.isin(_LARGE).all():
            raise ValueError(f"{path}: unknown vehicle type {sorted(set(kind) - set(_LARGE))}")
        flag = next((c for c in ("acc", "av") if c in raw), None)
        parts.append(pd.DataFrame({
            "run": (raw["run_index"] if "run_index" in raw else pd.Series(1, index=raw.index)).astype(np.int16),
            "vehicle": raw["id"].astype(np.int32), "step": step.astype(np.int32),
            "x": raw["xloc_kf"].astype(np.float64), "y": raw["yloc_kf"].astype(np.float64),
            "label": raw["lane_kf"].astype(np.int8), "length": raw["length_smoothed"].astype(np.float32),
            "width": raw["width_smoothed"].astype(np.float32), "large": kind.map(_LARGE).astype(bool),
            "automated": raw[flag].astype(str).str.lower().eq("yes") if flag else kind.eq("4"),
            "speed": raw["speed_kf"].astype(np.float32)}))
    d = pd.concat(parts, ignore_index=True)
    if spec.rows is not None and len(d) != spec.rows:
        raise ValueError(f"{path}: {len(d)} rows, expected {spec.rows}")
    return d


def starts(vehicle: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For rows sorted by (vehicle, step): True at the first row of each vehicle, and True at each row that does not follow
    its predecessor by exactly one step (the first rows included)."""
    first = np.ones(vehicle.size, dtype=bool)
    first[1:] = vehicle[1:] != vehicle[:-1]
    new = first.copy()
    new[1:] |= np.diff(step) != 1
    return first, new


def remove_flicker(first: np.ndarray, step: np.ndarray, lane: np.ndarray, max_s: float = FLICKER_S) -> np.ndarray:
    """Lane numbers without flicker (R5), for rows sorted by (vehicle, step) with `first` from starts(). Within a vehicle, the
    shortest stay of at most `max_s` that lies between two stays in one other lane takes that lane; repeated until none is
    left. The first and the last stay of a vehicle never change."""
    out = lane.copy()
    begin = first.copy()
    begin[1:] |= lane[1:] != lane[:-1]
    a = np.flatnonzero(begin)                                    # first row of each stay
    z = np.append(a[1:], lane.size) - 1                          # last row of each stay
    owner = np.cumsum(first)[a]
    dur = (step[z] - step[a] + 1) * STEP_S
    inner = np.flatnonzero((owner[1:-1] == owner[:-2]) & (owner[1:-1] == owner[2:]) & (lane[a[:-2]] == lane[a[2:]])
                           & (dur[1:-1] <= max_s + 1e-9)) + 1
    for v in np.unique(owner[inner]):
        rows = np.flatnonzero(owner == v)
        stays = [[int(lane[a[i]]), int(a[i]), int(z[i])] for i in rows]
        while True:
            short = [(step[q[2]] - step[q[1]], i) for i, q in enumerate(stays[1:-1], start=1)
                     if stays[i - 1][0] == stays[i + 1][0] and (step[q[2]] - step[q[1]] + 1) * STEP_S <= max_s + 1e-9]
            if not short:
                break
            i = min(short)[1]
            out[stays[i][1]:stays[i][2] + 1] = stays[i - 1][0]
            stays[i - 1:i + 2] = [[stays[i - 1][0], stays[i - 1][1], stays[i + 1][2]]]
    return out


def linear_stretches(new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rows in stretches of at least LINEAR_MIN rows in which the position of a moving vehicle is exactly linear in time
    (R6): both second differences, centred on the row, are at most LINEAR_TOL. `new` from starts()."""
    dx, dy = np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan)
    dx[new] = dy[new] = np.nan
    with np.errstate(invalid="ignore"):
        flat = (np.abs(np.diff(dx, append=np.nan)) <= LINEAR_TOL) & (np.abs(np.diff(dy, append=np.nan)) <= LINEAR_TOL) \
            & (np.hypot(dx, dy) >= MOVING_M)
    begin = flat & ~np.append(False, flat[:-1])
    number = np.cumsum(begin) * flat                             # 0 outside; a break cannot lie inside: dx is NaN there
    return flat & (np.bincount(number)[number] >= LINEAR_MIN)


def clean(raw: pd.DataFrame, spec: SiteSpec) -> tuple[pd.DataFrame, dict]:
    """Rows of read_csv after R1, R2, R5, R6 and R9, sorted by (run, vehicle, step), positions still as released, and counts of
    what was done. Raises on labels outside the documented sets and on doubled rows that disagree about the position."""
    n = {"rows": len(raw)}
    d = raw[np.isfinite(raw["x"].to_numpy()) & np.isfinite(raw["y"].to_numpy())]
    n["without_position"] = n["rows"] - len(d)
    # of doubled rows the first one is kept: the larger speed; the larger box is filled in below
    d = d.sort_values(["run", "vehicle", "step", "speed"], ascending=[True, True, True, False], kind="stable")
    key = ["run", "vehicle", "step"]
    double = d.duplicated(key, keep=False)
    n["doubled"] = int(d.duplicated(key).sum())
    if n["doubled"]:
        g = d[double].groupby(key)
        if (g[["x", "y", "label"]].nunique() > 1).any(axis=None):
            raise ValueError(f"{spec.site}: rows of one vehicle and step at different positions")
        box = g[["length", "width", "large"]].transform("max")
        for c in box:
            d.loc[double, c] = box[c]
        d = d[~d.duplicated(key)]
    d = d.reset_index(drop=True)
    d["typed_large"] = d["large"]
    d["large"] = d.groupby(["run", "vehicle"])["large"].transform("mean").to_numpy() > 0.5
    number = np.zeros(len(d), dtype=np.int8)
    interp, flicker = np.zeros(len(d), dtype=bool), np.zeros(len(d), dtype=bool)
    n["interp_published"] = n["interp_linear"] = 0
    for run, idx in d.groupby("run").indices.items():
        r = d.iloc[idx]
        order = lane_order(np.unique(r["label"]), spec)
        first, new = starts(r["vehicle"].to_numpy(), r["step"].to_numpy())
        lane = np.array([order.index(k) if k in order else -1 for k in range(-128, 128)], dtype=np.int8)[
            r["label"].to_numpy().astype(int) + 128]
        number[idx] = remove_flicker(first, r["step"].to_numpy(), lane)
        pos = r[spec.hidden_axis].to_numpy()
        hidden = np.zeros(len(r), dtype=bool)
        for lo, hi in spec.hidden_ranges(int(run)):
            hidden |= (pos >= lo) & (pos <= hi)
        linear = linear_stretches(new, r["x"].to_numpy(), r["y"].to_numpy())
        n["interp_published"] += int(hidden.sum())
        n["interp_linear"] += int((linear & ~hidden).sum())
        interp[idx] = hidden | linear
        flicker[idx] = number[idx] != lane
    d["lane"], d["interp"], d["flicker"] = number, interp, flicker
    n["flicker"] = int(flicker.sum())
    n["kept"] = len(d)
    return d, n


def lane_order(labels: Iterable[int], spec: SiteSpec) -> tuple[int, ...]:
    """The documented order (right to left) that contains all of `labels`."""
    have = {int(v) for v in labels}
    for order in spec.orders:
        if have <= set(order):
            return order
    raise ValueError(f"{spec.site}: lane labels {sorted(have)} fit none of the documented sets")


# ---- road geometry ------------------------------------------------------------------------------

@dataclass
class Lane:
    """One lane of a run. Its polyline covers the stations first .. first + len(d) - 1 of the reference line."""

    lane: int                # number counted from the right (R5)
    label: int
    first: int               # station of the first point
    d: np.ndarray            # float64  offset of the centreline from the reference line at each station, m, left positive
    seen: tuple[int, int]    # first and last station where the lane is observed (G3)
    end: str                 # "open" or "closed" (G4)

    @property
    def last(self) -> int:
        return self.first + self.d.size - 1


@dataclass
class Road:
    """Reference line and lanes of one run, in the ground frame of the table (R3). Station j is at s = s0 + j STATION_M."""

    site: str
    run: int
    mirrored: bool           # the released coordinates are a mirror image of the road
    s0: float
    xy: np.ndarray           # float64 [J, 2]  stations of the reference line, in the direction of travel
    lanes: list[Lane]        # by number, i.e. from right to left
    speed_limit_mph: float = float("nan")
    spread_m: float = float("nan")              # lateral_quality of the run's rows (G7)
    heading: np.ndarray = field(init=False)     # float64 [J]  rad, continuous along the line

    def __post_init__(self) -> None:
        t = np.gradient(self.xy, STATION_M, axis=0)
        self.heading = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))

    @property
    def s(self) -> np.ndarray:
        return self.s0 + STATION_M * np.arange(self.xy.shape[0])

    def station(self, s) -> np.ndarray:
        """Nearest station of arc length s, clipped to the line."""
        return np.clip(np.rint((np.asarray(s) - self.s0) / STATION_M), 0, self.xy.shape[0] - 1).astype(np.int64)

    def lane(self, number: int) -> Lane | None:
        return next((q for q in self.lanes if q.lane == number), None)

    def heading_at(self, s) -> np.ndarray:
        return np.interp(s, self.s, self.heading)

    def project(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(s, d) of ground positions. The foot point is found by Newton steps from the station nearest along the chord of the
        line, so the line must not turn by 90 degrees or more against its chord (true of every site)."""
        chord = self.xy[-1] - self.xy[0]
        chord = chord / np.hypot(*chord)
        grid = self.s
        s = np.interp(np.asarray(x) * chord[0] + np.asarray(y) * chord[1], self.xy @ chord, grid)
        for _ in range(8):
            h = np.interp(s, grid, self.heading)
            step = (x - np.interp(s, grid, self.xy[:, 0])) * np.cos(h) + (y - np.interp(s, grid, self.xy[:, 1])) * np.sin(h)
            s = np.clip(s + step, grid[0], grid[-1])
            if np.abs(step).max(initial=0.0) < 1e-6:
                break
        h = np.interp(s, grid, self.heading)
        return s, (y - np.interp(s, grid, self.xy[:, 1])) * np.cos(h) - (x - np.interp(s, grid, self.xy[:, 0])) * np.sin(h)

    def lane_offset(self, number: int, s) -> np.ndarray:
        """Offset d of a lane's centreline at s; NaN beyond the lane's polyline or without such a lane."""
        s = np.asarray(s, dtype=np.float64)
        q = self.lane(number)
        if q is None:
            return np.full(s.shape, np.nan)
        return np.interp(s, self.s0 + STATION_M * np.arange(q.first, q.last + 1), q.d, left=np.nan, right=np.nan)

    def points(self, q: Lane, a: int, b: int) -> np.ndarray:
        """Centreline points [b - a + 1, 2] of lane q at the stations a .. b."""
        h, d = self.heading[a:b + 1], q.d[a - q.first:b - q.first + 1]
        return self.xy[a:b + 1] + d[:, None] * np.stack([-np.sin(h), np.cos(h)], axis=-1)

    def shared(self, right: Lane, left: Lane) -> list[tuple[int, int]]:
        """Station ranges (inclusive) in which two lanes with consecutive numbers are neighbours (G5)."""
        a, b = max(right.seen[0], left.seen[0]), min(right.seen[1], left.seen[1])
        if left.lane != right.lane + 1 or b <= a:
            return []
        gap = left.d[a - left.first:b - left.first + 1] - right.d[a - right.first:b - right.first + 1]
        ok = np.concatenate([[False], (gap >= NB_MIN) & (gap <= NB_MAX), [False]])
        edge = np.flatnonzero(np.diff(ok.astype(np.int8)))
        return [(a + int(i), a + int(j) - 1) for i, j in zip(edge[::2], edge[1::2], strict=True) if j - i > 1]

    def spacing_m(self) -> float:
        """Lane spacing of the run (G7), NaN without two neighbouring lanes."""
        each = []
        for right, left in zip(self.lanes[:-1], self.lanes[1:], strict=True):
            gap = [left.d[a - left.first:b - left.first + 1] - right.d[a - right.first:b - right.first + 1]
                   for a, b in self.shared(right, left)]
            if gap:
                each.append(np.median(np.concatenate(gap)))
        return float(np.median(each)) if each else float("nan")

    def map_arrays(self, s_from: float, s_to: float, origin: np.ndarray) -> MapArrays:
        """The road between two arc lengths as MapArrays relative to `origin` (G6)."""
        lo, hi = (int(v) for v in self.station([s_from, s_to]))
        cut = [(q, max(q.first, lo), min(q.last, hi)) for q in self.lanes]
        cut = [(q, a, b) for q, a, b in cut if b > a]
        n_pts = np.array([b - a + 1 for _, a, b in cut], dtype=np.int32)
        pts = [np.column_stack([self.points(q, a, b) - origin[:2], np.zeros(b - a + 1)]) for q, a, b in cut]
        nb = []            # (owner, side, neighbour, own range, neighbour's range)
        for i, (r, ra, rb) in enumerate(cut):
            for j, (l_, la, lb) in enumerate(cut):
                for a, b in self.shared(r, l_):
                    a, b = max(a, ra, la), min(b, rb, lb)
                    if b > a:
                        nb.append((i, SIDE_LEFT, j, a - ra, b - ra, a - la, b - la))
                        nb.append((j, SIDE_RIGHT, i, a - la, b - la, a - ra, b - ra))
        nb.sort()
        col = np.array(nb, dtype=np.int64).reshape(-1, 7).T
        ids = np.array([FEATURE_BASE + q.lane for q, _, _ in cut], dtype=np.int64)
        n = len(cut)
        none = {k: np.zeros(0, dtype=k) for k in (np.int32, np.int64, np.uint8, np.uint16)}
        return MapArrays(
            feat_id=ids, kind=np.full(n, KIND_LANE, dtype=np.uint8), subtype=np.full(n, LANE_FREEWAY, dtype=np.uint8),
            speed_limit_mph=np.full(n, self.speed_limit_mph, dtype=np.float32), interpolating=np.zeros(n, dtype=bool),
            pt_start=(np.cumsum(n_pts) - n_pts).astype(np.int32), n_pts=n_pts,
            points=np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 3), dtype=np.float32),
            entry_ptr=np.zeros(n + 1, dtype=np.int32), entry_ids=none[np.int64],
            exit_ptr=np.zeros(n + 1, dtype=np.int32), exit_ids=none[np.int64],
            nb_lane=col[0].astype(np.int32), nb_side=col[1].astype(np.uint8), nb_feat_id=ids[col[2]],
            nb_self_start=col[3].astype(np.int32), nb_self_end=col[4].astype(np.int32),
            nb_nbr_start=col[5].astype(np.int32), nb_nbr_end=col[6].astype(np.int32),
            nb_bnd_ptr=np.zeros(col.shape[1] + 1, dtype=np.int32), nbb_start=none[np.int32], nbb_end=none[np.int32],
            nbb_feat_id=none[np.int64], nbb_type=none[np.uint8],
            lb_lane=none[np.int32], lb_side=none[np.uint8], lb_start=none[np.int32], lb_end=none[np.int32],
            lb_feat_id=none[np.int64], lb_type=none[np.uint8],
            ss_feat=none[np.int32], ss_lane_ptr=np.zeros(1, dtype=np.int32), ss_lane_ids=none[np.int64],
            sig_t=none[np.uint16], sig_lane=none[np.int64], sig_state=none[np.uint8],
            sig_stop_xy=np.zeros((0, 2), dtype=np.float32))


def orientation(x: np.ndarray, y: np.ndarray, new: np.ndarray, lane: np.ndarray) -> tuple[np.ndarray, bool]:
    """(unit vector of the mean direction of travel in the ground frame, mirrored) of one run, from RELEASED positions (R3).

    `new` from starts(), `lane` the lane numbers from right to left. Within 10 m stretches along the road the lanes'
    numbers must grow to the left; if they grow to the right in the frame (x, -y), the released image is a mirror image."""
    dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
    move = np.array([dx[~new].sum(), dy[~new].sum()])
    move /= np.hypot(*move)
    along = x * move[0] + y * move[1]
    left = -move[0] * y + move[1] * x                            # offset to the left of travel in the frame (x, -y)
    b = ((along - along.min()) // 10.0).astype(np.int64)
    n = np.maximum(np.bincount(b), 1)
    num = lane.astype(np.float64)
    grows = ((num - (np.bincount(b, num) / n)[b]) * (left - (np.bincount(b, left) / n)[b])).sum()
    mirrored = bool(grows < 0.0)
    return np.array([move[0], move[1] if mirrored else -move[1]]), mirrored


def _steady(first: np.ndarray, step: np.ndarray, lane: np.ndarray) -> np.ndarray:
    """True for rows more than STEADY_S away from every change of lane of the same vehicle (sorted rows)."""
    n = lane.size
    idx = np.arange(n)
    change = np.append(False, lane[1:] != lane[:-1]) & ~first    # the first row in the new lane
    begin = np.maximum.accumulate(np.where(first, idx, 0))
    last = np.append(first[1:], True)
    end = np.minimum.accumulate(np.where(last, idx, n - 1)[::-1])[::-1]
    before = np.maximum.accumulate(np.where(change, idx, -1))
    after = np.minimum.accumulate(np.where(change, idx, n)[::-1])[::-1]
    far = STEADY_S / STEP_S
    near = (before >= begin) & (step - step[np.maximum(before, 0)] <= far)
    near |= (after <= end) & (step[np.minimum(after, n - 1)] - step <= far)
    return ~near


def _cells(lane: np.ndarray, b: np.ndarray, vehicle: np.ndarray, value: np.ndarray, shape: tuple[int, int]
           ) -> tuple[np.ndarray, np.ndarray]:
    """(median over vehicles of a vehicle's mean value, number of vehicles) per lane and bin [L, B]; NaN / 0 if empty."""
    _, v = np.unique(vehicle, return_inverse=True)
    n_v = int(v.max(initial=0)) + 1
    key, inv = np.unique((lane.astype(np.int64) * shape[1] + b) * n_v + v, return_inverse=True)
    mean = np.bincount(inv, value) / np.bincount(inv)
    cell = key // n_v
    order = np.lexsort((mean, cell))
    cell, mean = cell[order], mean[order]
    at = np.flatnonzero(np.append(True, cell[1:] != cell[:-1])) if cell.size else np.zeros(0, dtype=np.int64)
    n = np.diff(np.append(at, cell.size))
    med, count = np.full(shape[0] * shape[1], np.nan), np.zeros(shape[0] * shape[1])
    med[cell[at]] = 0.5 * (mean[at + (n - 1) // 2] + mean[at + n // 2])
    count[cell[at]] = n
    return med.reshape(shape), count.reshape(shape)


def _weighted_median(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted (lower) median over the rows of v [R, C] for each column; NaN where a column has no weight."""
    order = np.argsort(np.where(w > 0, v, np.inf), axis=0)
    c = np.cumsum(np.take_along_axis(w, order, axis=0), axis=0)
    pick = np.argmax(c >= 0.5 * c[-1], axis=0)
    out = np.take_along_axis(np.take_along_axis(v, order, axis=0), pick[None, :], axis=0)[0]
    return np.where(c[-1] > 0, out, np.nan)


def _common_shape(med: np.ndarray, count: np.ndarray) -> np.ndarray:
    """What the lanes [L, B] have in common (G1): f of med[l, b] ~ f[b] + offset[l], fitted with weighted medians."""
    w = np.minimum(count, COUNT_CAP)
    v = np.where(w > 0, med, 0.0)
    share = w / np.maximum(w.sum(axis=0), 1e-12)
    rhs = (w * v).sum(axis=1) - share @ (w * v).sum(axis=0)
    offset = np.linalg.lstsq(np.diag(w.sum(axis=1)) - share @ w.T, rhs, rcond=1e-9)[0]       # least squares to start with
    offset -= offset.mean()                                      # f is free up to a constant
    f = np.full(med.shape[1], np.nan)
    for _ in range(50):
        f = _weighted_median(med - offset[:, None], w)
        f0 = np.where(np.isfinite(f), f, 0.0)
        offset = _weighted_median((med - f0).T, w.T)
        offset = np.where(np.isfinite(offset), offset, 0.0)
    return f


def _smooth(at: np.ndarray, x: np.ndarray, v: np.ndarray, count: np.ndarray, narrowest: float) -> np.ndarray:
    """Local linear regression of v on x at the points `at`, weights = vehicles per bin. The standard deviation of the Gaussian
    kernel is, at each point, the smallest one from `narrowest` to SIGMA_MAX that holds KERNEL_VEHICLES vehicles."""
    w = np.minimum(count, COUNT_CAP)
    dx = x[None, :] - at[:, None]
    grid = np.geomspace(narrowest, SIGMA_MAX, 16)
    held = np.stack([(np.exp(-0.5 * (dx / g) ** 2) * w).sum(axis=1) for g in grid])          # grows with the width
    sigma = np.exp([np.interp(KERNEL_VEHICLES, held[:, i], np.log(grid)) for i in range(at.size)])
    # subtracting the nearest bin's exponent keeps the weights finite far from every bin
    e = -0.5 * (dx / sigma[:, None]) ** 2
    k = np.exp(e - e.max(axis=1, keepdims=True)) * w
    s0, s1, s2 = k.sum(1), (k * dx).sum(1), (k * dx * dx).sum(1)
    t0, t1 = (k * v).sum(1), (k * dx * v).sum(1)
    det = s0 * s2 - s1 * s1
    linear = det > 1e-6 * s0 * s2
    return np.where(linear, (s2 * t0 - s1 * t1) / np.where(linear, det, 1.0), t0 / s0)


def _line_through(p: np.ndarray) -> np.ndarray:
    """Points [J, 2] every STATION_M along the smooth curve through the points p [N, 2] (about BIN_M apart), continued straight
    for BEYOND_M at both ends; a Gaussian of BIN_M along the line rounds off the two joints."""
    q = np.append(0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T)))
    curve = CubicSpline(q, p)(np.linspace(0.0, q[-1], max(2, int(q[-1] / 0.25)))) if len(p) > 2 else p
    k = min(4, len(p) - 1)
    ends = []
    for tip, inner in ((p[0], p[k]), (p[-1], p[-1 - k])):
        ends.append(tip + np.outer([1.0, 0.0], (tip - inner) / np.hypot(*(tip - inner)) * BEYOND_M))
    line = np.concatenate([ends[0][:1], curve, ends[1][:1]])
    for _ in range(2):                                           # equal steps, smooth, equal steps
        s = np.append(0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T)))
        at = np.arange(0.0, s[-1], STATION_M)
        even = np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])
        line = gaussian_filter1d(even, BIN_M / STATION_M, axis=0, mode="nearest")
    return even


def _bend(along: np.ndarray, across: np.ndarray, vehicle: np.ndarray, lane: np.ndarray, n_lanes: int
          ) -> tuple[np.ndarray, np.ndarray]:
    """(bin centres, smoothed common shape of the lanes across the direction `along`) of steady rows (G1)."""
    start = float(along.min())
    b = ((along - start) // BIN_M).astype(np.int64)
    med, count = _cells(lane, b, vehicle, across, (n_lanes, int(b.max()) + 1))
    common = _common_shape(med, count)
    has = np.isfinite(common)
    at = start + BIN_M * (np.arange(common.size) + 0.5)
    return at, _smooth(at, at[has], common[has], count.sum(axis=0)[has], SIGMA_REF)


def fit_road(rows: pd.DataFrame, spec: SiteSpec, run: int) -> Road:
    """Road of one run from its rows of clean() (sorted by vehicle and step, RELEASED coordinates); see G1-G5."""
    vehicle, step, lane = (rows[c].to_numpy() for c in ("vehicle", "step", "lane"))
    first, new = starts(vehicle, step)
    e, mirrored = orientation(rows["x"].to_numpy(), rows["y"].to_numpy(), new, lane)
    x, y = rows["x"].to_numpy(), rows["y"].to_numpy() * (1.0 if mirrored else -1.0)
    use = _steady(first, step, lane) & ~rows["interp"].to_numpy()
    if not use.any():
        raise ValueError(f"{spec.site} run {run}: no row to fit the road to")
    n_lanes = max(len(o) for o in spec.orders)
    at, line = _bend((x * e[0] + y * e[1])[use], (e[0] * y - e[1] * x)[use], vehicle[use], lane[use], n_lanes)
    if at.size < 2:
        raise ValueError(f"{spec.site} run {run}: the recorded road is shorter than {2 * BIN_M} m")
    road = Road(spec.site, int(run), mirrored, 0.0,
                _line_through(np.column_stack([at * e[0] - line * e[1], at * e[1] + line * e[0]])), [], spec.speed_limit_mph)
    for _ in range(PASSES - 1):      # again beside the line found: what is left of the bends, and the error of smoothing it, shrinks
        s, d = road.project(x[use], y[use])
        at, line = _bend(s, d, vehicle[use], lane[use], n_lanes)
        h = road.heading_at(at)
        foot = np.column_stack([np.interp(at, road.s, road.xy[:, i]) for i in (0, 1)])
        road = replace(road, xy=_line_through(foot + line[:, None] * np.column_stack([-np.sin(h), np.cos(h)])))
    s, d = road.project(x, y)
    road.s0 -= float(s.min())                                    # s = 0 at the first recorded position
    s -= float(s.min())
    road.lanes = _fit_lanes(road, s, d, rows, use, first, spec)
    return road


def _fit_lanes(road: Road, s: np.ndarray, d: np.ndarray, rows: pd.DataFrame, use: np.ndarray, first: np.ndarray,
               spec: SiteSpec) -> list[Lane]:
    """Centrelines, observed ranges and ends of the lanes (G2-G4). `use`: the steady, observed rows."""
    vehicle, lane = rows["vehicle"].to_numpy(), rows["lane"].to_numpy()
    order = lane_order(np.unique(rows["label"]), spec)
    n_bins = int(s.max() // BIN_M) + 1
    b = (s // BIN_M).astype(np.int64)
    steady = _cells(lane[use], b[use], vehicle[use], d[use], (len(order), n_bins))
    every = _cells(lane, b, vehicle, d, (len(order), n_bins))
    mid = BIN_M * (np.arange(n_bins) + 0.5)
    core: dict[int, tuple[int, int]] = {}
    for k in range(len(order)):
        if order[k] in spec.shoulders or np.unique(vehicle[lane == k]).size < LANE_VEHICLES:
            continue
        n = every[1][k]
        there = np.flatnonzero(n >= max(1.0, CORE_SHARE * np.quantile(n[n > 0], 0.9)))
        core[k] = (int(there[0]), int(there[-1]))
    if not core:
        raise ValueError(f"{road.site} run {road.run}: no lane has {LANE_VEHICLES} vehicles")
    road_start = min(a for a, _ in core.values())
    out = []
    for k, (a, z) in core.items():
        med, count = steady if (steady[1][k] >= CELL_MIN).sum() >= 2 else every
        good = np.flatnonzero(count[k] >= CELL_MIN)
        good = good if good.size >= 2 else np.flatnonzero(count[k] > 0)
        # beyond the bins that have enough vehicles the offset of the last one is kept, not the slope
        curve = _smooth(np.clip(mid[a:z + 1], mid[good[0]], mid[good[-1]]), mid[good], med[k][good], count[k][good], SIGMA_LANE)
        end = "closed" if _goes_on(s, lane, first, k, BIN_M * (z + 1)) else "open"
        ja, jz = int(road.station(BIN_M * a)), int(road.station(BIN_M * (z + 1)))
        far = int(EXTEND_M / STATION_M)
        fa = max(0, ja - far) if s[lane == k].min() <= BIN_M * road_start + END_M else ja
        fz = min(road.xy.shape[0] - 1, jz + far) if end == "open" else jz
        at = road.s[ja:jz + 1]
        off = CubicSpline(mid[a:z + 1], curve)(np.clip(at, mid[a], mid[z])) if z > a else np.full(at.size, curve[0])
        off = np.concatenate([np.full(ja - fa, off[0]), off, np.full(fz - jz, off[-1])])
        out.append(Lane(k, order[k], fa, off, (ja, jz), end))
    return out


def _goes_on(s: np.ndarray, lane: np.ndarray, first: np.ndarray, k: int, s_end: float) -> bool:
    """Whether most vehicles that drive in lane k on its last END_M metres before s_end go on in another lane, before END_M
    metres past s_end: the lane ends there and has to be left (G4). Rows sorted by (vehicle, step)."""
    here = np.flatnonzero((lane == k) & (s > s_end - END_M) & (s <= s_end))
    if not here.size:
        return False
    begin = first | np.append(True, lane[1:] != lane[:-1])
    stay = np.cumsum(begin) - 1
    last_row = np.append(np.flatnonzero(begin)[1:], lane.size) - 1             # of each stay
    owner = np.cumsum(first)
    final = here[np.append(owner[here[1:]] != owner[here[:-1]], True)]         # each vehicle's last row on that stretch
    out = last_row[stay[final]]                                                # the row in which it leaves the lane
    follows = np.minimum(out + 1, lane.size - 1)
    changes = (out + 1 < lane.size) & (owner[follows] == owner[out]) & (s[out] <= s_end + END_M)
    return bool(final.size >= CELL_MIN and changes.mean() > 0.5)


def residuals(lane: np.ndarray, s: np.ndarray, d: np.ndarray, road: Road) -> np.ndarray:
    """d minus the centreline of the given lanes at s, m, positive to the left; NaN where a lane has no centreline."""
    out = np.full(lane.size, np.nan)
    for q in road.lanes:
        m = lane == q.lane
        out[m] = d[m] - road.lane_offset(q.lane, s[m])
    return out


def _lane_later(first: np.ndarray, lane: np.ndarray, rows: int) -> np.ndarray:
    """Lane of the same vehicle `rows` rows later (negative: earlier), at the ends of its track that of its last (first) row."""
    idx = np.arange(lane.size)
    begin = np.maximum.accumulate(np.where(first, idx, 0))
    end = np.minimum.accumulate(np.where(np.append(first[1:], True), idx, lane.size - 1)[::-1])[::-1]
    return lane[np.clip(idx + rows, begin, end)]


def common_shift(step: np.ndarray, vehicle: np.ndarray, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Per row, the median of the residuals `e` (m, NaN = not to be used) of the nearest OTHER vehicles in the same block of
    SHIFT_S (R8); NaN where fewer than SHIFT_MIN are near. Rows in any order."""
    key, inv = np.unique((step // round(SHIFT_S / STEP_S)).astype(np.int64) << 32 | vehicle.astype(np.int64), return_inverse=True)
    use = np.isfinite(e)
    n = np.bincount(inv, use)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_e = np.bincount(inv, np.where(use, e, 0.0)) / n
    mean_s = np.bincount(inv, s) / np.bincount(inv)
    out = np.full(key.size, np.nan)
    begin = np.flatnonzero(np.append(True, np.diff(key >> 32) != 0))
    for a, b in zip(begin, np.append(begin[1:], key.size), strict=True):
        judge = a + np.flatnonzero(n[a:b] > 0)
        k = min(SHIFT_K, judge.size)
        if k < SHIFT_MIN:
            continue
        dist = np.abs(mean_s[a:b, None] - mean_s[None, judge])
        dist[judge - a, np.arange(judge.size)] = np.inf          # not the vehicle itself
        near = np.argpartition(dist, k - 1, axis=1)[:, :k]
        w = np.where(np.take_along_axis(dist, near, axis=1) <= SHIFT_NEAR_M, mean_e[judge][near], np.nan)
        enough = np.isfinite(w).sum(axis=1) >= SHIFT_MIN
        out[a:b][enough] = np.nanmedian(w[enough], axis=1)
    return out[inv]


def locate(rows: pd.DataFrame, road: Road) -> pd.DataFrame:
    """The normalised rows of one run from its rows of clean() (sorted by vehicle and step): x, y in the ground frame, s, d and the
    marks astray and shifted (R3, R4, R7, R8)."""
    x, y = rows["x"].to_numpy(), rows["y"].to_numpy() * (1.0 if road.mirrored else -1.0)
    vehicle, step, lane = (rows[c].to_numpy() for c in ("vehicle", "step", "lane"))
    s, d = road.project(x, y)
    e = residuals(lane, s, d, road)
    first, _ = starts(vehicle, step)
    lag = round(LABEL_LAG_S / STEP_S)
    off = np.fmin.reduce([np.abs(residuals(q, s, d, road)) for q in (lane, _lane_later(first, lane, lag), _lane_later(first, lane, -lag))])
    shift = common_shift(step, vehicle, s, np.where(rows["interp"], np.nan, e))
    with np.errstate(invalid="ignore"):
        return rows.assign(y=y, s=s, d=d, astray=off > ASTRAY_M, shifted=np.abs(shift) > SHIFT_M)[list(COLUMNS)]


def lateral_quality(rows: pd.DataFrame, road: Road) -> dict:
    """How well fixed lanes describe the normalised rows of one run (m), from residuals() of the observed rows: spread = robust
    standard deviation (1.4826 x median absolute deviation); drift = standard deviation over 5 s blocks of the median over
    vehicles of their mean residual in the block, i.e. movement common to all vehicles in view, which comes from the
    registration of the images; and the shares of all rows marked astray and shifted."""
    e = residuals(*(rows[c].to_numpy() for c in ("lane", "s", "d")), road)
    ok = np.isfinite(e) & ~rows["interp"].to_numpy()
    e = e[ok]
    block = pd.DataFrame({"block": rows["step"].to_numpy()[ok] // 50, "vehicle": rows["vehicle"].to_numpy()[ok], "e": e})
    common = block.groupby(["block", "vehicle"])["e"].mean().groupby("block").median()
    return {"spread_m": round(float(1.4826 * np.median(np.abs(e - np.median(e)))), 3), "drift_m": round(float(common.std()), 3),
            "astray_share": round(float(rows["astray"].mean()), 5), "shifted_share": round(float(rows["shifted"].mean()), 5)}


def usable(road: Road) -> bool:
    """Whether the bench may use the run of this road (G7)."""
    return bool(road.spread_m <= SPREAD_MAX and abs(road.spacing_m() / LANE_M - 1.0) <= SPACING_TOL)


# ---- tables -------------------------------------------------------------------------------------

def site_tables(path: Path, spec: SiteSpec) -> tuple[pd.DataFrame, list[Road], dict]:
    """Normalised table of one released file (sorted by run, step, vehicle), its roads and the counts of clean()."""
    rows, counts = clean(read_csv(path, spec), spec)
    roads, out = [], []
    for run, idx in rows.groupby("run").indices.items():
        r = rows.iloc[idx]
        roads.append(fit_road(r, spec, int(run)))
        out.append(locate(r, roads[-1]))
        roads[-1].spread_m = lateral_quality(out[-1], roads[-1])["spread_m"]
    del rows
    table = pd.concat(out, ignore_index=True).sort_values(["run", "step", "vehicle"], ignore_index=True)
    counts |= {c: int(table[c].sum()) for c in ("astray", "shifted")}
    return table, roads, counts


def table_path(site: str, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else TABLES) / f"{site}.parquet"


def road_path(site: str, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else TABLES) / f"{site}_road.parquet"


def write_tables(site: str, table: pd.DataFrame, roads: Sequence[Road], root: Path | None = None) -> tuple[Path, Path]:
    """Write <root>/<site>.parquet (the normalised table with a leading column `site`) and <root>/<site>_road.parquet (one row per
    line: the reference line of each run with lane = -1, and each lane: number, label, first station, observed stations, end;
    x, y are the points of the line, d the lane's offsets; spread_m of the run). Files are moved into place when complete."""
    out = table_path(site, root), road_path(site, root)
    paths.assert_not_in_repo(out[0])
    lines = []
    for r in roads:
        base = {"site": r.site, "run": r.run, "mirrored": r.mirrored, "s0": r.s0, "speed_limit_mph": r.speed_limit_mph,
                "spread_m": r.spread_m}
        lines.append({**base, "lane": -1, "label": 0, "first": 0, "seen_first": 0, "seen_last": r.xy.shape[0] - 1, "end": "",
                      "x": r.xy[:, 0].tolist(), "y": r.xy[:, 1].tolist(), "d": []})
        for q in r.lanes:
            p = r.points(q, q.first, q.last)
            lines.append({**base, "lane": q.lane, "label": q.label, "first": q.first, "seen_first": q.seen[0],
                          "seen_last": q.seen[1], "end": q.end, "x": p[:, 0].tolist(), "y": p[:, 1].tolist(), "d": q.d.tolist()})
    rows = pa.Table.from_pandas(table[list(COLUMNS)], preserve_index=False)
    rows = rows.add_column(0, "site", pa.DictionaryArray.from_arrays(np.zeros(len(table), dtype=np.int8), [site]))
    out[0].parent.mkdir(parents=True, exist_ok=True)
    for path, tab in zip(out, (rows, pa.Table.from_pylist(lines)), strict=True):
        tmp = path.with_name(path.name + ".tmp")
        try:
            pq.write_table(tab, tmp, compression="zstd", row_group_size=250_000)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return out


def read_roads(site: str, root: Path | None = None, run: int | None = None) -> dict[int, Road]:
    """run -> Road of a site (or of one run of it), from the file of write_tables."""
    roads: dict[int, Road] = {}
    lines = pq.read_table(road_path(site, root), filters=None if run is None else [("run", "==", int(run))]).to_pylist()
    for q in lines:
        if q["lane"] < 0:
            roads[q["run"]] = Road(q["site"], q["run"], q["mirrored"], q["s0"], np.column_stack([q["x"], q["y"]]), [],
                                   q["speed_limit_mph"], q["spread_m"])
    for q in lines:
        if q["lane"] >= 0:
            roads[q["run"]].lanes.append(Lane(q["lane"], q["label"], q["first"], np.array(q["d"]),
                                              (q["seen_first"], q["seen_last"]), q["end"]))
    return roads


@dataclass
class Run:
    """Rows of one run, sorted by (step, vehicle), as arrays of the columns COLUMNS, and its road."""

    site: str
    run: int
    road: Road
    rows: dict[str, np.ndarray]
    ptr: np.ndarray = field(init=False)      # rows of step k: ptr[k - first_step] .. ptr[k - first_step + 1]
    first_step: int = field(init=False)

    def __post_init__(self) -> None:
        step = self.rows["step"]
        if step.size == 0 or (np.diff(step) < 0).any():
            raise ValueError("rows must be sorted by step and not be empty")
        self.first_step = int(step[0])
        self.ptr = np.searchsorted(step, np.arange(self.first_step, int(step[-1]) + 2))

    @classmethod
    def from_frame(cls, table: pd.DataFrame, road: Road) -> Run:
        t = table.sort_values(["step", "vehicle"], kind="stable")
        return cls(road.site, road.run, road, {c: t[c].to_numpy() for c in COLUMNS if c != "run"})

    def between(self, step_from: int, step_to: int) -> slice:
        """Rows of the steps step_from .. step_to - 1."""
        a, b = (int(np.clip(k - self.first_step, 0, self.ptr.size - 1)) for k in (step_from, step_to))
        return slice(int(self.ptr[a]), int(self.ptr[b]))


@lru_cache(maxsize=2)
def load_run(site: str, run: int, root: Path | None = None, *, steps: tuple[int, int] | None = None, structure: bool = False) -> Run:
    """Rows and road of one run from the stored tables, or only the rows of steps[0] .. steps[1] - 1 (the last two results are kept
    in memory; do not modify them). PermissionError for a site that is not open yet (module docstring), unless the caller
    says that it checks the structure of the data only (`structure`)."""
    if site in SITES and site != DEV_SITE and not structure and os.environ.get("WOMD_EXTERNAL") != "final":
        raise PermissionError(f"{site} may be read by the final run only (WOMD_EXTERNAL=final, womdcut/external.py)")
    want = [("run", "==", int(run))] + ([("step", ">=", int(steps[0])), ("step", "<", int(steps[1]))] if steps else [])
    t = pq.read_table(table_path(site, root), filters=want).to_pandas()
    if t.empty:
        raise KeyError(f"{site} has no rows of run {run}")
    return Run.from_frame(t, read_roads(site, root, run)[int(run)])


# ---- scenes -------------------------------------------------------------------------------------

def to_step(t: float) -> int:
    """Step of a time on the 0.1 s grid; ValueError off the grid."""
    k = round(t / STEP_S)
    if abs(t / STEP_S - k) > 1e-6:
        raise ValueError(f"{t} s is not on the 0.1 s grid")
    return int(k)


def scene_id(site: str, run: int, vehicle: int, step0: int) -> str:
    return f"{site}/{int(run)}/{int(vehicle)}/{int(step0)}"


def parse_scene_id(scenario_id: str) -> tuple[str, int, int, int]:
    """(site, run, vehicle, first step) of a scene."""
    site, run, vehicle, step0 = scenario_id.split("/")
    return site, int(run), int(vehicle), int(step0)


def build_scene(site: str, run: int, vehicle: int, t0: float, *, radius: float = RECORD_M, clip: bool = False,
                shard: int = 0, rec: int = 0, root: Path | None = None) -> ScenarioArrays:
    """The 20 s from t0 (seconds of the run) on around one vehicle, which becomes the reference track (S1-S4)."""
    return scene(load_run(site, run, root), vehicle, t0, radius=radius, clip=clip, shard=shard, rec=rec)


def scene(r: Run, vehicle: int, t0: float, *, radius: float = RECORD_M, clip: bool = False, shard: int = 0,
          rec: int = 0) -> ScenarioArrays:
    """build_scene for a run in memory. KeyError if the vehicle has no row in the window."""
    step0 = to_step(t0)
    sl = r.between(step0, step0 + STEPS)
    row = {c: v[sl] for c, v in r.rows.items()}
    k = row["step"] - step0
    mine = row["vehicle"] == vehicle
    if not mine.any():
        raise KeyError(f"vehicle {vehicle} has no row in {scene_id(r.site, r.run, vehicle, step0)}")
    ref = np.full((STEPS, 2), np.nan)
    ref[k[mine]] = np.column_stack([row["x"][mine], row["y"][mine]])
    with np.errstate(invalid="ignore"):                          # NaN where the reference vehicle has no row
        near = np.hypot(row["x"] - ref[k, 0], row["y"] - ref[k, 1]) <= radius
    ids = np.unique(row["vehicle"][near | mine])
    keep = np.isin(row["vehicle"], ids) & (near | mine if clip else True)
    row, k = {c: v[keep] for c, v in row.items()}, k[keep]
    i = np.searchsorted(ids, row["vehicle"])
    shape = (ids.size, STEPS)

    def grid(value, dtype, empty) -> np.ndarray:
        out = np.full(shape, empty, dtype=dtype)
        out[i, k] = value
        return out

    valid = grid(True, bool, False)
    sdc = int(np.searchsorted(ids, vehicle))
    origin = np.append(np.floor(np.nanmean(ref, axis=0)), 0.0)
    height = np.where(row["large"], HEIGHT[True], HEIGHT[False])
    heading = r.road.heading_at(row["s"])
    size = np.stack([grid(v, np.float32, np.nan) for v in (row["length"], row["width"], height)], axis=-1)
    absolute = np.stack([grid(row[c], np.float64, np.nan) for c in ("x", "y")], axis=-1)
    large, automated = np.zeros(ids.size, dtype=bool), np.zeros(ids.size, dtype=bool)
    large[i], automated[i] = row["large"], row["automated"]
    return ScenarioArrays(
        uid=make_uid(SPLIT, shard, rec), scenario_id=scene_id(r.site, r.run, vehicle, step0), split=SPLIT, shard=shard,
        rec=rec, timestamps=np.arange(STEPS) * STEP_S, current_time_index=-1, sdc_track_index=sdc,
        objects_of_interest=np.zeros(0, np.int32), ttp_index=np.zeros(0, np.int32), ttp_difficulty=np.zeros(0, np.int32),
        origin=origin, object_id=ids.astype(np.int32), object_type=np.full(ids.size, TYPE_VEHICLE, dtype=np.uint8),
        valid=valid,
        xyz=np.stack([grid(row["x"] - origin[0], np.float32, np.nan), grid(row["y"] - origin[1], np.float32, np.nan),
                      grid(0.5 * height, np.float32, np.nan)], axis=-1),
        size=size, heading=grid(wrap32(heading), np.float32, np.nan),
        vel=np.stack([grid(row["speed"] * np.cos(heading), np.float32, np.nan),
                      grid(row["speed"] * np.sin(heading), np.float32, np.nan)], axis=-1),
        fp_sdc=fp_sdc_series(absolute[sdc, :, 0], absolute[sdc, :, 1], valid[sdc]),
        fp_dims=fp_dims_series(size, valid, np.ones(ids.size, dtype=bool)),
        flags=0 if valid[sdc].all() else FLAG_SDC_GAPS,
        map=r.road.map_arrays(row["s"].min() - MAP_MARGIN, row["s"].max() + MAP_MARGIN, origin),
        extra={**{c: grid(row[c], bool, False) for c in MASKS}, "lane": grid(row["lane"], np.int8, -1), "large": large,
               "automated": automated})


def wrap32(angle: np.ndarray) -> np.ndarray:
    """Angle as float32 in [-pi, pi): float32 rounding of a value just below pi must not give pi."""
    a = wrap_angle(angle).astype(np.float32)
    return np.where(a >= np.float32(math.pi), np.float32(-math.pi), a)


def touched(r: Run, vehicles: Iterable[int], t_from: float, t_to: float) -> dict[str, bool]:
    """For each mask of MASKS, whether one of `vehicles` has a marked row between the times t_from and t_to of the run (s,
    both included). Events for which this is true are dropped (prereg/EXTERNAL_PLAN.md, section 4)."""
    sl = r.between(math.ceil(t_from / STEP_S - 1e-6), math.floor(t_to / STEP_S + 1e-6) + 1)
    m = np.isin(r.rows["vehicle"][sl], [int(v) for v in vehicles])
    return {c: bool(r.rows[c][sl][m].any()) for c in MASKS}


# ---- reference windows --------------------------------------------------------------------------

def candidate_windows(r: Run, *, cars_only: bool = True) -> pd.DataFrame:
    """Where a scene can start (W1): one row per stretch of a human-driven vehicle, with site, run, vehicle, first_step and
    last_step (first and last admissible first step) and starts = last_step - first_step + 1. cars_only leaves out large
    vehicles and rows typed as large. Sorted by vehicle and step."""
    row = r.rows
    ok = ~row["automated"] & ~row["interp"] & ~row["astray"] & ~row["shifted"]
    if cars_only:
        ok &= ~row["large"] & ~row["typed_large"]
    vehicle, step = row["vehicle"][ok], row["step"][ok]
    order = np.lexsort((step, vehicle))
    vehicle, step = vehicle[order], step[order]
    _, new = starts(vehicle, step)
    a = np.flatnonzero(new)
    n = np.diff(np.append(a, step.size))
    a, n = a[n >= STEPS], n[n >= STEPS]
    return pd.DataFrame({"site": r.site, "run": r.run, "vehicle": vehicle[a].astype(np.int64),
                         "first_step": step[a].astype(np.int64), "last_step": (step[a] + n - STEPS).astype(np.int64),
                         "starts": (n - STEPS + 1).astype(np.int64)})


def draw_windows(candidates: pd.DataFrame, n: int, seed: int, *, disjoint: bool = False) -> pd.DataFrame:
    """At most n reference windows (site, run, vehicle, t0 in s) in the order drawn (W2). `candidates`: rows of candidate_windows,
    of one or several runs and sites. Fewer than n are returned when the cars (disjoint: or the free time) run out."""
    rng = np.random.default_rng(seed)
    cars = [(key, g["first_step"].to_numpy(), g["starts"].to_numpy())
            for key, g in candidates.sort_values(["site", "run", "vehicle", "first_step"]).groupby(["site", "run", "vehicle"])]
    taken: dict[tuple, list[int]] = {}
    out = []
    for c in rng.permutation(len(cars)):
        if len(out) >= n:
            break
        (site, run, vehicle), first, n_starts = cars[c]
        k = int(rng.integers(n_starts.sum()))                    # the k-th admissible start of this car
        i = int(np.searchsorted(np.cumsum(n_starts), k, side="right"))
        step0 = int(first[i] + k - n_starts[:i].sum())
        used = taken.setdefault((site, run), [])
        if disjoint and any(abs(step0 - q) < STEPS for q in used):
            continue
        used.append(step0)
        out.append({"site": site, "run": int(run), "vehicle": int(vehicle), "t0": step0 / 10})
    return pd.DataFrame(out, columns=["site", "run", "vehicle", "t0"])


def cover(r: Run, vehicle: int, t0: float) -> tuple[float, float]:
    """(ahead, behind): how far along the road from the vehicle, in m, the farthest other vehicle ahead of it and behind it is in the
    worst of the steps of the window that starts at t0: up to there TGSIM shows vehicles at every step. 0 where there is
    a step without one."""
    sl = r.between(to_step(t0), to_step(t0) + STEPS)
    step, s = r.rows["step"][sl] - to_step(t0), r.rows["s"][sl]
    mine = r.rows["vehicle"][sl] == vehicle
    here = np.full(STEPS, np.nan)
    here[step[mine]] = s[mine]
    out = []
    for sign in (1.0, -1.0):
        far = np.zeros(STEPS)
        np.fmax.at(far, step, sign * (s - here[step]))
        out.append(float(far.min()))
    return out[0], out[1]


# ---- released centrelines -----------------------------------------------------------------------

def compare_centreline(road: Road, path: Path) -> list[dict]:
    """Released centreline file (columns x_<label>, y_<label> in RELEASED coordinates) against a road, per lane: the length of
    the observed lane that the file covers (m), and the median and the quantiles 5% and 95% of the file's lateral offset
    minus ours (m, positive: the file's line lies to the left)."""
    c = pd.read_csv(path)
    out = []
    for q in road.lanes:
        if f"x_{q.label}" not in c:
            continue
        p = c[[f"x_{q.label}", f"y_{q.label}"]].dropna().to_numpy(float)
        s, d = road.project(p[:, 0], p[:, 1] * (1.0 if road.mirrored else -1.0))
        order = np.argsort(s)
        s, d = s[order], d[order]
        at = road.s[q.seen[0]:q.seen[1] + 1]
        at = at[(at >= s[0]) & (at <= s[-1])]
        diff = np.interp(at, s, d) - road.lane_offset(q.lane, at)
        row = {"lane": q.lane, "label": q.label, "covered_m": round(at.size * STATION_M, 1)}
        if at.size:
            row |= {k: round(float(v), 3) for k, v in zip(("median", "q05", "q95"), np.quantile(diff, [0.5, 0.05, 0.95]),
                                                         strict=True)}
        out.append(row)
    return out
