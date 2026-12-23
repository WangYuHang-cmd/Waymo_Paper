"""A scene as a recording vehicle in the place of the reference track would see it (prereg/EXTERNAL_PLAN.md, section 4).

TGSIM films every vehicle from outside, by one method. A data-collection vehicle knows its own track exactly and has every
other one from its sensors: up to a range, with errors that grow with distance, with stretches in which a vehicle is not
found, with vehicles hidden behind others. This module applies that viewpoint to a scene of womdcut/tgsim.py.

    p = Viewpoint(s, read_inputs());  p.view(setting, p.draw(k)) -> ScenarioArrays      draw k of the random parts
    degrade(s, setting, inputs, k)                                                      the same for a single view
    SETTINGS                                                                            the settings by name

complete   no viewpoint: every vehicle of the scene, as TGSIM shows it
range      V1
errors     V1, V2 at the published level
womd       V1, V2 and the losses of WOMD's own tracks (V3a), the main setting
published  V1, V2, missed boxes as often as published at most (V3b), vehicles hidden by others of known height (V4)
lateral    as published, but V3b begins SIDEWAYS times as often while a vehicle moves sideways: made to break the assumption
           of womdcut/record_loss.py that losses have nothing to do with lane changes
stress     V1, V2 at the stress level, V3b twice as often, and in V4 every vehicle hides everything behind it

The reference track keeps its states bit for bit. To every other vehicle apply, in this order,

V1  Range: a state farther than tgsim.RECORD_M from the reference (box centres, true positions) is missing.
V2  Errors of position and length, independent between vehicles, from error_model in results/external/womd_repeatability.json,
    levels `published` and `stress` (parts_sd_m, sd_length_m). Along and across the vehicle's heading the error is a sum of
    four independent Gaussian parts: white noise; fast and slow, first-order autoregressive with t_fast_s and t_slow_s;
    drift, white noise through two first-order filters in series, autocorrelation (1 + lag/T) exp(-lag/T), T =
    drift_time_constant_s. Every part is stationary from the first step on, is drawn with unit variance and multiplied by its
    SD, which is interpolated linearly in the true distance to the reference between the mean distances of the bands
    (constant beyond the first and the last). The box length gets one unit normal draw per vehicle times sd_length_m,
    interpolated in the same way; the centre does not move with it (in the pairs of WOMD tracks a box that is 1 m too long
    has its centre displaced by much less than 0.5 m). Heading, width, height and the released speed stay as they are;
    womdcut.kinematics derives speeds from the positions.
V3a The losses of WOMD's tracks (Losses, measured by qc/vantage_calibration.py): episodes that begin at random, independently
    of each other, at rates per second that depend on the distance (interpolated as in V2). gap: 1-4 missing steps; back: the
    vehicle is missing for longer and comes back; gone: it is not seen again; late: it is first seen here, and was not
    before. The lengths of gaps and breaks are drawn from those measured in the vehicle's distance band. Gaps and breaks may
    have begun before the scene; gone and late happen within the range only. late mirrors gone in time: without it the
    number of vehicles on record would fall during a scene, which it does not in WOMD.
V3b Missed boxes: an alternating renewal process per vehicle on the 0.1 s grid. An absence ends at each step with probability
    STEP_S / ABSENT_MEAN_S (geometric lengths, the discrete form of exponential ones); between absences one begins with the
    probability that makes the stationary share of missing steps p(distance): the upper bound of p_absent_bounds,
    interpolated as in V2, times Setting.absent. The process starts in its stationary state. p_absent_bounds is the share of
    labelled vehicle boxes with at least one lidar point that the auto-labeller misses. A vehicle moves sideways where its
    speed across the heading, over SIDEWAYS_S, is above SIDEWAYS_MPS.
V4  Occlusion: the sensor is on the roof, SENSOR_M above the centre of the reference box. Every vehicle has one height per
    draw, from those WOMD's development tracks have for its length (Heights). A box hides, behind it, everything below the
    line from the sensor over its top; with Setting.hidden = "fully", everything. The visible share of a box is the part of
    its area (direction as seen from the sensor x height) that no box in front of it hides, evaluated on RAYS rays spread
    evenly over its directions; below VISIBLE_MIN the state is missing. "In front": the ray meets it first. True positions
    and boxes count, also of vehicles that are missing for another reason. The box of the reference hides nothing, and a box
    that contains the sensor (an error of the data) neither blocks nor is hidden.
V5  Identity: a vehicle whose states are missing for longer than ID_GAP_S, for whatever reason, comes back as a new track. A
    vehicle without any state left is dropped. `complete` has neither.

ABSENT_MEAN_S and ID_GAP_S are calibrated on the gaps in WOMD's tracks (qc/vantage_calibration.py). SENSOR_M: the translation
of the roof lidar in the calibration matrix of a Waymo vehicle, as printed in a public tutorial of the Open Dataset
(https://deepdatamininglearning.readthedocs.io/en/latest/WaymoV2_Tutorial.html); the SDC's box is 2.33 m high in WOMD.

Output. Tracks: first the first piece of every vehicle in the order of the input, then the later pieces. object_id of piece
k (0, 1, ...) = number of the vehicle + k * ID_STEP; source_id() gives the vehicle back. The entries of `extra` that
tgsim.scene writes are carried over to the pieces (masks False and lane -1 where a state is missing); extra["vantage"] holds
arrays [N, T] over the tracks of the INPUT: distance (m from the reference, true positions, NaN without a state), in_range
(present and within the range, the reference left out), absent (V3) and occluded (V4) of those states. The map and the
timestamps are those of the input, not copies.

Randomness: every random part has a generator of its own, seeded with (scenario_id, number of the draw, part), and draws the same
numbers in every setting: two settings that share a part share its outcome.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from womdcut import paths, tgsim
from womdcut.fphash import fp_dims_series
from womdcut.scenario import ScenarioArrays, wrap_angle

MODEL = paths.RESULTS / "external" / "womd_repeatability.json"
CALIBRATION = paths.RESULTS / "external" / "dev" / "vantage_calibration.json"
LEVELS = ("published", "stress")
AXES = ("along", "across")
PARTS = ("white", "fast", "slow", "drift")

ABSENT_MEAN_S = 0.5     # s, mean length of an absence (V3b)
ID_GAP_S = 0.4          # s, longest gap after which a vehicle keeps its track (V5)
SIDEWAYS = 3.0          # factor on the rate of absences in `lateral`
SIDEWAYS_MPS = 0.3      # m/s
SIDEWAYS_S = 1.0        # s
SENSOR_M = 2.18         # m, height of the roof lidar above the road (V4)
VISIBLE_MIN = 0.2       # share of a box that must be visible (V4)
RAYS = 24               # per box and step (V4)
MAX_PAIRS = 1_000_000   # pairs of boxes and steps in one scene (V4); about 1 GB. Scenes of the study have fewer than a tenth of it
ID_STEP = 1_000_000     # object_id of piece k = vehicle + k * ID_STEP
STEP_S = tgsim.STEP_S
GAP_STEPS = round(ID_GAP_S / STEP_S)     # longest gap in steps
BREAK_STEPS = 50        # steps, longest break after which a vehicle counts as come back (qc/vantage_calibration.py)


@dataclass(frozen=True)
class Setting:
    """One setting (module docstring)."""

    name: str
    limited: bool = True            # range (V1) and new track numbers (V5)
    errors: str | None = None       # level of the error model, None: no errors
    womd_losses: bool = False       # V3a
    absent: float = 0.0             # V3b: factor on the upper bound of the share of missed boxes
    sideways: float = 1.0           # V3b: factor on the rate at which absences begin while a vehicle moves sideways
    hidden: str | None = None       # V4: None, "by_height" or "fully"

    @property
    def random(self) -> bool:
        return self.errors is not None or self.womd_losses or self.absent > 0.0 or self.hidden == "by_height"


SETTINGS = {q.name: q for q in (
    Setting("complete", limited=False), Setting("range"), Setting("errors", errors="published"),
    Setting("womd", errors="published", womd_losses=True),
    Setting("published", errors="published", absent=1.0, hidden="by_height"),
    Setting("lateral", errors="published", absent=1.0, sideways=SIDEWAYS, hidden="by_height"),
    Setting("stress", errors="stress", absent=2.0, hidden="fully"))}
STRESS_ERRORS = Setting("stress_errors", errors="stress")       # the errors of `stress` alone


# ---- what the settings are made of ----------------------------------------------------------------

def _between(distance: np.ndarray, bands: np.ndarray, values: np.ndarray) -> np.ndarray:
    """`values` [K] of bands with mean distances `bands` [K], linear in `distance` and constant beyond the ends."""
    return np.interp(distance, bands, values)


@dataclass(frozen=True)
class ErrorModel:
    """One level of error_model in results/external/womd_repeatability.json, by distance band (K bands)."""

    distance: np.ndarray                      # [K] m, mean distance of the band's vehicles from the SDC
    sd: dict[str, dict[str, np.ndarray]]      # axis -> part -> [K] m
    sd_length: np.ndarray                     # [K] m
    p_absent: np.ndarray                      # [K] upper bound of the share of vehicle boxes missed
    tau: dict[str, dict[str, float]]          # axis -> "fast", "slow", "drift" -> time constant, s


@dataclass(frozen=True)
class Losses:
    """The losses of WOMD's tracks (V3a) by distance band (K bands): womd_losses in the calibration file."""

    upper: np.ndarray                         # [K - 1] m, limits between the bands
    distance: np.ndarray                      # [K] m, mean distance of the band's vehicles from the SDC
    per_second: dict[str, np.ndarray]         # "gap", "back", "gone", "late" -> [K] per second on record
    gap_share: np.ndarray                     # [K, GAP_STEPS] shares of the gaps of 1, 2, ... steps
    back_steps: np.ndarray                    # [K, Q] missing steps before a return, Q equally likely values


@dataclass(frozen=True)
class Heights:
    """Heights of WOMD's vehicles by length (V4): heights in the calibration file."""

    upper: np.ndarray                         # [C - 1] m, limits between the classes of length
    height: np.ndarray                        # [C, Q] m, Q equally likely values

    def of(self, length: np.ndarray, u: np.ndarray) -> np.ndarray:
        """The height with rank u (0 <= u < 1) among the vehicles of the same class of length."""
        return _ranked(self.height[np.digitize(length, self.upper)], u)


@dataclass(frozen=True)
class Inputs:
    models: dict[str, ErrorModel]
    losses: Losses
    heights: Heights


def _ranked(values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """[n]: in each row of values [n, Q], ascending and equally likely, the one with rank u [n] (0 <= u < 1)."""
    return values[np.arange(len(values)), (np.asarray(u) * values.shape[1]).astype(int)]


def read_models(path: Path = MODEL) -> dict[str, ErrorModel]:
    """The levels of LEVELS of the error model written by qc/womd_repeatability.py."""
    m = json.loads(Path(path).read_text())["error_model"]
    bands = list(m["bands"].values())
    tau = {ax: {"fast": m["time_structure"][ax]["t_fast_s"], "slow": m["time_structure"][ax]["t_slow_s"],
                "drift": m["drift_time_constant_s"]} for ax in AXES}
    out = {}
    for level in LEVELS:
        b = [q[level] for q in bands]
        out[level] = ErrorModel(
            distance=np.array([q["mean_distance_m"] for q in bands]),
            sd={ax: {p: np.array([q["parts_sd_m"][ax][p] for q in b]) for p in PARTS} for ax in AXES},
            sd_length=np.array([q["sd_length_m"] for q in b]), p_absent=np.array([max(q["p_absent_bounds"]) for q in b]), tau=tau)
    return out


def read_calibration(c: dict) -> tuple[Losses, Heights]:
    """The two blocks of the calibration that a view needs, from the content of its file."""
    q, h = c["womd_losses"], c["heights"]
    return (Losses(np.array(q["band_limits_m"], float), np.array(q["mean_distance_m"], float),
                   {k: np.array(v, float) for k, v in q["per_second_on_record"].items()},
                   np.array(q["gap_share_by_steps"], float), np.array(q["back_after_steps"], int)),
            Heights(np.array(h["length_limits_m"], float), np.array(h["heights_m"], float)))


def read_inputs(model: Path = MODEL, calibration: Path = CALIBRATION) -> Inputs:
    return Inputs(read_models(model), *read_calibration(json.loads(Path(calibration).read_text())))


# ---- random parts -------------------------------------------------------------------------------

def generator(scenario_id: str, draw: int, part: str) -> np.random.Generator:
    """The generator of one random part of one draw of one scene."""
    digest = hashlib.sha256(f"{scenario_id}|{int(draw)}|{part}".encode()).digest()
    return np.random.default_rng(np.frombuffer(digest, dtype="<u4").tolist())


@lru_cache(maxsize=32)
def _factor(steps: int, part: str, tau: float) -> np.ndarray:
    """Lower Cholesky factor of the correlation matrix of a unit process at `steps` steps of STEP_S (V2)."""
    x = STEP_S * np.abs(np.subtract.outer(np.arange(steps), np.arange(steps))) / tau
    return np.linalg.cholesky((1.0 + x if part == "drift" else 1.0) * np.exp(-x))


def unit_process(rng: np.random.Generator, n: int, steps: int, part: str, tau: float | None = None) -> np.ndarray:
    """[n, steps] independent stationary series with unit variance: `white`, or `fast`, `slow` (autocorrelation
    exp(-lag/tau)) and `drift` ((1 + lag/tau) exp(-lag/tau)) on the 0.1 s grid. Exact, from the first step on."""
    z = rng.standard_normal((n, steps))
    return z if part == "white" else z @ _factor(steps, part, float(tau)).T


def errors(distance: np.ndarray, heading: np.ndarray, model: ErrorModel, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(error of the box centre [N, T, 2] in the axes of the scene, error of the box length [N, T]), m (V2). distance [N, T]: m
    from the reference; heading [N, T]: rad."""
    n, steps = distance.shape
    e = {ax: sum(_between(distance, model.distance, model.sd[ax][part]) * unit_process(rng, n, steps, part, model.tau[ax].get(part))
                 for part in PARTS) for ax in AXES}
    length = rng.standard_normal((n, 1)) * _between(distance, model.distance, model.sd_length)
    c, s = np.cos(heading), np.sin(heading)
    return np.stack([e["along"] * c - e["across"] * s, e["along"] * s + e["across"] * c], axis=-1), length


def absences(distance: np.ndarray, model: ErrorModel, factor: float, rng: np.random.Generator, often: np.ndarray | None = None,
             more: float = 1.0) -> np.ndarray:
    """[N, T] True where a vehicle is missed (V3b). distance [N, T]: m from the reference, a number at every step; factor:
    Setting.absent; absences begin `more` times as often where `often` [N, T] is True."""
    p = factor * _between(distance, model.distance, model.p_absent)
    if (p >= 1.0).any():
        raise ValueError("the share of missing steps must stay below 1")
    end = STEP_S / ABSENT_MEAN_S
    begin = end * p / (1.0 - p)
    if often is not None:
        begin = np.where(often, np.minimum(more * begin, 1.0), begin)
    u = rng.random(p.shape)
    out = np.zeros(p.shape, dtype=bool)
    out[:, 0] = u[:, 0] < p[:, 0]
    for k in range(1, p.shape[1]):
        out[:, k] = np.where(out[:, k - 1], u[:, k] >= end, u[:, k] < begin[:, k])
    return out


def track_losses(distance: np.ndarray, reachable: np.ndarray, q: Losses, rng: np.random.Generator) -> np.ndarray:
    """[N, T] True where a vehicle is not on record (V3a). distance [N, T]: m from the reference, a number at every step;
    reachable [N, T]: within the range."""
    n, steps = distance.shape
    before = np.concatenate([np.repeat(distance[:, :1], BREAK_STEPS, axis=1), distance], axis=1)      # breaks that began before the scene
    out = np.zeros((n, steps), dtype=bool)
    for kind in ("gap", "back"):
        i, k = np.nonzero(rng.random(before.shape) < STEP_S * _between(before, q.distance, q.per_second[kind]))
        band, u = np.digitize(before[i, k], q.upper), rng.random(i.size)
        if kind == "gap":
            missing = 1 + (u[:, None] >= np.cumsum(q.gap_share, axis=1)[band, :-1]).sum(axis=1)
        else:
            missing = np.maximum(_ranked(q.back_steps[band], u), GAP_STEPS + 1)
        change = np.zeros((n, before.shape[1] + 1), dtype=np.int64)
        np.add.at(change, (i, k), 1)
        np.add.at(change, (i, np.minimum(k + missing, before.shape[1])), -1)
        out |= np.cumsum(change, axis=1)[:, BREAK_STEPS:-1] > 0
    gone, late = (reachable & (rng.random((n, steps)) < STEP_S * _between(distance, q.distance, q.per_second[kind])) for kind in ("gone", "late"))
    out |= np.maximum.accumulate(gone, axis=1)                                     # from the step of the event on
    out[:, :-1] |= np.maximum.accumulate(late[:, ::-1], axis=1)[:, ::-1][:, 1:]    # before it
    return out


# ---- occlusion ----------------------------------------------------------------------------------

class Sight:
    """What stands in front of what, as seen from the origin of `away` (V4): everything about the rays that does not depend on
    the heights of the vehicles.

    away [N, T, 2]: box centres relative to the sensor, m; heading, length, width [N, T]; boxes [N, T]: boxes that can hide others
    (leave the reference out); targets [N, T]: boxes, among them, whose visible share is asked for."""

    def __init__(self, away: np.ndarray, heading: np.ndarray, length: np.ndarray, width: np.ndarray, boxes: np.ndarray,
                 targets: np.ndarray) -> None:
        self.shape = boxes.shape
        c, s, hl, hw = np.cos(heading), np.sin(heading), 0.5 * length, 0.5 * width
        x, y = away[..., 0], away[..., 1]
        with np.errstate(invalid="ignore"):                          # NaN where a vehicle has no state
            inside = (np.abs(x * c + y * s) < hl) & (np.abs(y * c - x * s) < hw)
            bearing = np.arctan2(y, x)
            corner = np.stack([wrap_angle(np.arctan2(y + a * hl * s + b * hw * c, x + a * hl * c - b * hw * s) - bearing)
                               for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        # a convex box that does not contain the sensor covers less than pi, so it lies within pi of the direction of its centre
        lo, hi = corner.min(axis=0), corner.max(axis=0)
        mid, half = bearing + 0.5 * (lo + hi), 0.5 * (hi - lo)
        boxes, targets = boxes & ~inside, targets & boxes & ~inside
        distance, reach = np.hypot(x, y), np.hypot(hl, hw)
        with np.errstate(invalid="ignore"):                          # [target, blocker, T]: they share directions, and the blocker
            shared = np.abs(wrap_angle(mid[None] - mid[:, None])) < half[None] + half[:, None]        # can be the nearer one
            shared &= boxes[None] & targets[:, None] & (distance[None] - reach[None] < distance[:, None] + reach[:, None])
        shared[np.arange(len(shared)), np.arange(len(shared))] = False
        i, t, j = np.nonzero(np.moveaxis(shared, 1, 2))              # sorted by target and step
        del shared
        if i.size > MAX_PAIRS:
            raise MemoryError(f"{i.size} pairs of boxes in one direction, more than {MAX_PAIRS}: split the scene")
        angle = mid[i, t][:, None] + half[i, t][:, None] * ((2 * np.arange(RAYS) + 1) / RAYS - 1.0)
        ray = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

        def crossed(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """[pairs, RAYS] distances from the sensor at which the rays enter and leave the boxes k at the steps t; a ray that
            misses its box leaves it before it enters it."""
            at_x, at_y, cos, sin, long, wide = (v[k, t][:, None].astype(np.float32) for v in (x, y, c, s, hl, hw))
            enter, leave = np.float32(-np.inf), np.float32(np.inf)
            for centre, along, size in ((at_x * cos + at_y * sin, ray[0] * cos + ray[1] * sin, long),
                                        (at_y * cos - at_x * sin, ray[1] * cos - ray[0] * sin, wide)):
                along[np.abs(along) < 1e-9] = 1e-9
                a, b = (centre - size) / along, (centre + size) / along
                enter, leave = np.maximum(enter, np.minimum(a, b)), np.minimum(leave, np.maximum(a, b))
            return enter, leave

        near, far = crossed(j)
        at = crossed(i)[0]
        front = (near < far) & (near > 0.0) & (near < at)
        some = front.any(axis=1)
        self.j, self.key = j[some], (i * self.shape[1] + t)[some]
        near, far, at, front = near[some], far[some], at[some], front[some]
        # height at the target of the line over the nearest and over the farthest point of the blocker's top, as a multiple of
        # (height of the blocker - height of the sensor); 0 where nothing is hidden
        self.front = front
        self.over_near = np.where(front, at / np.where(front, near, 1.0), 0.0)
        self.over_far = np.where(front, at / np.where(front, np.minimum(far, at), 1.0), 0.0)
        self.first = np.flatnonzero(np.append(True, self.key[1:] != self.key[:-1])) if self.key.size else np.zeros(0, int)

    def visible(self, height: np.ndarray | None) -> np.ndarray:
        """[N, T] visible share of every target; 1 for all other boxes. height [N]: m; None: whatever is in front hides all."""
        share = np.ones(self.shape)
        if self.first.size == 0:
            return share
        target = self.key[self.first]
        if height is None:
            open_ = ~np.logical_or.reduceat(self.front, self.first, axis=0)
        else:
            above = (height - SENSOR_M)[self.j][:, None]             # the highest line runs over the far edge of a lower box
            top = np.where(self.front, SENSOR_M + above * np.where(above < 0.0, self.over_far, self.over_near), 0.0)
            open_ = 1.0 - np.maximum.reduceat(top, self.first, axis=0) / height[target // self.shape[1]][:, None]
        share.flat[target] = np.clip(open_, 0.0, 1.0).mean(axis=1)
        return share


# ---- scenes -------------------------------------------------------------------------------------

def pieces(valid: np.ndarray, id_gap_s: float) -> np.ndarray:
    """[N, T] number (0, 1, ...) of the track piece of every step (V5): it grows at the first state after more than `id_gap_s`
    of missing steps between two states."""
    steps = np.arange(valid.shape[1])
    last = np.maximum.accumulate(np.where(valid, steps, -1), axis=1)
    before = np.concatenate([np.full((valid.shape[0], 1), -1), last[:, :-1]], axis=1)     # the last state before each step
    missing = (steps - before - 1) * STEP_S
    return np.cumsum(valid & (before >= 0) & (missing > id_gap_s + 1e-9), axis=1)


def source_id(object_id: np.ndarray) -> np.ndarray:
    """The vehicle behind an object id of a view."""
    return np.asarray(object_id) % ID_STEP


def _filled(distance: np.ndarray) -> np.ndarray:
    """`distance` [N, T] with missing steps (NaN) interpolated in time, the nearest value before the first and after the last."""
    out = distance.copy()
    steps = np.arange(distance.shape[1])
    for i in np.flatnonzero(~np.isfinite(distance).all(axis=1)):
        ok = np.isfinite(distance[i])
        out[i] = np.interp(steps, steps[ok], distance[i, ok]) if ok.any() else 0.0
    return out


def moves_sideways(xy: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """[N, T] True where the speed across the heading, the difference of the positions SIDEWAYS_S / 2 before and after (at the
    ends of a scene the nearest steps), is above SIDEWAYS_MPS."""
    steps, half = np.arange(xy.shape[1]), round(0.5 * SIDEWAYS_S / STEP_S)
    a, b = np.maximum(steps - half, 0), np.minimum(steps + half, steps[-1])
    with np.errstate(invalid="ignore"):
        v = (xy[:, b] - xy[:, a]) / ((b - a) * STEP_S)[None, :, None]
        return np.abs(v[..., 1] * np.cos(heading) - v[..., 0] * np.sin(heading)) > SIDEWAYS_MPS


def _masked(value: np.ndarray, keep: np.ndarray, empty) -> np.ndarray:
    return np.where(keep if value.ndim == 2 else keep[..., None], value, np.asarray(empty, dtype=value.dtype))


class Viewpoint:
    """A scene of womdcut/tgsim.py and its reference track; holds what all views of the scene share. The scene is not changed.
    ValueError if the reference has a missing state or the steps are not 0.1 s."""

    def __init__(self, s: ScenarioArrays, inputs: Inputs) -> None:
        self.s, self.inputs, ref = s, inputs, int(s.sdc_track_index)
        if not (0 <= ref < s.n_tracks and s.valid[ref].all()):
            raise ValueError(f"{s.scenario_id}: the reference track must have a state at every step")
        if not np.allclose(np.diff(s.timestamps), STEP_S, rtol=0.0, atol=1e-6):
            raise ValueError(f"{s.scenario_id}: steps of {STEP_S} s expected")
        if s.object_id.min() < 0 or s.object_id.max() >= ID_STEP:
            raise ValueError(f"{s.scenario_id}: object ids must lie in 0 .. {ID_STEP - 1}")
        self.others = np.arange(s.n_tracks) != ref
        self.xy, self.heading = s.xyz[..., :2].astype(np.float64), s.heading.astype(np.float64)
        away = self.xy - self.xy[ref]
        self.distance = np.where(s.valid, np.hypot(away[..., 0], away[..., 1]), np.nan)
        with np.errstate(invalid="ignore"):
            self.in_range = s.valid & (self.distance <= tgsim.RECORD_M) & self.others[:, None]
        self.filled = _filled(self.distance)

    @cached_property
    def sight(self) -> Sight:
        s, ref = self.s, int(self.s.sdc_track_index)
        return Sight(self.xy - self.xy[ref], self.heading, *(s.size[..., k].astype(np.float64) for k in (0, 1)),
                     s.valid & self.others[:, None], self.in_range)

    @cached_property
    def sideways(self) -> np.ndarray:
        return moves_sideways(self.xy, self.heading)

    def heights(self, draw: int) -> np.ndarray:
        """[N] m, the height of every vehicle in a draw (V4)."""
        with np.errstate(all="ignore"):
            length = np.nanmedian(np.where(self.s.valid, self.s.size[..., 0], np.nan), axis=1)
        return self.inputs.heights.of(length, generator(self.s.scenario_id, draw, "heights").random(self.s.n_tracks))

    def view(self, setting: Setting, draw: int = 0) -> ScenarioArrays:
        """The scene in `setting` with draw number `draw` of its random parts (V1-V5)."""
        s, ref = self.s, int(self.s.sdc_track_index)
        absent, occluded = np.zeros(s.valid.shape, dtype=bool), np.zeros(s.valid.shape, dtype=bool)
        seen = {"distance": self.distance, "in_range": self.in_range, "absent": absent, "occluded": occluded}
        if not setting.limited:
            return replace(s, extra={**s.extra, "vantage": seen})
        if setting.womd_losses:
            absent |= track_losses(self.filled, self.filled <= tgsim.RECORD_M, self.inputs.losses, generator(s.scenario_id, draw, "losses"))
        if setting.absent > 0.0:
            absent |= absences(self.filled, self.inputs.models[setting.errors or LEVELS[0]], setting.absent, generator(s.scenario_id, draw, "absences"),
                               self.sideways if setting.sideways != 1.0 else None, setting.sideways)
        if setting.hidden is not None:
            occluded |= self.sight.visible(self.heights(draw) if setting.hidden == "by_height" else None) < VISIBLE_MIN
        absent &= self.in_range
        occluded &= self.in_range
        valid = self.in_range & ~absent & ~occluded
        valid[ref] = True

        xyz, size = s.xyz, s.size
        if setting.errors is not None:
            shift, longer = errors(self.filled, np.nan_to_num(self.heading), self.inputs.models[setting.errors], generator(s.scenario_id, draw, "errors"))
            moved = valid & self.others[:, None]
            xyz, size = xyz.copy(), size.copy()
            xyz[moved, :2] = (self.xy[moved] + shift[moved]).astype(np.float32)
            size[moved, 0] = (size[moved, 0].astype(np.float64) + longer[moved]).astype(np.float32)

        number = pieces(valid, ID_GAP_S)
        piece, src = np.nonzero([(valid & (number == k)).any(axis=1) for k in range(int(number.max(initial=0)) + 1)])
        keep = valid[src] & (number[src] == piece[:, None])
        size = _masked(size[src], keep, np.nan)
        extra = {k: (_masked(v[src], keep, -1 if k == "lane" else False) if v.ndim == 2 else v[src]) for k, v in s.extra.items()
                 if k in (*tgsim.MASKS, "lane", "large", "automated")}
        return replace(
            s, sdc_track_index=int(np.flatnonzero(src == ref)[0]),
            object_id=(s.object_id[src].astype(np.int64) + ID_STEP * piece).astype(np.int32), object_type=s.object_type[src], valid=keep,
            xyz=_masked(xyz[src], keep, np.nan), size=size, heading=_masked(s.heading[src], keep, np.nan),
            vel=_masked(s.vel[src], keep, np.nan), fp_dims=fp_dims_series(size, keep, np.ones(src.size, dtype=bool)),
            extra={**extra, "vantage": seen})


def degrade(s: ScenarioArrays, setting: Setting, inputs: Inputs, draw: int = 0) -> ScenarioArrays:
    """One view of one scene (Viewpoint)."""
    return Viewpoint(s, inputs).view(setting, draw)
