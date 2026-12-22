"""A scene as a sensor vehicle in the place of the reference track would record it (prereg/EXTERNAL_PLAN.md, section 4).

TGSIM films every vehicle from outside, by one method. A data-collection vehicle knows its own track exactly and has every
other one from its sensors: with errors that grow with distance, with stretches in which a vehicle is not found, with
vehicles hidden behind others, and only up to a range. This module applies that viewpoint to a scene of womdcut/tgsim.py.

    degrade(s, setting, models, replicate) -> ScenarioArrays      the scene as seen from the reference track
    SETTINGS                                                      B0 clean, B1 errors, B2 viewpoint, B3 stress
    read_models(path) -> {level: ErrorModel}                      the error model of results/external/womd_repeatability.json
    visible_share(...)                                            how much of every box the reference sees

The reference track keeps its states bit for bit. To every other vehicle apply, in this order,

V1  Range: a state farther than tgsim.RECORD_M from the reference (box centres, true positions) is missing, in every setting.
V2  Errors of position and length, independent between vehicles, as error_model.how_to_apply of the JSON says, at the level
    `published` or `stress` (parts_sd_m, sd_length_m). Along and across the vehicle's heading the error is a sum of four
    independent Gaussian parts: white noise; fast and slow, first-order autoregressive with t_fast_s and t_slow_s; drift,
    white noise through two first-order filters in series, autocorrelation (1 + lag/T) exp(-lag/T), T = drift_time_constant_s.
    Every part is drawn with unit variance and multiplied by its SD, which is interpolated linearly in the distance to the
    reference between the mean distances of the bands (constant beyond the first and the last). The length gets one unit
    normal draw per vehicle times sd_length_m, interpolated in the same way, and the box centre moves by half of that error
    along the vehicle, away from the reference: the end that faces the reference stays where it is. The shift is weighted by
    the cosine between the heading and the line of sight, so that it does not jump while a vehicle passes the reference.
    Heading, width, height and the released speed stay as they are; womdcut.kinematics derives speeds from the positions.
V3  Absences: episodes in which a vehicle is not found although it could be, an alternating renewal process per vehicle on
    the 0.1 s grid. An episode ends at each step with probability STEP_S / ABSENT_MEAN_S (geometric lengths, the discrete
    form of exponential ones, mean ABSENT_MEAN_S); between episodes one begins with the probability that makes the
    stationary share of missing steps p(distance): the upper bound of p_absent_bounds, interpolated in the distance like the
    SDs, times Setting.absent. The process starts in its stationary state. p_absent_bounds is the share of labelled vehicle
    boxes with at least one lidar point that the auto-labeller misses.
V4  Occlusion: the sensor stands at the centre of the reference box. Seen from there every box covers an interval of
    directions; a box is in front of another if the rays that meet both meet it first (the same for all shared rays as long
    as the boxes do not overlap). The visible share of a box is the part of its interval that no blocking box in front of
    it covers; below VISIBLE_MIN the state is missing. Setting.blockers: "tall", only lorries and buses (extra["large"])
    block, since a lidar on the roof sees over cars; "all", every vehicle blocks, the worst case. True positions and boxes
    count, also of vehicles that are absent (V3) or that the reference does not see. The box of the reference itself hides
    nothing, and a box that contains the sensor (an error of the data) neither blocks nor is hidden.
V5  Identity: a vehicle whose states are missing for longer than ID_GAP_S, for whatever reason, comes back as a new track,
    in every setting. A vehicle without any state left is dropped.

ABSENT_MEAN_S and ID_GAP_S are calibrated on the gaps in WOMD's development tracks (qc/vantage_calibration.py).

Output. Tracks: first the first piece of every vehicle in the order of the input, then the later pieces. object_id of piece
k (0, 1, ...) = number of the vehicle + k * ID_STEP; source_id() gives the vehicle back. The entries of `extra` that
tgsim.scene writes are carried over to the pieces (masks False and lane -1 where a state is missing); extra["vantage"] holds
arrays [N, T] over the tracks of the INPUT: distance (m from the reference, true positions, NaN without a state), in_range
(present and within the range, the reference left out), absent and occluded (of those states). The map and the timestamps are
those of the input, not copies.

Randomness: everything is drawn from a generator seeded with (scenario_id, name of the setting, replicate); the errors and
the absences have streams of their own, so a setting without its absences and occlusion (errors_only) has the same errors.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from womdcut import paths, tgsim
from womdcut.fphash import fp_dims_series
from womdcut.scenario import ScenarioArrays, wrap_angle

MODEL = paths.RESULTS / "external" / "womd_repeatability.json"
LEVELS = ("published", "stress")
AXES = ("along", "across")
PARTS = ("white", "fast", "slow", "drift")

ABSENT_MEAN_S = 0.5     # s, mean length of an absence (V3)
ID_GAP_S = 0.4          # s, longest gap after which a vehicle keeps its track (V5)
VISIBLE_MIN = 0.2       # share of the angular width of a box that must be visible (V4)
ID_STEP = 1_000_000     # object_id of piece k = vehicle + k * ID_STEP
STEP_S = tgsim.STEP_S


@dataclass(frozen=True)
class Setting:
    """One setting of the plan's table."""

    name: str
    errors: str | None = None       # level of the error model, None: no errors
    absent: float = 0.0             # factor on the upper bound of the share of missed boxes
    blockers: str | None = None     # None, "tall" or "all"
    absent_mean_s: float = ABSENT_MEAN_S
    id_gap_s: float = ID_GAP_S


SETTINGS = {q.name: q for q in (Setting("B0"), Setting("B1", "published"), Setting("B2", "published", 1.0, "tall"),
                                Setting("B3", "stress", 2.0, "all"))}


def errors_only(setting: Setting) -> Setting:
    """The setting without absences and occlusion; its errors are the same draws as those of the setting."""
    return replace(setting, absent=0.0, blockers=None)


# ---- error model --------------------------------------------------------------------------------

@dataclass(frozen=True)
class ErrorModel:
    """One level of error_model in results/external/womd_repeatability.json, by distance band (K bands)."""

    distance: np.ndarray                      # [K] m, mean distance of the band's vehicles from the SDC
    sd: dict[str, dict[str, np.ndarray]]      # axis -> part -> [K] m
    sd_length: np.ndarray                     # [K] m
    p_absent: np.ndarray                      # [K] upper bound of the share of vehicle boxes missed
    tau: dict[str, dict[str, float]]          # axis -> "fast", "slow", "drift" -> time constant, s

    def at(self, values: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """`values` [K] of the bands, interpolated linearly at `distance` (constant beyond the first and last band)."""
        return np.interp(distance, self.distance, values)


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


# ---- draws --------------------------------------------------------------------------------------

def streams(scenario_id: str, setting: str, replicate: int) -> tuple[np.random.Generator, np.random.Generator]:
    """The generators of the errors and of the absences of one scene, setting and replicate."""
    digest = hashlib.sha256(f"{scenario_id}|{setting}|{int(replicate)}".encode()).digest()
    seed = np.random.SeedSequence(np.frombuffer(digest, dtype="<u4").tolist())
    errors, absent = (np.random.default_rng(q) for q in seed.spawn(2))
    return errors, absent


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


def errors(away: np.ndarray, distance: np.ndarray, heading: np.ndarray, model: ErrorModel, rng: np.random.Generator
           ) -> tuple[np.ndarray, np.ndarray]:
    """(error of the box centre [N, T, 2] in the axes of the scene, error of the box length [N, T]), m (V2).

    away [N, T, 2]: true centre minus the centre of the reference; distance [N, T]: its length; heading [N, T]: rad."""
    n, steps = distance.shape
    e = {}
    for ax in AXES:
        e[ax] = np.zeros((n, steps))
        for part in PARTS:
            unit = unit_process(rng, n, steps, part, model.tau[ax].get(part))
            e[ax] += model.at(model.sd[ax][part], distance) * unit
    length = rng.standard_normal((n, 1)) * model.at(model.sd_length, distance)
    u = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    facing = (away * u).sum(-1) / np.maximum(distance, 1e-6)     # cosine between the heading and the line of sight
    e["along"] += 0.5 * length * facing
    side = np.stack([-u[..., 1], u[..., 0]], axis=-1)
    return e["along"][..., None] * u + e["across"][..., None] * side, length


def _filled(distance: np.ndarray) -> np.ndarray:
    """`distance` [N, T] with missing steps (NaN) interpolated in time, the nearest value before the first and after the last."""
    out = distance.copy()
    steps = np.arange(distance.shape[1])
    for i in np.flatnonzero(~np.isfinite(distance).all(axis=1)):
        ok = np.isfinite(distance[i])
        out[i] = np.interp(steps, steps[ok], distance[i, ok]) if ok.any() else 0.0
    return out


def absences(distance: np.ndarray, model: ErrorModel, factor: float, mean_s: float, rng: np.random.Generator) -> np.ndarray:
    """[N, T] True where a vehicle is absent (V3). distance [N, T]: m from the reference, NaN where the scene has no state (the
    process goes on there). factor: Setting.absent; mean_s: mean length of an episode, s."""
    p = factor * model.at(model.p_absent, _filled(distance))
    if (p >= 1.0).any():
        raise ValueError("the share of missing steps must stay below 1")
    end = STEP_S / mean_s
    begin = end * p / (1.0 - p)
    u = rng.random(p.shape)
    out = np.zeros(p.shape, dtype=bool)
    out[:, 0] = u[:, 0] < p[:, 0]
    for k in range(1, p.shape[1]):
        out[:, k] = np.where(out[:, k - 1], u[:, k] >= end, u[:, k] < begin[:, k])
    return out


# ---- occlusion ----------------------------------------------------------------------------------

def visible_share(away: np.ndarray, heading: np.ndarray, length: np.ndarray, width: np.ndarray, valid: np.ndarray,
                  blocks: np.ndarray) -> np.ndarray:
    """[N, T] the visible share of every box as seen from the origin of `away` (V4); 1 where nothing is in front of it and
    where `valid` is False.

    away [N, T, 2]: box centres relative to the sensor, m; heading, length, width [N, T]; valid [N, T]: boxes that exist (leave
    the reference out); blocks [N]: which vehicles can hide others."""
    n, steps = valid.shape
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = 0.5 * length, 0.5 * width
    x, y = away[..., 0], away[..., 1]
    with np.errstate(invalid="ignore"):                          # NaN where a vehicle has no state
        inside = (np.abs(x * c + y * s) < hl) & (np.abs(y * c - x * s) < hw)
        bearing = np.arctan2(y, x)
        corner = np.stack([wrap_angle(np.arctan2(y + a * hl * s + b * hw * c, x + a * hl * c - b * hw * s) - bearing)
                           for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    # a convex box that does not contain the sensor covers less than pi, so it lies within pi of the direction of its centre
    lo, hi = corner.min(axis=0), corner.max(axis=0)
    mid, half = bearing + 0.5 * (lo + hi), 0.5 * (hi - lo)
    ok = valid & ~inside
    front = np.flatnonzero(blocks & ok.any(axis=1))
    share = np.ones((n, steps))
    if front.size == 0:
        return share

    with np.errstate(invalid="ignore"):
        turn = wrap_angle(mid[front][:, None] - mid[None])       # [J, N, T] direction of the blocker as seen from the target's
        a = np.maximum(-half[None], turn - half[front][:, None])     # shared directions, relative to the target's middle
        b = np.minimum(half[None], turn + half[front][:, None])
        shared = (b - a > 1e-12) & ok[front][:, None] & ok[None]
    shared[np.arange(front.size), front] = False
    j, i, t = np.nonzero(shared)
    a, b = a[j, i, t], b[j, i, t]
    angle = mid[i, t] + 0.5 * (a + b)
    ray = np.cos(angle), np.sin(angle)

    def enters(k: np.ndarray) -> np.ndarray:
        """Distance from the sensor at which the rays enter the boxes k at the steps t (every ray meets its box)."""
        cos, sin = c[k, t], s[k, t]
        near = np.full(k.size, -np.inf)
        for at, along, reach in ((-(x[k, t] * cos + y[k, t] * sin), ray[0] * cos + ray[1] * sin, hl[k, t]),
                                 (-(y[k, t] * cos - x[k, t] * sin), ray[1] * cos - ray[0] * sin, hw[k, t])):
            go = np.abs(along) > 1e-12                           # a ray parallel to a side is not bounded by it
            near[go] = np.maximum(near[go], (-np.sign(along[go]) * reach[go] - at[go]) / along[go])
        return near

    hides = enters(front[j]) < enters(i)
    a, b, key = a[hides], b[hides], i[hides] * steps + t[hides]
    order = np.lexsort((a, key))
    a, b, key = a[order], b[order], key[order]
    # union of the hidden intervals of every target: the targets are laid out one after the other on one axis
    a, b = a + 10.0 * key, b + 10.0 * key
    reached = np.append(-np.inf, np.maximum.accumulate(b)[:-1]) if b.size else b
    hidden = np.bincount(key, np.maximum(0.0, b - np.maximum(a, reached)), minlength=n * steps).reshape(n, steps)
    seen = ok & (hidden > 0.0)
    share[seen] = np.clip(1.0 - hidden[seen] / (2.0 * half[seen]), 0.0, 1.0)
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
    """The vehicle behind an object id of degrade()."""
    return np.asarray(object_id) % ID_STEP


def _masked(value: np.ndarray, keep: np.ndarray, empty) -> np.ndarray:
    return np.where(keep if value.ndim == 2 else keep[..., None], value, np.asarray(empty, dtype=value.dtype))


def degrade(s: ScenarioArrays, setting: Setting, models: Mapping[str, ErrorModel], replicate: int = 0) -> ScenarioArrays:
    """`s` as the reference track (sdc_track_index) would record it in `setting` (V1-V5, module docstring). `s` is not
    changed. ValueError if the reference has a missing state or the steps are not 0.1 s."""
    ref = int(s.sdc_track_index)
    if not (0 <= ref < s.n_tracks and s.valid[ref].all()):
        raise ValueError(f"{s.scenario_id}: the reference track must have a state at every step")
    if not np.allclose(np.diff(s.timestamps), STEP_S, rtol=0.0, atol=1e-6):
        raise ValueError(f"{s.scenario_id}: steps of {STEP_S} s expected")
    if s.object_id.min() < 0 or s.object_id.max() >= ID_STEP:
        raise ValueError(f"{s.scenario_id}: object ids must lie in 0 .. {ID_STEP - 1}")
    others = np.arange(s.n_tracks) != ref
    xy = s.xyz[..., :2].astype(np.float64)
    away = xy - xy[ref]
    distance = np.where(s.valid, np.hypot(away[..., 0], away[..., 1]), np.nan)
    with np.errstate(invalid="ignore"):
        in_range = s.valid & (distance <= tgsim.RECORD_M) & others[:, None]
    error_rng, absent_rng = streams(s.scenario_id, setting.name, replicate)

    absent, occluded = np.zeros(s.valid.shape, dtype=bool), np.zeros(s.valid.shape, dtype=bool)
    if setting.absent > 0.0:
        model = models[setting.errors or LEVELS[0]]
        absent = in_range & absences(distance, model, setting.absent, setting.absent_mean_s, absent_rng)
    heading = s.heading.astype(np.float64)
    if setting.blockers is not None:
        blocks = others & {"tall": np.asarray(s.extra["large"], dtype=bool), "all": np.ones(s.n_tracks, dtype=bool)}[setting.blockers]
        share = visible_share(away, heading, *(s.size[..., k].astype(np.float64) for k in (0, 1)), s.valid & others[:, None], blocks)
        occluded = in_range & (share < VISIBLE_MIN)
    valid = in_range & ~absent & ~occluded
    valid[ref] = True

    xyz, size = s.xyz, s.size
    if setting.errors is not None:
        shift, longer = errors(away, np.nan_to_num(distance), heading, models[setting.errors], error_rng)
        moved = valid & others[:, None]
        xyz, size = xyz.copy(), size.copy()
        xyz[moved, :2] = (xy[moved] + shift[moved]).astype(np.float32)
        size[moved, 0] = (size[moved, 0].astype(np.float64) + longer[moved]).astype(np.float32)

    number = pieces(valid, setting.id_gap_s)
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
        extra={**extra, "vantage": {"distance": distance, "in_range": in_range, "absent": absent, "occluded": occluded}})
