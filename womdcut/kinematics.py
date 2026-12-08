"""Kinematics of every track from its positions: one smoother for all objects, the SDC included.

Why recompute. WOMD stores a velocity per state, but for perceived objects it is derived from their
positions while the SDC's comes from its own localisation (pilot P8). Using the stored values would
measure SDC followers and other followers differently. Here position, velocity and acceleration of every
track come from the same local quadratic regression on the real timestamps.

Method
- For each valid state i of a track, x(t) ~ c0 + c1 (t - t_i) + c2 (t - t_i)^2 is fitted by weighted least
  squares to the valid states within +-window steps, with weights exp(-0.5 ((t_j - t_i) / bandwidth)^2), for
  x and y separately: position = c0, velocity = c1, acceleration = 2 c2. Timestamps, not step counts, enter
  the fit, so dropped frames (FLAG_TS_DROPPED) and short validity gaps need no special treatment.
- Position and velocity use BANDWIDTH; acceleration, whose noise grows with 1 / bandwidth^2, uses the wider
  ACC_BANDWIDTH. An estimate needs MIN_POINTS valid states in its window. `edge` marks states with fewer than
  EDGE_MIN valid neighbours on one side inside the window: the fit is lopsided or extrapolates there and the
  velocity error is several times larger (0.12 rad of heading error next to the end of a track at 15 m/s
  with 0.1 m position noise, against 0.01 rad inside).
- heading (orientation of the vehicle, rad): the direction of the velocity when the speed is at least
  V_HEADING and the vehicle moves forwards; otherwise the box heading smoothed with the same kernel (circular
  mean). `reversing` marks motion more than 90 degrees away from the smoothed box heading.
- yaw_rate = (vx ay - vy ax) / speed^2 (path curvature times speed) where the speed is at least V_HEADING.
- Box size per track: median length and width over valid states; `length_iqr` (75th minus 25th percentile)
  shows how much the perceived length varies (it varies by more than 5 cm on 35% of perceived tracks).

Units: metres, seconds, radians, m/s, m/s^2. Positions are in the scenario frame relative to `origin`, like
ScenarioArrays.xyz. Track arrays are [N, T]; entries where the matching mask is False are NaN.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdcut.scenario import ScenarioArrays, wrap_angle

BANDWIDTH = 0.25        # s, std of the Gaussian kernel for position and velocity
WINDOW = 6              # steps on each side used for position and velocity (2.4 bandwidths at 10 Hz)
ACC_BANDWIDTH = 0.5     # s, kernel std for acceleration
ACC_WINDOW = 12         # steps on each side used for acceleration
MIN_POINTS = 4          # valid states needed in a window for an estimate
EDGE_MIN = 3            # fewer valid neighbours than this on one side of the window: an edge estimate
V_HEADING = 1.0         # m/s, below this the heading comes from the box, not from the velocity


@dataclass
class Kinematics:
    """Smoothed kinematics of the tracks of one scenario (see the module docstring)."""

    pos: np.ndarray          # float64 [N, T, 2]  centre position, m, relative to the scenario origin
    vel: np.ndarray          # float64 [N, T, 2]  m/s
    acc: np.ndarray          # float64 [N, T, 2]  m/s^2 (wider kernel)
    vel_wide: np.ndarray     # float64 [N, T, 2]  m/s, velocity of the wider-kernel fit: about a third of the noise
                             #                    of `vel`, for thresholds on small velocities (NaN unless acc_ok)
    speed: np.ndarray        # float64 [N, T]     |vel|
    heading: np.ndarray      # float64 [N, T]     orientation, rad in [-pi, pi)
    yaw_rate: np.ndarray     # float64 [N, T]     rad/s (NaN below V_HEADING)
    ok: np.ndarray           # bool [N, T]  pos, vel, speed and heading are estimated
    acc_ok: np.ndarray       # bool [N, T]  acc and yaw_rate are estimated
    edge: np.ndarray         # bool [N, T]  ok, but fewer than EDGE_MIN valid neighbours on one side of the window
    reversing: np.ndarray    # bool [N, T]  moving backwards relative to the box heading
    length: np.ndarray       # float64 [N]  median box length, m (NaN for a track without valid states)
    width: np.ndarray        # float64 [N]  median box width, m
    length_iqr: np.ndarray   # float64 [N]  interquartile range of the box length, m
    n_valid: np.ndarray      # int64 [N]    valid states


def _windows(t: np.ndarray, valid: np.ndarray, bandwidth: float, window: int) -> tuple[np.ndarray, ...]:
    """Index, time offset and weight of every window member: idx [T, K], tau [T, K], w [N, T, K]."""
    n_steps = t.shape[0]
    idx = np.arange(n_steps)[:, None] + np.arange(-window, window + 1)[None, :]
    inside = (idx >= 0) & (idx < n_steps)
    idx = np.clip(idx, 0, n_steps - 1)
    tau = np.where(inside, t[idx] - t[:, None], 0.0)
    kern = np.where(inside, np.exp(-0.5 * (tau / bandwidth) ** 2), 0.0)
    w = kern[None, :, :] * valid[:, idx]
    return idx, tau, w


def local_quadratic(t: np.ndarray, values: np.ndarray, valid: np.ndarray, bandwidth: float, window: int,
                    min_points: int = MIN_POINTS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kernel-weighted quadratic fit around every step.

    t [T] seconds; values [N, T, D]; valid [N, T]. Returns (c0, c1, c2 as [N, T, D] with NaN where not
    estimated, ok [N, T]); value = c0, first derivative = c1, second derivative = 2 * c2. A step is estimated
    when it is valid and its window holds at least `min_points` valid states.
    """
    t = np.asarray(t, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    x = np.where(valid[..., None], np.asarray(values, dtype=np.float64), 0.0)
    idx, tau, w = _windows(t, valid, bandwidth, window)
    taus = [np.ones_like(tau), tau, tau * tau, tau ** 3, tau ** 4]
    s = [np.einsum("ntk,tk->nt", w, p) for p in taus]
    xw = x[:, idx, :]                                                  # [N, T, K, D]
    b = np.stack([np.einsum("ntk,tk,ntkd->ntd", w, taus[k], xw) for k in range(3)], axis=-2)   # [N, T, 3, D]
    m = np.stack([np.stack([s[0], s[1], s[2]], -1), np.stack([s[1], s[2], s[3]], -1),
                  np.stack([s[2], s[3], s[4]], -1)], axis=-2)          # [N, T, 3, 3]
    count = (w > 0).sum(axis=-1)
    ok = valid & (count >= min_points)
    if ok.any():
        flat = ok.reshape(-1)                                          # a view: ok is contiguous
        flat[np.flatnonzero(flat)[np.abs(np.linalg.det(m[ok])) <= 1e-18]] = False
    n, n_steps, d = x.shape
    coef = np.full((n, n_steps, 3, d), np.nan)
    if ok.any():
        coef[ok] = np.linalg.solve(m[ok], b[ok])
    return coef[..., 0, :], coef[..., 1, :], coef[..., 2, :], ok


def _lopsided(valid: np.ndarray, window: int, min_side: int = EDGE_MIN) -> np.ndarray:
    """True where a valid state has fewer than `min_side` valid states before it, or after it, within `window`
    steps."""
    n_steps = valid.shape[1]
    before = np.zeros(valid.shape, dtype=np.int64)
    after = np.zeros(valid.shape, dtype=np.int64)
    for k in range(1, min(window, n_steps - 1) + 1):
        before[:, k:] += valid[:, :-k]
        after[:, :-k] += valid[:, k:]
    return valid & ((before < min_side) | (after < min_side))


def smooth(s: ScenarioArrays, *, bandwidth: float = BANDWIDTH, window: int = WINDOW,
           acc_bandwidth: float = ACC_BANDWIDTH, acc_window: int = ACC_WINDOW) -> Kinematics:
    """Kinematics of every track of `s` (all object types; select vehicles with s.is_vehicle)."""
    t = s.timestamps.astype(np.float64)
    valid = s.valid
    xy = s.xyz[..., :2].astype(np.float64)
    pos, vel, _, ok = local_quadratic(t, xy, valid, bandwidth, window)
    _, vel_wide, c2, acc_ok = local_quadratic(t, xy, valid, acc_bandwidth, acc_window)
    acc = 2.0 * c2
    speed = np.hypot(vel[..., 0], vel[..., 1])

    # box heading smoothed as a circular mean with the position kernel
    box = s.heading.astype(np.float64)
    trig = np.stack([np.cos(box), np.sin(box)], axis=-1)
    idx, _, w = _windows(t, valid, bandwidth, window)
    tw = np.where(valid[..., None], trig, 0.0)[:, idx, :]
    mean = np.einsum("ntk,ntkd->ntd", w, tw)
    box_smooth = np.arctan2(mean[..., 1], mean[..., 0])

    moving = ok & (speed >= V_HEADING)
    motion = np.arctan2(vel[..., 1], vel[..., 0])
    reversing = moving & (np.cos(motion - box_smooth) < 0.0)
    heading = np.where(moving & ~reversing, motion, box_smooth)
    heading = np.where(ok, wrap_angle(heading), np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        yaw_rate = (vel[..., 0] * acc[..., 1] - vel[..., 1] * acc[..., 0]) / (speed * speed)
    yaw_rate = np.where(acc_ok & ok & (speed >= V_HEADING), yaw_rate, np.nan)

    size = np.where(valid[..., None], s.size[..., :2].astype(np.float64), np.nan)
    n_valid = valid.sum(axis=1)
    length = np.full(s.n_tracks, np.nan)
    width = np.full(s.n_tracks, np.nan)
    iqr = np.full(s.n_tracks, np.nan)
    has = n_valid > 0
    if has.any():
        length[has] = np.nanmedian(size[has, :, 0], axis=1)
        width[has] = np.nanmedian(size[has, :, 1], axis=1)
        q75, q25 = np.nanpercentile(size[has, :, 0], [75, 25], axis=1)
        iqr[has] = q75 - q25

    return Kinematics(pos=pos, vel=vel, acc=np.where(acc_ok[..., None], acc, np.nan), vel_wide=vel_wide,
                      speed=np.where(ok, speed, np.nan),
                      heading=heading, yaw_rate=yaw_rate, ok=ok, acc_ok=acc_ok,
                      edge=ok & _lopsided(valid, window), reversing=reversing, length=length, width=width,
                      length_iqr=iqr, n_valid=n_valid)
