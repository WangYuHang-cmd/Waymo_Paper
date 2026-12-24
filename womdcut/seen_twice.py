"""What detection does to H3's measure on nuPlan, from recording cars that other recording cars detected.

H3 compares a lowest acceleration (scripts/s44_dev_response_dynamics.py, f_min_after). The ego is measured by itself, the human followers are detected,
and noise makes a lowest value lower. Several of nuPlan's cars recorded in one city at the same time. Where two came near each other, each is in its
own log with an exact track and in the log of the other as a detected vehicle: the same car, at the same time, measured twice.

  track_of()      the track of one segment that is the recording car of another
  both_records()  that car step by step, by its own record and as it was detected
  windows()       its lowest acceleration in 3 s by its own track (`own`) and as detected (`seen`), from every whole second on, with its speed, its
                  distance from the car that detected it, whether both drove the same way, how rough the detected track is (`rough`, m/s2), how far the
                  detected box is ahead of it (`offset`, m), and what detection does to H2's measure there (`response`: the change of the mean
                  acceleration from one 2 s to the next, seen - own)
  Detection       seen - own by the roughness of the detected track, by direction and by `own`; change()
  as_detected()   roughness and direction for the followers of lane changes: a follower's own track tells how well it was detected
  shares()        how the followers of one class of speed are spread over the classes of both, kinds()

The roughness of a track is its acceleration by the kernel of the velocities (womdcut.kinematics, 0.25 s) less that by the wider one of the accelerations
(0.5 s), root mean square over the 3 s. It says how much detection lowers a lowest acceleration better than distance, direction and speed do, and unlike
these it does not take the cars of other drivers to be detected as well as the recording cars are. That a rough track may also come from lively driving
does little harm (qc/nuplan_detection_check.py). A car that brakes hard loses less by noise, hence the classes by `own`.
scripts/s58_nuplan_errors.py makes the table of windows; scripts/s62_nuplan_h1.py gives the ego's values the change() that they would have had, had it been
detected as well as the human followers were.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import pandas as pd

from womdcut import kinematics as km
from womdcut.scenario import ScenarioArrays

AFTER_S = 3.0                                  # s, as H3's measure
STEPS = 31                                     # of 0.1 s in it, both ends included
SAME_M, LEAST_S = 1.5, 3.5                     # a track is the other recording car if it lies this close to it (m, median over the common time, s at least)
SAME_WAY = 0.7                                 # cosine of the angle between the headings of the two cars
ROUGH = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0)     # m/s2
KINDS = (len(ROUGH) + 1) * 2                   # classes of roughness and direction
SPEEDS = (0.5, 6.0)                            # m/s, classes of shares()
AROUND = 25                                    # windows on either side in the order of `own`, whose mean is taken


def track_of(s: ScenarioArrays, t0: float, other: ScenarioArrays, t1: float) -> int | None:
    """The track of s that is the recording car of `other`, None if there is none; t0, t1: the start of each segment, in s on one clock."""
    t, u, i = t0 + np.asarray(s.timestamps, float), t1 + np.asarray(other.timestamps, float), int(other.sdc_track_index)
    on, path = other.valid[i], other.global_xy(i)
    own = np.column_stack([np.interp(t, u[on], path[on, k], left=np.nan, right=np.nan) for k in (0, 1)])
    d = np.where(s.valid, np.hypot(*np.moveaxis(s.xyz[..., :2].astype(float) + s.origin[:2] - own, -1, 0)), np.nan)
    enough = s.is_vehicle & (np.isfinite(d).sum(1) >= LEAST_S * 10)
    enough[int(s.sdc_track_index)] = False
    if not enough.any():
        return None
    middle = np.full(len(d), np.inf)
    middle[enough] = np.nanmedian(d[enough], axis=1)
    return int(middle.argmin()) if middle.min() < SAME_M else None


def acceleration(s: ScenarioArrays, track: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of one track: the smoothed acceleration along the path (s44.long_acc), how much more that is by the kernel of the velocities, and the speed."""
    one = slice(track, track + 1)
    x = dataclasses.replace(s, sdc_track_index=0, **{n: getattr(s, n)[one] for n in ("object_id", "object_type", "valid", "xyz", "size", "heading", "vel")})
    k, narrow = km.smooth(x), km.smooth(x, acc_bandwidth=km.BANDWIDTH, acc_window=km.WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        along, more = ((a * k.vel[0]).sum(-1) / np.hypot(k.vel[0, :, 0], k.vel[0, :, 1]) for a in (k.acc[0], narrow.acc[0] - k.acc[0]))
    return along, more, k.speed[0]


def both_records(s: ScenarioArrays, t0: float, track: int, other: ScenarioArrays, t1: float) -> dict[str, np.ndarray]:
    """The car that is the track (track_of) of s and the recording car of `other`, at the steps of s: acceleration() by its own record (`own`, `own_more`,
    `speed`) and as detected (`seen`, `seen_more`, `seen_speed`), its `distance` from the car of s, whether they drive the `same_way`, how far the
    detected box is ahead of it (`offset`), and whether a window of AFTER_S begins there (`start`: every whole second with both accelerations throughout)."""
    t, u, i, ego = t0 + np.asarray(s.timestamps, float), t1 + np.asarray(other.timestamps, float), int(other.sdc_track_index), int(s.sdc_track_index)
    (seen, seen_more, seen_speed), mine = acceleration(s, track), acceleration(other, i)
    own, own_more, speed, x, y, heading = (np.interp(t, u, v, left=np.nan, right=np.nan) for v in (*mine, *other.global_xy(i).T, np.unwrap(other.heading[i].astype(float))))
    off = s.xyz[track, :, :2].astype(float) + s.origin[:2] - np.column_stack([x, y])
    known, start = np.isfinite(seen) & np.isfinite(own), np.zeros(len(t), dtype=bool)
    for a in range(0, len(t) - STEPS + 1, 10):
        start[a] = known[a:a + STEPS].all() and s.valid[ego, a]
    return {"own": own, "own_more": own_more, "speed": speed, "seen": seen, "seen_more": seen_more, "seen_speed": seen_speed,
            "distance": np.hypot(*(s.xyz[track, :, :2].astype(float) - s.xyz[ego, :, :2]).T), "same_way": np.cos(s.heading[track].astype(float) - s.heading[ego].astype(float)) > SAME_WAY,
            "offset": off[:, 0] * np.cos(heading) + off[:, 1] * np.sin(heading), "start": start}


def windows(s: ScenarioArrays, t0: float, track: int, other: ScenarioArrays, t1: float) -> pd.DataFrame:
    """One row for every window of both_records()."""
    d = both_records(s, t0, track, other, t1)
    dv = np.append(d["seen_speed"] - d["speed"], np.full(40, np.nan))
    rows = [(d["distance"][a], d["same_way"][a], rough(d["seen_more"][a:a + STEPS]), d["speed"][a], d["own"][a:a + STEPS].min(), d["seen"][a:a + STEPS].min(), d["offset"][a],
             (dv[a + 40] - 2 * dv[a + 20] + dv[a]) / 2) for a in np.flatnonzero(d["start"])]
    return pd.DataFrame(rows, columns=["distance", "same_way", "rough", "speed", "own", "seen", "offset", "response"])


def rough(more: np.ndarray) -> float:
    """The roughness of a track in a window; more: from acceleration()."""
    return float(np.sqrt(np.nanmean(more ** 2)))


def kinds(roughness: np.ndarray, same_way: np.ndarray) -> np.ndarray:
    """The class of roughness and direction, 0 to KINDS - 1."""
    return np.digitize(roughness, ROUGH) * 2 + np.asarray(same_way, dtype=np.int64)


class Detection:
    def __init__(self, table: pd.DataFrame, around: int = AROUND, classes: tuple[np.ndarray, int] | None = None) -> None:
        """table: the rows of windows(); classes: the class of each and how many there are, by default kinds(). Raises if a class has fewer than
        2 x `around` rows."""
        of, number = (kinds(table["rough"], table["same_way"]), KINDS) if classes is None else classes
        self.own, self.total, self.around = [], [], around
        for c in range(number):
            x = table[of == c].sort_values("own", kind="stable")
            if len(x) < 2 * around:
                raise ValueError(f"a class of cars seen twice has {len(x)} windows")
            self.own.append(x["own"].to_numpy(float))
            self.total.append(np.append(0.0, np.cumsum((x["seen"] - x["own"]).to_numpy(float))))

    def change(self, own: np.ndarray, share: np.ndarray) -> np.ndarray:
        """[n]: how much lower a car with these lowest accelerations `own` comes out where it is detected, the mean over the classes with the weights
        `share` [n, classes]: in each the mean of seen - own over `around` windows on either side in the order of `own` (fewer at an end)."""
        own, out = np.asarray(own, float), np.zeros(len(own))
        for c in np.flatnonzero(share.any(axis=0)):
            at = np.searchsorted(self.own[c], own)
            low, high = np.maximum(at - self.around, 0), np.minimum(at + self.around, len(self.own[c]))
            out += share[:, c] * (self.total[c][high] - self.total[c][low]) / (high - low)
        return out / share.sum(axis=1)


def as_detected(ev: pd.DataFrame, load: Callable[..., ScenarioArrays]) -> pd.DataFrame:
    """For the follower of each lane change of ev (uid, lag_track, t_x) `rough` of its track in the AFTER_S from the crossing on, and whether it drove the
    `same_way` as the recording car at the crossing. load: uid -> segment."""
    out = np.zeros((len(ev), 2))
    for uid, rows in pd.Series(np.arange(len(ev))).groupby(ev["uid"].to_numpy()):
        s = load(int(uid))
        for r, f, t in zip(rows, ev["lag_track"].to_numpy()[rows].astype(np.int64), ev["t_x"].to_numpy()[rows], strict=True):
            m = (s.timestamps >= t - 1e-9) & (s.timestamps <= t + AFTER_S + 1e-9)
            turned = np.cos(float(s.heading[f, m][0]) - float(s.heading[int(s.sdc_track_index), m][0]))
            out[r] = rough(acceleration(s, f)[1][m]), turned > SAME_WAY
    return pd.DataFrame({"rough": out[:, 0], "same_way": out[:, 1] > 0})


def shares(kind: np.ndarray, speed: np.ndarray, at: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """[len(at), KINDS]: how the followers with these classes kinds() and speeds are spread over the classes, among those in the class of speed (SPEEDS) of
    each of `at` (among all where that has none). weight: of each follower, default 1."""
    v, w = np.digitize(speed, SPEEDS), np.ones(len(kind)) if weight is None else weight
    by = np.stack([np.bincount(kind[i], w[i], minlength=KINDS) / w[i].sum() for i in (v == c if (v == c).any() else v >= 0 for c in range(len(SPEEDS) + 1))])
    return by[np.digitize(at, SPEEDS)]
