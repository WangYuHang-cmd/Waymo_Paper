"""What detection does to H3's measure on nuPlan, from recording cars that other recording cars detected.

H3 compares a lowest acceleration (scripts/s44_dev_response_dynamics.py, f_min_after). The ego is measured by itself, the human followers are detected,
and noise makes a lowest value lower. Several of nuPlan's cars recorded in one city at the same time. Where two came near each other, each is in its
own log with an exact track and in the log of the other as a detected vehicle: the same car, at the same time, measured twice.

  track_of()    the track of one segment that is the recording car of another
  windows()     that car's lowest acceleration in 3 s by its own track (`own`) and as detected (`seen`), from every whole second on, with its speed, its
                distance from the car that detected it, whether both drove the same way, how far the detected box is ahead of it (`offset`, m), and
                what detection does to H2's measure there (`response`: the change of the mean acceleration from one 2 s to the next, seen - own)
  Detection     seen - own as a function of these and of `own`: a car that brakes hard loses less by noise than one that hardly brakes; change()
  drives_same_way()   the last of these for the followers of lane changes
scripts/s58_nuplan_errors.py makes the table of windows; scripts/s62_nuplan_h1.py gives the ego's values the change() that they would have had, had it been
detected where the human followers are.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import pandas as pd

from womdcut import kinematics as km
from womdcut.scenario import ScenarioArrays

AFTER_S = 3.0                                  # s, as H3's measure
SAME_M, LEAST_S = 1.5, 3.5                     # a track is the other recording car if it lies this close to it (m, median over the common time, s at least)
DISTANCES = (15.0, 30.0, 45.0, 60.0)           # m from the car that detects
SPEEDS = (0.5, 6.0)                            # m/s
SAME_WAY = 0.7                                 # cosine of the angle between the headings of the two cars
PLACES = (len(DISTANCES) + 1) * 2              # classes of distance and direction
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


def acceleration(s: ScenarioArrays, track: int) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed acceleration along the path (s44.long_acc) and the speed of one track."""
    one = slice(track, track + 1)
    k = km.smooth(dataclasses.replace(s, sdc_track_index=0, **{n: getattr(s, n)[one] for n in ("object_id", "object_type", "valid", "xyz", "size", "heading", "vel")}))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (k.acc[0] * k.vel[0]).sum(-1) / np.hypot(k.vel[0, :, 0], k.vel[0, :, 1]), k.speed[0]


def windows(s: ScenarioArrays, t0: float, track: int, other: ScenarioArrays, t1: float) -> pd.DataFrame:
    """One row for every tenth step of s from which the track (track_of) has an acceleration in both records for AFTER_S."""
    t, u, i, ego = t0 + np.asarray(s.timestamps, float), t1 + np.asarray(other.timestamps, float), int(other.sdc_track_index), int(s.sdc_track_index)
    (seen, v_seen), (own, speed) = acceleration(s, track), acceleration(other, i)
    x, y = other.global_xy(i).T
    own, speed, x, y, heading = (np.interp(t, u, v, left=np.nan, right=np.nan) for v in (own, speed, x, y, np.unwrap(other.heading[i].astype(float))))
    off = s.xyz[track, :, :2].astype(float) + s.origin[:2] - np.column_stack([x, y])
    turned = np.cos(s.heading[track].astype(float) - s.heading[ego].astype(float))
    far = np.hypot(*(s.xyz[track, :, :2].astype(float) - s.xyz[ego, :, :2]).T)
    both, steps = np.isfinite(seen) & np.isfinite(own), int(round(AFTER_S * 10)) + 1
    dv = np.append(v_seen - speed, np.full(40, np.nan))
    rows = [(far[a], bool(turned[a] > SAME_WAY), speed[a], own[a:a + steps].min(), seen[a:a + steps].min(), off[a] @ [np.cos(heading[a]), np.sin(heading[a])],
             (dv[a + 40] - 2 * dv[a + 20] + dv[a]) / 2) for a in range(0, len(t) - steps + 1, 10) if both[a:a + steps].all() and s.valid[ego, a]]
    return pd.DataFrame(rows, columns=["distance", "same_way", "speed", "own", "seen", "offset", "response"])


def places(distance: np.ndarray, same_way: np.ndarray) -> np.ndarray:
    """The class of distance and direction, 0 to PLACES - 1."""
    return np.digitize(distance, DISTANCES) * 2 + np.asarray(same_way, dtype=np.int64)


class Detection:
    def __init__(self, table: pd.DataFrame, around: int = AROUND) -> None:
        """table: the rows of windows(). Raises if a class of place and speed has fewer than 2 x `around` of them."""
        of = places(table["distance"], table["same_way"]) * (len(SPEEDS) + 1) + np.digitize(table["speed"], SPEEDS)
        self.own, self.total, self.around = [], [], around
        for c in range(PLACES * (len(SPEEDS) + 1)):
            x = table[of == c].sort_values("own", kind="stable")
            if len(x) < 2 * around:
                raise ValueError(f"a class of cars seen twice has {len(x)} windows")
            self.own.append(x["own"].to_numpy(float))
            self.total.append(np.append(0.0, np.cumsum((x["seen"] - x["own"]).to_numpy(float))))

    def change(self, own: np.ndarray, speed: np.ndarray, share: np.ndarray) -> np.ndarray:
        """[n]: how much lower a car of this `speed` with these lowest accelerations `own` comes out where it is detected, the mean over the classes of places
        with the weights `share` [PLACES]: in each the mean of seen - own over `around` windows on either side in the order of `own` (fewer at an end)."""
        own, fast, out = np.asarray(own, float), np.digitize(speed, SPEEDS), np.zeros(len(own))
        for place in np.flatnonzero(share):
            for v in range(len(SPEEDS) + 1):
                i, c = fast == v, place * (len(SPEEDS) + 1) + v
                at = np.searchsorted(self.own[c], own[i])
                low, high = np.maximum(at - self.around, 0), np.minimum(at + self.around, len(self.own[c]))
                out[i] += share[place] * (self.total[c][high] - self.total[c][low]) / (high - low)
        return out / np.sum(share)


def drives_same_way(ev: pd.DataFrame, load: Callable[..., ScenarioArrays]) -> np.ndarray:
    """For each lane change of ev (uid, lag_track, t_x) whether the follower drives the same way as the recording car when it is crossed. load: uid -> segment."""
    out = np.zeros(len(ev), dtype=bool)
    for uid, rows in pd.Series(np.arange(len(ev))).groupby(ev["uid"].to_numpy()):
        s = load(int(uid))
        at, f = np.searchsorted(s.timestamps, ev["t_x"].to_numpy()[rows]).clip(0, s.n_steps - 1), ev["lag_track"].to_numpy()[rows].astype(np.int64)
        out[rows] = np.cos(s.heading[f, at].astype(float) - s.heading[int(s.sdc_track_index), at].astype(float)) > SAME_WAY
    return out
