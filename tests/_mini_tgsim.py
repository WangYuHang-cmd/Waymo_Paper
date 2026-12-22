"""A synthetic TGSIM site in the format of the released files, with exactly known traffic.

Ground truth lives in road coordinates: arc length s along a circular (or straight) road and offset d from its axis, positive
to the LEFT of travel, both in metres. Lanes are numbered from the right, lane k is centred at d = (k - 1) * WIDTH. A car keeps
its speed along s and moves sideways with the quintic profile of womdcut.synth: d(tau) = WIDTH (10 tau^3 - 15 tau^4 + 6 tau^5).
The release shows the road in image axes (y down) and, if `mirrored`, flipped, as TGSIM does for some runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import tgsim

WIDTH = 3.7
LABELS = (4, 3, 2, 1)            # right to left, as the I-90/I-94 sites: 1 is the innermost lane
RAMP = (150.0, 420.0)            # m, stretch of the acceleration lane (lane 0, label 4)


@dataclass(frozen=True)
class Car:
    """One vehicle: in view from t_in to t_out (s); `changes` = (start time, duration, +1 to the left / -1 to the right)."""

    vehicle: int
    lane: int
    s0: float                                  # position at t = 0, m
    speed: float = 25.0
    changes: tuple[tuple[float, float, int], ...] = ()
    t_in: float = 0.0
    t_out: float = 40.0
    length: float = 5.0
    large: bool = False
    automated: bool = False

    def offset(self, t: np.ndarray) -> np.ndarray:
        d = np.full(np.shape(t), (self.lane - 1) * WIDTH)
        for start, duration, side in self.changes:
            q = np.clip((t - start) / duration, 0.0, 1.0)
            d = d + side * WIDTH * q ** 3 * (10 - 15 * q + 6 * q ** 2)
        return d

    def crossing(self, i: int = 0) -> float:
        """Time at which the centre crosses the line in change i (the middle of the symmetric profile)."""
        return self.changes[i][0] + 0.5 * self.changes[i][1]


@dataclass(frozen=True)
class Axis:
    """Axis of the road in the ground frame (x, y; y to the left of x): start heading and curvature."""

    heading: float = 0.0
    curvature: float = 0.0
    start: tuple[float, float] = (300.0, 900.0)

    def point(self, s, d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.heading + self.curvature * np.asarray(s)
        if self.curvature:
            x = (np.sin(h) - np.sin(self.heading)) / self.curvature
            y = -(np.cos(h) - np.cos(self.heading)) / self.curvature
        else:
            x, y = np.asarray(s) * np.cos(h), np.asarray(s) * np.sin(h)
        return self.start[0] + x - d * np.sin(h), self.start[1] + y + d * np.cos(h), h

    def offset_of(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Offset d of ground positions beside a curved axis: radius minus the distance from the centre of the circle."""
        r = 1.0 / self.curvature
        cx, cy = self.start[0] - r * np.sin(self.heading), self.start[1] + r * np.cos(self.heading)
        return np.sign(r) * (abs(r) - np.hypot(x - cx, y - cy))


def traffic(seed: int = 0, n: int = 60, t_end: float = 40.0) -> list[Car]:
    """Cars that fill lanes 1-3 and define the lanes: ids 1000 and up, no lane change, in view all the time."""
    rng = np.random.default_rng(seed)
    return [Car(1000 + i, 1 + i % 3, -200.0 + 14.0 * i, 25.0 + rng.uniform(-0.3, 0.3), t_out=t_end, large=i % 10 == 0,
                length=12.0 if i % 10 == 0 else 5.0) for i in range(n)]


def merging(n: int = 12) -> list[Car]:
    """Cars that appear on the acceleration lane at its start and leave it to the left before its end: ids 5000 and up."""
    out = []
    for i in range(n):
        t_in = 1.0 + 2.5 * i
        out.append(Car(5000 + i, 0, RAMP[0] - 25.0 * t_in, 25.0, changes=((t_in + 5.0 + 0.1 * (i % 4), 4.0, +1),), t_in=t_in))
    return out


def truth(cars: list[Car]) -> pd.DataFrame:
    """True rows: vehicle, step, s, d, lane (nearest lane centre)."""
    out = []
    for c in cars:
        step = np.arange(round(c.t_in * 10), round(c.t_out * 10))
        t = step / 10
        s, d = c.s0 + c.speed * t, c.offset(t)
        out.append(pd.DataFrame({"vehicle": c.vehicle, "step": step, "s": s, "d": d,
                                 "lane": np.clip(np.rint(d / WIDTH + 1), 0, 3).astype(int), "speed": c.speed, "length": c.length,
                                 "large": c.large, "automated": c.automated}))
    d = pd.concat(out, ignore_index=True)
    return d[(d["s"] >= 0.0) & (d["s"] <= 1000.0)].reset_index(drop=True)


def release(rows: pd.DataFrame, axis: Axis = Axis(), mirrored: bool = False, noise: float = 0.02, seed: int = 0,  # noqa: B008
            run: int = 1) -> pd.DataFrame:
    """The rows as TGSIM releases them (columns and spellings of 6a6e-vfvi), y down, flipped if `mirrored`. `noise` (m): without
    any, a car at constant speed on a straight road is exactly linear in time and counts as interpolated (R6)."""
    x, y, _ = axis.point(rows["s"].to_numpy(), rows["d"].to_numpy())
    rng = np.random.default_rng(seed)
    x, y = x + rng.normal(0, noise, x.size), y + rng.normal(0, noise, x.size)
    return pd.DataFrame({
        "ID": rows["vehicle"], "time": rows["step"] / 10, "xloc_kf": np.round(x + 1000.0, 6),
        "yloc_kf": np.round(y + 1000.0 if mirrored else 3000.0 - y, 6), "lane_kf": [LABELS[k] for k in rows["lane"]],
        "speed_kf": rows["speed"], "acceleration_kf": 0.0, "length_smoothed": rows["length"], "width_smoothed": 2.0,
        "type_most_common": np.where(rows["large"], "large-vehicle", "small-vehicle"),
        "av": np.where(rows["automated"], "yes", "no"), "run_index": run})


def write_release(released: pd.DataFrame, path: Path) -> Path:
    """CSV as exported by the portal: every value quoted, thousands separators."""
    def cell(v) -> str:
        return v if isinstance(v, str) else f"{v:,.6f}".rstrip("0").rstrip(".")
    text = [",".join(f'"{c}"' for c in released.columns)]
    text += [",".join(f'"{cell(v)}"' for v in row) for row in released.itertuples(index=False)]
    path.write_text("\n".join(text) + "\n")
    return path


SPEC = tgsim.SiteSpec("mini", "synthetic", (LABELS,))


def site(cars: list[Car], tmp_path: Path, spec: tgsim.SiteSpec = SPEC, **kw) -> tuple[pd.DataFrame, list[tgsim.Road], dict]:
    """The adapter's tables of a synthetic site, through a CSV file."""
    return tgsim.site_tables(write_release(release(truth(cars), **kw), tmp_path / "mini.csv"), spec)
