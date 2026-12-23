"""How many lanes lie between a follower and the edge of the road on the side where one drives slowly: the right, or the left where traffic keeps left.

Drivers enter some lanes of a road more often than others whoever drives there. The number of lanes is a covariate of womdcut.beside.

    lanes_outside(g, lane, xy, side)     from the place on the lane `lane` nearest to xy, neighbour by neighbour towards `side`
    from_store(index, keeps_left)        the same for opportunity rows: the lane of a row is its target lane (lane_b), the place that of its follower
"""
from __future__ import annotations

from collections.abc import Callable, Container

import numpy as np
import pandas as pd
import pyarrow as pa

from womdcut import attempts, store
from womdcut import lanegraph as lg
from womdcut.scenario import ScenarioArrays

LEFT, RIGHT = 0, 1             # columns of womdcut.attempts.neighbour_table
MOST = 8                       # lanes counted at most
UNKNOWN = -1                   # the lane is not on the map


def nearest(g: lg.LaneGraph, lane: int, xy: np.ndarray) -> int:
    """The point (row of the lane point arrays) of the lane nearest to xy."""
    a, n = int(g.pt_start[lane]), int(g.n_pts[lane])
    return a + int(np.argmin(((g.xy[a:a + n] - xy) ** 2).sum(1)))


def lanes_outside(g: lg.LaneGraph, neighbours: np.ndarray, lane: int, xy: np.ndarray, side: int) -> int:
    """neighbours: attempts.neighbour_table(g). A lane counts once, so that a ring of neighbour entries ends."""
    seen, p = {lane}, nearest(g, lane, xy)
    while len(seen) <= MOST and (other := int(neighbours[p, side])) >= 0 and other not in seen:
        seen.add(other)
        p = nearest(g, other, g.xy[p])
    return len(seen) - 1


def of_rows(s: ScenarioArrays, rows: pd.DataFrame, side: int) -> np.ndarray:
    """lanes_outside for the rows (t, follower_id, lane_b) of one scenario; UNKNOWN where the map has no such lane."""
    g = lg.build(s.map)
    neighbours, track = attempts.neighbour_table(g), {int(o): i for i, o in enumerate(s.object_id)}
    t, who, lane = (rows[k].to_numpy() for k in ("t", "follower_id", "lane_b"))
    out, known = np.full(len(rows), UNKNOWN), {}
    for i in range(len(rows)):
        ln = known.setdefault(int(lane[i]), g.lane_index(int(lane[i])))
        if ln >= 0:
            step = int(np.argmin(np.abs(s.timestamps - t[i])))
            out[i] = lanes_outside(g, neighbours, ln, s.xyz[track[int(who[i])], step, :2].astype(float), side)
    return out


def from_store(index: pa.Table, keeps_left: Container[int] = ()) -> Callable[[pd.DataFrame], np.ndarray]:
    """of_rows for rows (uid, t, follower_id, lane_b) of several scenarios of the store with the index `index` (store.read_index); keeps_left:
    the scenarios (uid) where traffic keeps left."""

    def count(rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), UNKNOWN)
        for uid, at in rows.groupby("uid").indices.items():
            out[at] = of_rows(store.load_scenario(int(uid), index=index), rows.iloc[at], LEFT if int(uid) in keeps_left else RIGHT)
        return out

    return count
