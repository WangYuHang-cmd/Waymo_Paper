"""Which segments of WOMD were recorded on the same stretch of street (post hoc, deviations D6 and V4).

WOMD names no street and gives no date, and every segment has coordinates of its own: those of one map, moved by an unknown shift. But a lane of that map
has the same shape in every segment that shows it. Two segments show the same streets if several lanes of different shapes lie at one and the same
shift. common_frames() brings the segments of a split into common coordinates by this rule, one after the other; stretches() then numbers the squares of
these coordinates, apart for the quarter of the compass towards which the SDC drives.

Read are the maps and the SDC's own path and heading: no other vehicle, no lane change, no gap.

    table(split)               uid, frame, x_m, y_m, heading of every scenario of the split in the store
    stretches(table, cell_m)   uid -> the number of its stretch of street
    lane_table(split, table)   uid, lane, road_lane: the lanes outside junctions near the SDC's path by their number on the map of the segment, and a number
                               that is the same in every segment that shows the lane

A segment whose map has too few lanes to be told has a frame, and so a stretch, of its own.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from womdcut import store
from womdcut.scenario import KIND_LANE, LANE_FREEWAY, LANE_SURFACE_STREET, ScenarioArrays

LEAST = 5                 # lanes of different shapes that two segments must show at one shift
POINTS = 20               # points of a lane, 0.5 m apart, from which on its shape counts: shorter ones look alike
SHIFT = 60                # cm, half the width of the square within which shifts are taken as one, and a little
SAME = 100                # cm, within which a lane of a shape is one that is known already
REACH = 80.0              # m: lanes that pass closer than this to the SDC's path (a cutter of H1's rows is at most 60 m from the SDC)
ONE_LANE = 50             # cm: the starts of one lane, and its ends, lie closer than this to each other in the segments that show it
MIX = np.array([1000003, 998244353, 1000000007, 2147483647, 6700417], dtype=np.uint64)


def lanes_of(s: ScenarioArrays) -> np.ndarray:
    """[lanes, 3], int64: a code of the shape of each lane of the map (its number of points and, to 5 cm, where its middle and its end lie from its
    start), and where the lane starts, in cm."""
    m = s.map
    if m is None:
        return np.zeros((0, 3), dtype=np.int64)
    lanes = np.flatnonzero((m.kind == KIND_LANE) & np.isin(m.subtype, (LANE_FREEWAY, LANE_SURFACE_STREET)) & (m.n_pts >= POINTS))
    first, n, p = m.pt_start[lanes], m.n_pts[lanes], m.points[:, :2].astype(np.float64)
    shape = np.column_stack([n, np.rint((p[first + n - 1] - p[first]) * 20), np.rint((p[first + n // 2] - p[first]) * 20)]).astype(np.int64).astype(np.uint64)
    code = (shape * MIX).sum(1) ^ (shape[:, 1] << np.uint64(40)) ^ (shape[:, 4] << np.uint64(20))
    return np.column_stack([code.astype(np.int64), np.rint((p[first] + s.origin[:2]) * 100).astype(np.int64)])


def place_of(s: ScenarioArrays) -> tuple[float, float, float]:
    """x and y in cm and the heading of the SDC in the middle of the steps at which it is recorded."""
    i = s.sdc_track_index
    on = np.flatnonzero(s.valid[i])
    middle = on[len(on) // 2]
    x, y = np.rint((s.xyz[i, middle, :2].astype(float) + s.origin[:2]) * 100)
    return float(x), float(y), float(s.heading[i, middle])


class Frames:
    """Common coordinates that grow: each is a node, and one that was found to lie in another points to it, with the shift between them."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.shift: list[tuple[int, int]] = []

    def new(self) -> int:
        self.parent.append(len(self.parent))
        self.shift.append((0, 0))
        return len(self.parent) - 1

    def root(self, c: int) -> tuple[int, int, int]:
        """the frame in which c lies, and what to add to coordinates of c"""
        path, x, y = [], 0, 0
        while self.parent[c] != c:
            path.append((c, x, y))
            x, y, c = x + self.shift[c][0], y + self.shift[c][1], self.parent[c]
        for d, dx, dy in path:
            self.parent[d], self.shift[d] = c, (x - dx, y - dy)
        return c, x, y

    def join(self, c: int, to: int, shift: tuple[int, int]) -> None:
        self.parent[c], self.shift[c] = to, shift


def common_frames(lanes: dict[int, np.ndarray], seed: int = 1) -> dict[int, tuple[int, int, int]]:
    """uid -> its frame and what to add to its own coordinates, in cm, from uid -> lanes_of() it. The segments come in random order. The shift at which
    the most shapes agree, LEAST at least, wins; if a segment agrees with two frames, these become one."""
    frames, known, found = Frames(), defaultdict(list), {}                               # known: shape -> (frame, x, y) of the lanes of this shape
    for u in np.random.default_rng(seed).permutation(np.array(sorted(lanes), dtype=np.int64)).tolist():
        rows, votes, exact = lanes[u].tolist(), defaultdict(set), defaultdict(list)
        for shape, x, y in rows:
            for c, X, Y in known.get(shape, ()):
                r, a, b = frames.root(c)
                dx, dy = X + a - x, Y + b - y
                for g in (0, 1):                                                          # two grids of 1 m, half a metre apart: no shift lies at an edge of both
                    votes[r, g, (dx + 50 * g) // 100, (dy + 50 * g) // 100].add(shape)
                exact[r].append((dx, dy))
        best: dict[int, tuple[int, int, int]] = {}
        for (r, g, a, b), shapes in votes.items():
            if len(shapes) >= LEAST and len(shapes) > best.get(r, (0,))[0]:
                best[r] = (len(shapes), a * 100 + 50 - 50 * g, b * 100 + 50 - 50 * g)
        shift = {}
        for r, (_, a, b) in best.items():
            near = np.array([(dx, dy) for dx, dy in exact[r] if abs(dx - a) <= SHIFT and abs(dy - b) <= SHIFT])
            shift[r] = tuple(int(v) for v in np.median(near, axis=0))
        if shift:
            main = max(shift, key=lambda r: best[r][0])
            for r in shift:
                if r != main:
                    frames.join(r, main, (shift[main][0] - shift[r][0], shift[main][1] - shift[r][1]))
            found[u] = (main, *shift[main])
        else:
            found[u] = (frames.new(), 0, 0)
        c, a, b = found[u]
        for shape, x, y in rows:
            at = [(X + o[1] - x - a, Y + o[2] - y - b) for d, X, Y in known.get(shape, ()) if (o := frames.root(d))[0] == c]
            if not any(abs(dx) < SAME and abs(dy) < SAME for dx, dy in at):
                known[shape].append((c, x + a, y + b))
    out = {}
    for u, (c, a, b) in found.items():
        r, x, y = frames.root(c)
        out[u] = (r, a + x, b + y)
    return out


def table(split: str) -> pd.DataFrame:
    """uid, frame, x_m, y_m (common coordinates of the frame) and heading of the SDC in the middle of every scenario of `split`."""
    lanes, place = {}, {}
    for part in store.list_parts(split):
        for s in store.read_part(split, part):
            lanes[int(s.uid)], place[int(s.uid)] = lanes_of(s), place_of(s)
    at = common_frames(lanes)
    rows = [(u, at[u][0], (x + at[u][1]) / 100, (y + at[u][2]) / 100, h) for u, (x, y, h) in place.items()]
    return pd.DataFrame(rows, columns=["uid", "frame", "x_m", "y_m", "heading"])


def lanes_near(s: ScenarioArrays) -> np.ndarray:
    """[lanes, 5], int64: the number on the map of each lane outside junctions that passes within REACH of the SDC's path, and where it starts and ends (x, y,
    x, y in cm)."""
    m, i = s.map, s.sdc_track_index
    if m is None:
        return np.zeros((0, 5), dtype=np.int64)
    lanes = np.flatnonzero((m.kind == KIND_LANE) & np.isin(m.subtype, (LANE_FREEWAY, LANE_SURFACE_STREET)) & ~m.interpolating & (m.n_pts >= 2))
    if not len(lanes):
        return np.zeros((0, 5), dtype=np.int64)
    first, n, p = m.pt_start[lanes], m.n_pts[lanes], m.points[:, :2].astype(np.float64)
    thin = [np.append(np.arange(a, a + k, 4), a + k - 1) for a, k in zip(first, n, strict=True)]        # a point every 2 m, and the last
    path = s.xyz[i, s.valid[i], :2].astype(np.float64)[::5]
    away = np.sqrt(((p[np.concatenate(thin)][:, None] - path[None]) ** 2).sum(-1).min(1))
    close = np.minimum.reduceat(away, np.cumsum([0, *map(len, thin[:-1])])) <= REACH
    ends = np.column_stack([p[first], p[first + n - 1]]) + np.tile(s.origin[:2], 2)
    return np.column_stack([m.feat_id[lanes], np.rint(ends * 100).astype(np.int64)])[close]


def same_lanes(frame: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """A number for each row of ends [rows, 4] (common coordinates in cm): the same for rows of one frame whose starts and whose ends form chains with steps of
    at most ONE_LANE in either coordinate."""
    code = np.unique(frame, return_inverse=True)[1].astype(np.int32)
    for v in (*ends.T, *ends.T):                                                           # twice: a later coordinate can part what an earlier one had joined
        order = np.lexsort((v, code))
        new = np.append(True, (np.diff(v[order]) > ONE_LANE) | (np.diff(code[order]) != 0)) if len(v) else np.zeros(0, dtype=bool)
        code[order] = np.cumsum(new, dtype=np.int32) - 1
    return code.astype(np.int64)


def lane_rows(split: str, d: pd.DataFrame, parts: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """uid [rows], lane [rows] and ends [rows, 4] (int32, common coordinates in cm) of the lanes_near() every scenario of these parts of `split`; d: its table()."""
    at, uid, lane, ends = d.set_index("uid"), [], [], []
    for part in parts:
        for s in store.read_part(split, part):
            own, there, q = place_of(s), at.loc[int(s.uid)], lanes_near(s)
            uid.append(np.full(len(q), int(s.uid), dtype=np.int64))
            lane.append(q[:, 0])
            ends.append((q[:, 1:] + np.tile(np.rint([there["x_m"] * 100 - own[0], there["y_m"] * 100 - own[1]]).astype(np.int64), 2)).astype(np.int32))
    uid = np.concatenate(uid)                                                              # one after the other: a split has millions of rows
    lane = np.concatenate(lane)
    return uid, lane, np.concatenate(ends)


def numbered(d: pd.DataFrame, uid: np.ndarray, lane: np.ndarray, ends: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"uid": uid, "lane": lane, "road_lane": same_lanes(d.set_index("uid")["frame"].reindex(uid).to_numpy(), ends)})


def lane_table(split: str, d: pd.DataFrame) -> pd.DataFrame:
    """uid, lane and road_lane (see above) of every scenario of `split`; d: its table()."""
    return numbered(d, *lane_rows(split, d, store.list_parts(split)))


def stretches(d: pd.DataFrame, cell_m: float) -> pd.Series:
    """uid -> the number of the stretch of street: the frame, the square of cell_m and the quarter of the compass."""
    of = [d["frame"], np.floor(d["x_m"] / cell_m), np.floor(d["y_m"] / cell_m), np.rint(d["heading"] / (np.pi / 2)).astype(np.int64) % 4]
    return pd.Series(pd.MultiIndex.from_arrays(of).factorize()[0], index=pd.Index(d["uid"].astype(np.int64)))
