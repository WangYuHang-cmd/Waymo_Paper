"""Cut-ins that are missed because the cutter's record ends first, and weights that make up for them.

A lane change counts only when the cutter C stays on record until it has crossed the line and then been in the new lane
for lanechange.DWELL_S. Records end mostly where a vehicle leaves the range of the recording vehicle's sensors or is
hidden from them, and those of vehicles that do not travel with it end soon. So of the cut-ins in front of other vehicles
more are missed than of those in front of the recording vehicle itself, and an odds ratio "in front of the SDC against in
front of others" comes out too high. Two steps make up for it.
1. Near rows: only the rows whose cutter is expected to be within NEAR m of the SDC attempts.AHEAD_S later, if both keep
   their velocities. A cut-in that starts farther out is hardly ever recorded to its end, and what is never recorded no
   weight brings back. The rule uses the state at the row's instant, before anything is known about a lane change.
2. Weights: a recorded cut-in stands for 1 / P cut-ins, P being the probability that such a cutter stays on record as
   long as the cut-in needed (inverse probability of censoring). P has two factors. Up to the instant at which the cutter
   touches the line: the share of the records of cutters with the same kind of follower (GROUPS) and in the same band of the
   expected distance (CELLS) that go on for so long. From there on: the same share among the near cutters that have touched
   the line, by kind of follower; a car that moves in front of a human follower is hidden by it more often than one that
   moves in front of the SDC. An attempt (womdcut.attempts) needs the first factor only.
The end of the segment cuts the rows of an instant alike, whatever their follower, and is not weighted.

For the opportunity row of C at the instant t (womdcut.opportunity; records as in womdcut.attempts.vehicle_records):
    group     the kind of its follower F: the SDC itself; a human beside the SDC (F drives with the SDC, i.e. the headings
              are less than attempts.WITH_SDC apart, and its centre is within BESIDE m of the SDC's along the SDC's
              heading and BESIDE_LAT m or more to its side, so in another lane); another human that drives with the SDC;
              a human that does not
    lon, lat  m, the place of F's centre from the SDC's along the SDC's heading and to its left
    near      see 1; cell = group * len(DISTANCES) + band of the expected distance
    left      s, how long C's record goes on after t, gaps shorter than attempts.GAP_S bridged
    seg_left  s, how long the segment goes on after t
    lost      the record ends GOES_ON_S or more before the segment does; one that ends with the segment is censored there
    need      s, of a row with a cut-in: t_x + DWELL_S - t, how long C had to stay on record for it to count
    line      s, of a row with a cut-in: t_touch - t, when it touched the line (NaN where the crossing was not observed that far
              back; the first factor then covers the whole need)
    touch     s, of a row with an attempt: t_reach - t, when it touched the line; reach m, how far over the line it came
    inside    C is inside one of its attempts at t
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from womdcut import attempt_rows as ar
from womdcut.lanechange import DWELL_S
from womdcut.opportunity import HORIZON

NEAR = 60.0           # m, expected distance from the SDC of the cutters of the near rows; as the limit of H1 itself
BANDS = (15.0, 30.0, 45.0)            # m, bands of the expected distance
BESIDE = 15.0         # m along the SDC's heading, centre to centre: a follower this close to the SDC, in another lane, is beside it
BESIDE_LAT = 1.5      # m across the SDC's heading, centre to centre: a follower closer than this is in the SDC's own lane
STEP = 0.1            # s, grid of the curves: the period of the records
LONGEST = 15.0        # s, end of the grid (a cut-in needs less than SEARCH_S + HORIZON + DWELL_S = 9.5 s)
GOES_ON_S = 1.0       # s, a record that ends less than this before the segment ends with it
TOL = 0.02            # s, tolerance on time differences (timestamps jitter by a few ms)
N = int(round(LONGEST / STEP))

GROUPS = ("sdc", "human_beside_sdc", "human_with_sdc", "human_other_direction")
DISTANCES = ("0-15 m", "15-30 m", "30-45 m", "45-60 m", "beyond_60_m")     # expected distance; the last holds no near row
CELLS = len(GROUPS) * len(DISTANCES)  # cell = group * len(DISTANCES) + band
SHOWN_S = (1, 2, 3, 4, 5, 6)          # s, where summary() gives the curves
KINDS = ((1, "sdc"), (0, "hdv"))
ROW = ["uid", "t", "cutter_id", "gb", "vb", "junction", "sdc", "y"]        # what columns() takes over from the rows


# ---- how long records last -------------------------------------------------------------------------

def counts(left: np.ndarray, lost: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """[2, N + 1]: how many records end in the interval [k, k + 1) * STEP after their row's instant, all and lost ones; the last
    column holds those that go on for LONGEST. The counts of parts of the rows add up. weight: how often each row counts
    (sum of the weights instead of a number of rows)."""
    x = np.asarray(left, dtype=float)
    if not (x >= -TOL).all():
        raise ValueError("a cutter that is not on record at the instant of its row")
    k, m = np.minimum(np.floor((x + TOL) / STEP), N).astype(np.int64), np.asarray(lost, dtype=bool)
    w = (None, None) if weight is None else (weight, weight[m])
    return np.stack([np.bincount(k, w[0], minlength=N + 1), np.bincount(k[m], w[1], minlength=N + 1)])


def curve(n: np.ndarray) -> np.ndarray:
    """[N + 1]: S(k * STEP), k = 0..N, the probability that a record goes on for k * STEP or longer (Kaplan-Meier) from
    counts(). A record that ends with the segment is at risk in the interval in which it ends, and is not lost."""
    at_risk = n[0][::-1].cumsum()[::-1].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        go_on = 1.0 - np.where(at_risk > 0, n[1] / at_risk, 0.0)
    return np.concatenate([[1.0], np.cumprod(go_on[:-1])])


def at(s: np.ndarray, tau: np.ndarray | float) -> np.ndarray:
    """S(tau) of a curve, linear between its points."""
    return np.interp(tau, np.arange(N + 1) * STEP, s)


def stays(curves: np.ndarray, which: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """[len(tau)]: S(tau) of each entry's own curve (`which`: its row in `curves`); ValueError where it is 0 or tau is NaN."""
    out = np.zeros(len(tau))
    for c in np.unique(which):
        out[which == c] = at(curves[c], tau[which == c])
    if not (out > 0).all():
        raise ValueError("an event without its times, or where no record lasts as long as it needed")
    return out


# ---- the rows --------------------------------------------------------------------------------------

def needed(rows: pd.DataFrame, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """[rows], [rows]: need and line of the rows with a cut-in (y == 1), NaN for the others. `events`: the lane changes of the
    same scenarios (womdcut.lanechange: uid, object_id, t_on, t_touch, t_x, valid). The cut-in of a row is the valid lane
    change of its cutter with t <= t_on < t + HORIZON, whatever its side: at junctions the side of the row's target lane can
    differ from that of the lane change it is part of (womdcut.opportunity compares corridors)."""
    need, line = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    hit = np.flatnonzero(rows["y"].to_numpy() == 1)
    ev = events[events["valid"].to_numpy(bool) & np.isfinite(events["t_on"].to_numpy(float))]
    q = pd.DataFrame({"uid": rows["uid"].to_numpy()[hit], "object_id": rows["cutter_id"].to_numpy()[hit],
                      "t": rows["t"].to_numpy(float)[hit], "row": hit})
    m = q.merge(ev[["uid", "object_id", "t_on", "t_touch", "t_x"]], on=["uid", "object_id"])
    m = m[(m["t"] <= m["t_on"]) & (m["t_on"] < m["t"] + HORIZON)].sort_values(["row", "t_on"]).drop_duplicates("row")
    if len(m) != hit.size:
        raise ValueError(f"{hit.size - len(m)} cut-ins without their lane change: events of other scenarios?")
    need[m["row"].to_numpy()] = m["t_x"].to_numpy() + DWELL_S - m["t"].to_numpy()
    line[m["row"].to_numpy()] = m["t_touch"].to_numpy(float) - m["t"].to_numpy()
    return need, line


def columns(rows: pd.DataFrame, records: pd.DataFrame, events: pd.DataFrame, tries: pd.DataFrame) -> pd.DataFrame:
    """The columns ROW of `rows` (opportunity rows with the bands gb and vb, also side and follower_id) and those of the module
    docstring, from the vehicle records (scripts/s25_attempts.py) and lane changes of the same scenarios and
    attempt_rows.tries of the rows."""
    c, t = ar.tracked(rows, records, "cutter"), rows["t"].to_numpy(float)
    expected = ar.at_instant(rows, records, "expected_dist", "cutter")
    lon, lat = (ar.at_instant(rows, records, k, "follower") for k in ("place_lon", "place_lat"))
    along, sdc = ar.with_sdc(rows, records), rows["sdc"].to_numpy() == 1
    if not (along[sdc].all() and (lon[sdc] == 0).all() and (lat[sdc] == 0).all()):
        raise ValueError("the SDC is not in its own place: records of other scenarios?")
    group = np.select([sdc, along & (np.abs(lon) <= BESIDE) & (np.abs(lat) >= BESIDE_LAT), along], [0, 1, 2], 3)
    near = expected <= NEAR
    band = np.where(near, np.digitize(expected, BANDS), len(DISTANCES) - 1)
    need, line = needed(rows, events)
    x = rows[ROW].assign(group=group, lon=lon, lat=lat, near=near, cell=group * len(DISTANCES) + band, left=c["end"].to_numpy() - t,
                         seg_left=c["t_last"].to_numpy() - t, need=need, line=line,
                         **{k: tries[k].to_numpy() for k in ("touch", "reach", "inside")})
    return x.assign(lost=x["seg_left"] - x["left"] >= GOES_ON_S - TOL)


# ---- curves and weights ------------------------------------------------------------------------------

def collect(acc: dict, x: pd.DataFrame) -> None:
    """Add to acc how long the records of one part (columns(), whole scenarios) last: `ends`, counts() of every cell, and
    `after`, those from the line on, of the near rows with an attempt by kind of follower."""
    ends, after = np.zeros((CELLS, 2, N + 1), dtype=np.int64), np.zeros((len(GROUPS), 2, N + 1), dtype=np.int64)
    for c, g in x.groupby("cell"):
        ends[int(c)] = counts(g["left"].to_numpy(), g["lost"].to_numpy())
    for i, g in on_the_line(x).groupby("group"):
        after[int(i)] = counts((g["left"] - g["touch"]).to_numpy(), g["lost"].to_numpy())
    acc["ends"], acc["after"] = acc.get("ends", 0) + ends, acc.get("after", 0) + after


def on_the_line(x: pd.DataFrame) -> pd.DataFrame:
    """The near rows whose attempt is recorded up to the line."""
    return x[x["near"].to_numpy(bool) & (x["touch"] <= x["left"] + TOL).to_numpy()]


def curves(acc: dict) -> tuple[np.ndarray, np.ndarray]:
    """[CELLS, N + 1] and [groups, N + 1]: the curves of collect()'s counts."""
    return np.stack([curve(n) for n in acc["ends"]]), np.stack([curve(n) for n in acc["after"]])


def weights(x: pd.DataFrame, cells: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[rows], [rows]: how many cut-ins a recorded one stands for, and how many attempts a recorded one (1 for the rows without
    one), from curves()."""
    cell, group = x["cell"].to_numpy(), x["group"].to_numpy()
    cut_in, attempt = np.ones(len(x)), np.ones(len(x))
    i = np.flatnonzero(x["y"].to_numpy() == 1)
    need, line = x["need"].to_numpy(float)[i], x["line"].to_numpy(float)[i]
    line = np.clip(np.where(np.isfinite(line), line, need), 0.0, need)
    cut_in[i] = 1.0 / (stays(cells, cell[i], line) * stays(after, group[i], need - line))
    j = np.flatnonzero(np.isfinite(x["touch"].to_numpy(float)))
    attempt[j] = 1.0 / stays(cells, cell[j], np.maximum(x["touch"].to_numpy(float)[j], 0.0))
    return cut_in, attempt


def expected_after(cells: np.ndarray, cell: np.ndarray, touch: np.ndarray) -> list[float]:
    """The shares of `after_touching_the_line` in summary() if the cutters that touch the line `touch` s after their row were lost
    from then on as all cutters of their cells are."""
    touch = np.maximum(touch, 0.0)
    return [float(np.mean(stays(cells, cell, touch + s) / stays(cells, cell, touch))) for s in SHOWN_S]


def summary(acc: dict) -> dict:
    """How long the records last, by kind of follower: the number of rows; the share of the cutters still on record SHOWN_S after
    the row (all rows, near rows, and by expected distance), and after an attempt touched the line."""
    ends, seconds = acc["ends"].reshape(len(GROUPS), len(DISTANCES), 2, N + 1), np.array(SHOWN_S, dtype=float)

    def shown(n: np.ndarray) -> list[float] | None:
        return [round(float(v), 4) for v in at(curve(n), seconds)] if n[0].any() else None

    return {"seconds_shown": list(SHOWN_S),
            "rows": {g: {"all": int(ends[i, :, 0].sum()), "near": int(ends[i, :-1, 0].sum())} for i, g in enumerate(GROUPS)},
            "still_on_record": {g: {"all": shown(ends[i].sum(axis=0)), "near": shown(ends[i, :-1].sum(axis=0)),
                                    **{d: shown(ends[i, j]) for j, d in enumerate(DISTANCES)}} for i, g in enumerate(GROUPS)},
            "after_touching_the_line": {g: {"attempts": int(acc["after"][i, 0].sum()), "still_on_record": shown(acc["after"][i])}
                                        for i, g in enumerate(GROUPS)}}
