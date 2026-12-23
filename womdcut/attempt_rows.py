"""Attempts and vehicle records (tables of scripts/s25_attempts.py) joined to the opportunity rows of
womdcut.opportunity. All functions take pandas DataFrames of one or several whole scenarios.

An opportunity is (uid, t, cutter_id, side, follower_id), the unit of womdcut.opportunity.one_row_per_opportunity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from womdcut.opportunity import HORIZON, OPPORTUNITY

MOVE = ("uid", "cutter_id", "side")            # what an attempt and the opportunities of its cutter on its side share
EPS = 1e-6                                     # s, tolerance on equal times
SAME_T, SPAN = 0.01, 1000.0                    # s: tolerance on an instant of the grid; more than a segment lasts
SIDE_BY_SIDE = 2.5                             # m, least distance between the centrelines of lanes that run side by side


def side_by_side(att: pd.DataFrame) -> np.ndarray:
    """bool: the lanes A and B of each attempt ran side by side as long as it lasted: their centrelines at least
    SIDE_BY_SIDE apart and neither a junction lane, so that the midline is a lane line (womdcut.attempts)."""
    return (~att["junction"].to_numpy(bool)) & (att["sep_min"].to_numpy(float) >= SIDE_BY_SIDE)


def credit(rows: pd.DataFrame, att: pd.DataFrame) -> pd.DataFrame:
    """The opportunity each attempt is credited to, one row per credited attempt: the columns of OPPORTUNITY and `attempt`,
    the attempt's position in `att`.

    rows: opportunity rows as stored (several per opportunity where the map splits the target lane), every lag gap, not
    only the rows of an analysis, so that the nearest follower is the nearest one there is.
    The candidates of an attempt are the rows of its cutter and side at the instant t with t <= t_on < t + HORIZON
    whose target lane lies in the corridor of the attempt's lane B; the credit goes to the nearest follower
    (lag_dist). An attempt without a candidate (no follower within reach, a cutter below the opportunity table's
    minimum speed) is credited to none."""
    a = att[[*MOVE, "t_on", "corridor_b"]].reset_index(drop=True)
    a["attempt"] = np.arange(len(a))
    cand = rows[[*OPPORTUNITY, "lane_b", "lag_dist"]].merge(a[[*MOVE, "t_on", "attempt"]], on=list(MOVE))
    cand = cand[(cand["t"] <= cand["t_on"]) & (cand["t_on"] < cand["t"] + HORIZON)]
    lanes = a[["attempt", "corridor_b"]].explode("corridor_b").rename(columns={"corridor_b": "lane_b"})
    cand = cand.merge(lanes.dropna().astype({"lane_b": np.int64}), on=["attempt", "lane_b"])
    cand = cand.sort_values(["attempt", "lag_dist", "lane_b", "follower_id"], kind="stable")
    return cand.drop_duplicates("attempt")[[*OPPORTUNITY, "attempt"]].reset_index(drop=True)


def credited(rows: pd.DataFrame, credits: pd.DataFrame) -> np.ndarray:
    """bool: the opportunity of each row holds one of `credits` (rows of credit())."""
    if len(rows) == 0 or len(credits) == 0:
        return np.zeros(len(rows), dtype=bool)
    keys = list(OPPORTUNITY)
    return pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(credits[keys]))


def inside(rows: pd.DataFrame, att: pd.DataFrame) -> np.ndarray:
    """bool: the cutter of each row is strictly inside one of its attempts at the row's instant, on either side
    (t_on < t <= t_end; the instant that holds the onset itself is not inside)."""
    m = pd.DataFrame({"uid": rows["uid"].to_numpy(), "cutter_id": rows["cutter_id"].to_numpy(), "t": rows["t"].to_numpy(),
                      "row": np.arange(len(rows))}).merge(att[["uid", "cutter_id", "t_on", "t_end"]], on=["uid", "cutter_id"])
    hit = m.loc[(m["t_on"] < m["t"]) & (m["t"] <= m["t_end"]), "row"].unique()
    out = np.zeros(len(rows), dtype=bool)
    out[hit] = True
    return out


def at_instant(rows: pd.DataFrame, rec: pd.DataFrame, column: str, who: str) -> np.ndarray:
    """float, per row: the entry of `column` (with_sdc, expected_dist, place_lon or place_lat of womdcut.attempts.vehicle_records)
    for the row's cutter (`who` = "cutter") or follower ("follower") at the row's instant. ValueError where the records do
    not hold that vehicle at that instant."""
    ids = pd.concat([rec[["uid", "object_id"]],
                     pd.DataFrame({"uid": rows["uid"].to_numpy(), "object_id": rows[f"{who}_id"].to_numpy()})], ignore_index=True)
    code = ids.groupby(["uid", "object_id"], sort=False).ngroup().to_numpy().astype(float)
    n = rec["grid_t"].map(len).to_numpy()
    key = np.repeat(code[:len(rec)], n) * SPAN + np.concatenate([*rec["grid_t"], np.zeros(0)]).astype(float)
    value = np.concatenate([*rec[column], np.zeros(0)]).astype(float)
    order = np.argsort(key, kind="stable")
    key, value = key[order], value[order]
    want = code[len(rec):] * SPAN + rows["t"].to_numpy(float)
    at = np.searchsorted(key, want - SAME_T)
    found = at < key.size
    found[found] = np.abs(key[at[found]] - want[found]) <= SAME_T
    if not found.all():
        raise ValueError("rows whose vehicle has no record at their instant: tables of other scenarios?")
    return value[at]


def with_sdc(rows: pd.DataFrame, rec: pd.DataFrame) -> np.ndarray:
    """bool, per row: at the row's instant its follower drives with the SDC, i.e. the two headings are less than
    attempts.WITH_SDC apart."""
    value = at_instant(rows, rec, "with_sdc", "follower")
    if not (value >= 0).all():
        raise ValueError("rows whose follower has no state at their instant: tables of other scenarios?")
    return value == 1


def tries(rows: pd.DataFrame, raw: pd.DataFrame, att: pd.DataFrame) -> pd.DataFrame:
    """For each row, in row order, the attempt credited to its opportunity (credit): `touch` (s), how long after the row's
    instant it touches the line (t_reach), and `reach` (m), how far over the line it comes (reach_max), both NaN for the
    rows without one; and `inside`: the cutter is inside one of its attempts at that instant."""
    c = credit(raw, att)
    which = c["attempt"].to_numpy(int)
    c = c.assign(t_reach=att["t_reach"].to_numpy(float)[which], reach=att["reach_max"].to_numpy(float)[which])
    m = rows[list(OPPORTUNITY)].merge(c.drop_duplicates(list(OPPORTUNITY)), on=list(OPPORTUNITY), how="left")
    return pd.DataFrame({"touch": m["t_reach"].to_numpy(float) - rows["t"].to_numpy(float), "reach": m["reach"].to_numpy(float),
                         "inside": inside(rows, att)})


def tracked(rows: pd.DataFrame, rec: pd.DataFrame, who: str) -> pd.DataFrame:
    """For each row, in row order, the record of its cutter (`who` = "cutter") or follower ("follower") at the row's
    instant t: `end`, the last time of the run of valid states that holds t (NaN when none does), the box `length` (m)
    and the segment's last time `t_last` (both NaN only for a vehicle without a valid state up to t)."""
    who_id = rows[f"{who}_id"].to_numpy()
    ids = pd.concat([rec[["uid", "object_id"]], pd.DataFrame({"uid": rows["uid"].to_numpy(), "object_id": who_id})],
                    ignore_index=True)
    code = ids.groupby(["uid", "object_id"], sort=False).ngroup().to_numpy()
    n = rec["run_start"].map(len).to_numpy()
    runs = pd.DataFrame({"code": np.repeat(code[:len(rec)], n), "length": np.repeat(rec["length"].to_numpy(float), n),
                         "t_last": np.repeat(rec["t_last"].to_numpy(float), n),
                         "start": np.concatenate([*rec["run_start"], np.zeros(0)]),
                         "end": np.concatenate([*rec["run_end"], np.zeros(0)])})
    query = pd.DataFrame({"code": code[len(rec):], "t": rows["t"].to_numpy(float) + EPS, "row": np.arange(len(rows))})
    m = pd.merge_asof(query.sort_values("t", kind="stable"), runs.sort_values("start", kind="stable"),
                      left_on="t", right_on="start", by="code").sort_values("row")
    held = (m["end"] >= m["t"] - 2 * EPS).to_numpy()
    return pd.DataFrame({"end": np.where(held, m["end"], np.nan), "t_last": m["t_last"].to_numpy(),
                         "length": m["length"].to_numpy()}, index=rows.index)

