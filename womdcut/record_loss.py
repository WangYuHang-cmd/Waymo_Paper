"""Cut-ins that are missed because the cutter's record ends first, and an odds ratio that makes up for them.

A lane change counts only when the cutter C stays on record until it has crossed the line and then been in the new lane
for lanechange.DWELL_S. Records end mostly where a vehicle leaves the range of the recording vehicle's sensors, and
those of vehicles that do not travel with it end soon. So of the cut-ins in front of other vehicles more are missed than
of those in front of the recording vehicle itself, and an odds ratio "in front of the SDC against in front of others"
comes out too high. Two steps make up for it.
1. Near rows: only the rows whose cutter is expected to be within NEAR m of the SDC attempts.AHEAD_S later, if both keep
   their velocities. A cut-in that starts farther out is hardly ever recorded to its end, and what is never recorded no
   weight brings back. The rule uses the state at the row's instant, before anything is known about a lane change.
2. Weights: a recorded cut-in stands for 1 / S cut-ins, S being the probability that the record of a cutter alike in the
   kind of its follower and in its expected distance (CELLS) lasts as long as this cut-in needed (inverse probability of
   censoring). This is right if the end of a record has nothing to do with the lane change among such cutters; `checks`
   tests it.

For the opportunity row of C at the instant t (womdcut.opportunity; records as in womdcut.attempts.vehicle_records):
    left      s, how long C's record goes on after t, gaps shorter than attempts.GAP_S bridged
    seg_left  s, how long the segment goes on after t
    lost      the record ends GOES_ON_S or more before the segment does; one that ends with the segment is censored there
    need      s, of a row with a cut-in: t_x + DWELL_S - t, how long C had to stay on record for it to count
    touch     s, of a row with an attempt (womdcut.attempts): how long after t C touches the line
    with_sdc  the follower F drives with the SDC (headings less than attempts.WITH_SDC apart); True for F = SDC
The end of the segment cuts both kinds of rows alike and is not weighted.

    acc = {}
    for each part of whole scenarios:   collect(acc, columns(rows, records, events, touch))
    result(acc)
rows: H1's rows with the bands of its strata (gb lag gap, vb cutter speed) and db (distance from the SDC). result() gives how long
the records last, the needs, the weights, the checks, and Mantel-Haenszel odds ratios within segment x gb x vb over all
followers and over those that drive with the SDC: `registered` (all rows, every cut-in counts once: H1 itself), `near`
(the near rows) and `near_weighted`, each also within db. The segment bootstrap takes the weights as given: the curves
rest on far more rows than the cut-ins.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from womdcut import attempt_rows as ar
from womdcut.lanechange import DWELL_S
from womdcut.opportunity import HORIZON

NEAR = 60.0           # m, expected distance from the SDC of the cutters of the near rows; as the limit of H1 itself
BANDS = (15.0, 30.0, 45.0)            # m, bands of the expected distance
STEP = 0.1            # s, grid of the curves: the period of the records
LONGEST = 15.0        # s, end of the grid (a cut-in needs less than SEARCH_S + HORIZON + DWELL_S = 9.5 s)
GOES_ON_S = 1.0       # s, a record that ends less than this before the segment ends with it
TOL = 0.02            # s, tolerance on time differences (timestamps jitter by a few ms)
N = int(round(LONGEST / STEP))

GROUPS = ("sdc", "human_with_sdc", "human_other_direction")     # kinds of follower
DISTANCES = ("0-15 m", "15-30 m", "30-45 m", "45-60 m", "beyond_60_m")     # expected distance; the last holds no near row
CELLS = len(GROUPS) * len(DISTANCES)  # cell = group * len(DISTANCES) + band
SHOWN_S = (1, 2, 3, 4, 5, 6)          # s, where result() gives the curves
AFTER_S = 2.0                         # s, see checks()
STRATA = ("uid", "gb", "vb")
KEPT = ["uid", "gb", "vb", "db", "sdc", "y", "with_sdc", "near", "cell", "left", "seg_left", "need", "touch"]
KINDS = ((1, "sdc"), (0, "hdv"))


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


def cut_in_weights(y: np.ndarray, need: np.ndarray, cell: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """[rows]: 1 / S(need) of the row's cell (curves [CELLS, N + 1]) for rows with a cut-in (y == 1), 1 for all others."""
    w = np.ones(len(y))
    for c in np.unique(cell[y == 1]):
        i = np.flatnonzero((y == 1) & (cell == c))
        s = at(curves[c], need[i])
        if not (s > 0).all():                  # also a need that is NaN
            raise ValueError(f"cell {c}: a cut-in without its lane change, or where no record lasts as long as it needed")
        w[i] = 1.0 / s
    return w


# ---- the rows --------------------------------------------------------------------------------------

def needed(rows: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    """[rows]: need of the rows with a cut-in (y == 1), NaN for the others. `events`: the lane changes of the same
    scenarios (womdcut.lanechange: uid, object_id, t_on, t_x, valid). The cut-in of a row is the valid lane change of its
    cutter with t <= t_on < t + HORIZON, whatever its side: at junctions the side of the row's target lane can differ from
    that of the lane change it is part of (womdcut.opportunity compares corridors)."""
    out = np.full(len(rows), np.nan)
    hit = np.flatnonzero(rows["y"].to_numpy() == 1)
    ev = events[events["valid"].to_numpy(bool) & np.isfinite(events["t_on"].to_numpy(float))]
    q = pd.DataFrame({"uid": rows["uid"].to_numpy()[hit], "object_id": rows["cutter_id"].to_numpy()[hit],
                      "t": rows["t"].to_numpy(float)[hit], "row": hit})
    m = q.merge(ev[["uid", "object_id", "t_on", "t_x"]], on=["uid", "object_id"])
    m = m[(m["t"] <= m["t_on"]) & (m["t_on"] < m["t"] + HORIZON)].sort_values(["row", "t_on"]).drop_duplicates("row")
    if len(m) != hit.size:
        raise ValueError(f"{hit.size - len(m)} cut-ins without their lane change: events of other scenarios?")
    out[m["row"].to_numpy()] = m["t_x"].to_numpy() + DWELL_S - m["t"].to_numpy()
    return out


def columns(rows: pd.DataFrame, records: pd.DataFrame, events: pd.DataFrame, touch: np.ndarray | None = None) -> pd.DataFrame:
    """The columns KEPT and `lost` of `rows` (which has uid, t, cutter_id, follower_id, sdc, y, gb, vb, db), from the vehicle
    records (scripts/s25_attempts.py) and lane changes of the same scenarios. touch: attempt_rows.touch of the rows."""
    c, t = ar.tracked(rows, records, "cutter"), rows["t"].to_numpy(float)
    expected = ar.at_instant(rows, records, "expected_dist", "cutter")
    x = rows[["uid", "gb", "vb", "db", "sdc", "y"]].assign(
        with_sdc=ar.with_sdc(rows, records), near=expected <= NEAR, left=c["end"].to_numpy() - t,
        seg_left=c["t_last"].to_numpy() - t, need=needed(rows, events), touch=np.nan if touch is None else touch)
    if not x.loc[x["sdc"] == 1, "with_sdc"].all():
        raise ValueError("the SDC does not drive with itself: records of other scenarios?")
    group = np.where(x["sdc"] == 1, 0, np.where(x["with_sdc"], 1, 2))
    band = np.where(x["near"], np.digitize(expected, BANDS), len(DISTANCES) - 1)
    return x.assign(lost=x["seg_left"] - x["left"] >= GOES_ON_S - TOL, cell=group * len(DISTANCES) + band)


def collect(acc: dict, x: pd.DataFrame) -> None:
    """Add one part (columns(), whole scenarios) to acc: how long the records last in every cell, the number of segments, the
    rows with a cut-in or an attempt, and the rows of the strata of H1 that hold both kinds of follower and a cut-in: no
    other stratum adds to a Mantel-Haenszel sum, nor to one over fewer rows or finer strata."""
    n = np.zeros((CELLS, 2, N + 1), dtype=np.int64)
    for c, g in x.groupby("cell"):
        n[int(c)] = counts(g["left"].to_numpy(), g["lost"].to_numpy())
    acc["ends"] = acc.get("ends", 0) + n
    acc["segments"] = acc.get("segments", 0) + x["uid"].nunique()
    acc.setdefault("moves", []).append(x.loc[(x["y"] == 1) | np.isfinite(x["touch"]), KEPT])
    g = x.groupby(list(STRATA), sort=False)
    acc.setdefault("rows", []).append(
        x.loc[(g["y"].transform("max") == 1) & (g["sdc"].transform("max") > g["sdc"].transform("min")), KEPT])


# ---- the odds ratios -------------------------------------------------------------------------------

def segment_sums(x: pd.DataFrame, weight: np.ndarray, keys: tuple[str, ...] = ()) -> dict:
    """Mantel-Haenszel sums of each segment of `x` within STRATA (x keys): uid, num and den per segment, and the recorded cut-ins
    in strata that hold both kinds of follower. weight: how many cut-ins a recorded one stands for (cut_in_weights; 1 for rows
    without one). Every row counts once: the cut-ins that a weight adds are taken from the stratum's rows without one, among
    which the lost ones are. (Were the rows to grow with the weights, a stratum would count less where a cut-in ahead of a human
    was recorded, and in strata of few rows the odds ratio would come out too high.)"""
    st = x.groupby([*STRATA, *keys], sort=False).ngroup().to_numpy()
    k = int(st.max()) + 1 if len(st) else 0
    y, s = x["y"].to_numpy(float), x["sdc"].to_numpy(float)
    if not (weight >= 1.0).all() or (weight[y == 0] != 1.0).any():
        raise ValueError("weights are for recorded cut-ins, each standing for one or more")
    e1, n1, e0, n0 = (np.bincount(st, weights=v, minlength=k) for v in (y * s * weight, s, y * (1 - s) * weight, 1 - s))
    num, den = e1 * (n0 - e0) / (n1 + n0), e0 * (n1 - e1) / (n1 + n0)
    code, uid = pd.factorize(x["uid"])
    of = np.zeros(k, dtype=np.int64)
    of[st] = code
    both = ((n1 > 0) & (n0 > 0))[st] & (y == 1)
    return {"uid": np.asarray(uid), "num": np.bincount(of, weights=num, minlength=len(uid)),
            "den": np.bincount(of, weights=den, minlength=len(uid)),
            "cut_ins": {name: int((both & (s == v)).sum()) for v, name in KINDS}}


def odds_ratio(p: dict, segments: int, n_boot: int, seed: int) -> dict:
    """The odds ratio of segment_sums() with its bootstrap standard error (of the log), normal and percentile 95% intervals.
    `segments`: how many segments the sample has; those not in `p` add nothing to the sums but are drawn as well."""
    est = float(np.log(p["num"].sum() / p["den"].sum())) if p["num"].sum() > 0 and p["den"].sum() > 0 else math.nan
    if not math.isfinite(est):
        return {"log_odds_ratio": None, "cut_ins_in_those_strata": p["cut_ins"]}
    k = p["num"].size
    share = np.append(np.full(k, 1.0 / segments), (segments - k) / segments)
    rng, draws = np.random.default_rng(seed), []
    for done in range(0, n_boot, 200):
        m = rng.multinomial(segments, share, size=min(200, n_boot - done))[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            draws.append((m @ p["num"]) / (m @ p["den"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(np.concatenate(draws))
    se = float(np.std(log[np.isfinite(log)], ddof=1))
    return {"log_odds_ratio": est, "se": se, "odds_ratio": round(math.exp(est), 4),
            "ci95": [round(math.exp(est - 1.96 * se), 4), round(math.exp(est + 1.96 * se), 4)],
            "percentile_ci": [round(float(v), 4) for v in np.nanpercentile(np.exp(log), [2.5, 97.5])],
            "cut_ins_in_those_strata": p["cut_ins"]}


def by_cluster(p: dict, cluster: pd.Series) -> dict:
    """The sums of segment_sums() added up by cluster of segments (`cluster`: uid -> name, e.g. of the drive): the units that
    odds_ratio() draws when the segments of a cluster are not independent."""
    name = cluster.reindex(p["uid"])
    if name.isna().any():
        raise ValueError("a segment of the rows has no cluster")
    code, names = pd.factorize(name.to_numpy())
    return {**p, **{k: np.bincount(code, weights=p[k], minlength=len(names)) for k in ("num", "den")}}


# ---- the block -------------------------------------------------------------------------------------

def checks(x: pd.DataFrame, since: str, curves: np.ndarray) -> dict:
    """Is the cutter of a lane change as likely to stay on record as the others of its cell? Of the rows with a value in `since`
    (touch: C touches the line, the lane change is under way; need: the cut-in is complete) after which the segment goes on
    for AFTER_S + GOES_ON_S or more: the share whose cutter is still on record AFTER_S later, and the share expected
    from the curves."""
    x = x[x["seg_left"] - x[since] >= AFTER_S + GOES_ON_S]
    out = {}
    for i, name in enumerate(GROUPS):
        g = x[x["cell"] // len(DISTANCES) == i]
        s, cell = g[since].to_numpy(), g["cell"].to_numpy()
        want = [float(at(curves[c], q + AFTER_S) / at(curves[c], q)) for c, q in zip(cell, s, strict=True)]
        out[name] = {"n": len(g), "still_on_record": round(float((g["left"] >= s + AFTER_S - TOL).mean()), 4),
                     "expected": round(float(np.mean(want)), 4)} if len(g) else {"n": 0}
    return out


def result(acc: dict, n_boot: int = 2000, seed: int = 20261213, cluster: pd.Series | None = None) -> dict:
    """The block post_hoc_h1_record_loss (module docstring) from the sums of collect(). cluster: uid -> name for every segment
    of the sample; the bootstrap then draws these clusters in place of the segments (by_cluster)."""
    ends = acc["ends"].reshape(len(GROUPS), len(DISTANCES), 2, N + 1)
    curves = np.stack([curve(n) for n in acc["ends"]])
    moves, x = pd.concat(acc["moves"], ignore_index=True), pd.concat(acc["rows"], ignore_index=True)
    moves = moves[moves["near"]]
    cut, near = moves[moves["y"] == 1], x["near"].to_numpy(bool)
    each, w = (cut_in_weights(d["y"].to_numpy(), d["need"].to_numpy(), d["cell"].to_numpy(), curves) for d in (cut, x[near]))
    odds = {}
    for who, m in (("all_followers", np.ones(len(x), dtype=bool)), ("followers_with_sdc", x["with_sdc"].to_numpy(bool))):
        for name, rows, weight in (("registered", m, np.ones(int(m.sum()))), ("near", m & near, np.ones(int((m & near).sum()))),
                                   ("near_weighted", m & near, w[m[near]])):
            for tail, keys in (("", ()), ("_and_sdc_distance", ("db",))):
                p, units = segment_sums(x[rows], weight, keys), acc["segments"]
                if cluster is not None:
                    p, units = by_cluster(p, cluster), cluster.nunique()
                odds.setdefault(who, {})[name + tail] = odds_ratio(p, units, n_boot, seed)
    kind = {name: (cut["sdc"] == v).to_numpy() for v, name in KINDS if (cut["sdc"] == v).any()}

    def shown(n: np.ndarray) -> list[float] | None:
        return [round(float(v), 4) for v in at(curve(n), np.array(SHOWN_S, dtype=float))] if n[0].any() else None

    return {"segments": int(acc["segments"]),
            "rows": {g: {"all": int(ends[i, :, 0].sum()), "near": int(ends[i, :-1, 0].sum())} for i, g in enumerate(GROUPS)},
            "seconds_shown": list(SHOWN_S),
            "still_on_record": {g: {"all": shown(ends[i].sum(axis=0)), "near": shown(ends[i, :-1].sum(axis=0)),
                                    **{d: shown(ends[i, j]) for j, d in enumerate(DISTANCES)}} for i, g in enumerate(GROUPS)},
            "need_s": {k: dict(zip(("p05", "median", "p95"), np.round(np.percentile(cut.loc[m, "need"], [5, 50, 95]), 2).tolist(),
                                   strict=True)) for k, m in kind.items()},
            "weight": {k: {"mean": round(float(each[m].mean()), 4), "max": round(float(each[m].max()), 4)} for k, m in kind.items()},
            "checks": {"after_touching_the_line": checks(moves[np.isfinite(moves["touch"])], "touch", curves),
                       "after_the_cut_in": checks(cut, "need", curves)},
            "odds_ratio": odds}
