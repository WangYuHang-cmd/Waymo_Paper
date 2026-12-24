"""Is the excess of cut-ins in front of the SDC one in front of its lane? The lane control matched to the main comparison (deviation D5).

The main comparison of deviation D4 (womdcut.like_for_like) sets the SDC against the human followers beside it. It holds the instant and the
place along the road, not the lane: drivers may prefer the lane that the SDC is in, whoever drives there. D4's control (lane_control) found
more cut-ins in front of the human followers in the SDC's lane, 15 to 40 m ahead of it, than in front of those in all other lanes. That can hold
around any vehicle, as a vehicle is more likely to be in a lane that many drivers enter. Of two neighbours neither is, if the SDC is in its
lane as any other vehicle is in its own, so here the human followers in the SDC's lane are set against those in the lane of a vehicle beside
the SDC: the main comparison moved along the road, to followers that are not the SDC.

What it cannot do: the followers ahead of the SDC are not untouched by it. Drivers who pass a slow SDC and move in well ahead of it count
for its lane. `lane` is then too high and `beyond_the_lane` too low for an effect of the SDC that no lane has.

ROWS      the near rows outside junctions of the human followers that drive with the SDC, at the places RANGES along its heading.
LANES     the lane of such a follower F: `sdc` where it continues the SDC's lane, `neighbour` where it continues the lane of a vehicle beside
          the SDC (record_loss.BESIDE, in another lane, whether or not a cut-in in front of it is possible), else `other`. A follower whose
          lane continues both (they merge) is left out. WAYS to tell:
            map     by the causal lane estimates of womdcut.laneassoc: F's lane is that of the SDC or one of the lanes that follow it (behind the
                    SDC: the SDC's lane follows F's), up to LINKS links and REACH m on;
            place   by the distance across the SDC's heading, as in D4: less than record_loss.BESIDE_LAT from the SDC, or from the vehicle beside
                    it. On a curve a follower far ahead is then taken to be in another lane.
ESTIMATES conditional logit within the instant with H1's bands (womdcut.clogit), standard errors over segments:
            main                D4's main comparison, repeated: the SDC against the human followers beside it
            sdc_vs_neighbour    what the lane adds: followers in the SDC's lane against those in the lane of a vehicle beside it
            sdc_vs_others       D4's control: against those in all other lanes
            beyond_the_lane     main over sdc_vs_neighbour (the same outcome); both are fitted together, so that the interval allows for
                                the segments they share
          `together` asks the same of all these followers at once: the SDC, those beside it, and those farther along (ALONG), each described by
          its lane and its place along the road. Its three ratios:
            lane                a follower in the SDC's lane against one in the lane of a vehicle beside the SDC, at the same place along the road
            beyond_the_lane     the SDC against a human follower in its lane and at its place, if the lane counts alike all along the road
            sdc_vs_beside       the product of the two: the SDC against the human followers beside it
          It also learns from the instants at which one of the four kinds of follower is missing, and is more precise for that.
          `variants` of it, with the followers ahead and lanes told by the map (VARIANTS):
            covariates              like_for_like.COVARIATES added, as in D4's conditional_logit_adjusted
            own_lane_within_15_m    also the human followers in the SDC's lane up to 15 m ahead of it, at the place of the SDC itself
            lane_by_distance        the factor of the lane apart for the followers 15 to 30 m and 30 to 60 m ahead; `beyond_the_lane` goes with the first
            never_behind_the_sdc    the followers ahead only with cutters that have not been behind the SDC before in the segment
            neighbours_without_possible_cutters    a neighbour's lane is not told by a vehicle that is a possible cutter itself at the instant: such a
                                    vehicle may be about to leave that lane
OUTCOMES  completed, completed_unweighted, attempts, as in like_for_like. Weights: D4's; for the followers of RANGES the curves of D4's
          control, by lane (told by place) and expected distance, from the rows of the same range.
Checks of the main comparison itself: standard errors over drives (womdcut.drives) in place of segments, the segments that share no
instant with another one alone, a jackknife over PARTS of the segments that estimates the curves behind the weights anew each time, and one
that leaves out one segment at a time and keeps the weights.

    acc, tell = {}, from_store(store.read_index(split))
    for each part of whole scenarios:   collect(acc, record_loss.columns(...) with COVARIATES and follower_id, records, tell)
    estimates(acc)     and, for the main comparison,     main_checks(acc, drives)
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa

from womdcut import clogit, store
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut.scenario import ScenarioArrays

RANGES = {"ahead_15_40_m": lfl.CONTROL, "ahead_15_60_m": (15.0, 60.0), "behind_15_45_m": (-45.0, -15.0)}     # the first one is the control
LANES = ("sdc", "neighbour", "other")
WAYS = ("map", "place")
OUTCOMES = ("completed", "completed_unweighted", "attempts")
PAIRS = {"sdc_vs_neighbour": (1,), "sdc_vs_others": (1, 2)}               # the lanes set against that of the SDC
ALONG = {"ahead": ("ahead_15_60_m",), "ahead_and_behind": ("ahead_15_60_m", "behind_15_45_m")}      # RANGES of the followers of `together`
OWN_NEAR = "own_0_15_m"                                                  # the human followers in the SDC's lane up to BESIDE m ahead of it
SOURCES = ("main", "ahead_15_60_m", "behind_15_45_m", OWN_NEAR)         # whose curves their weights come from
VARIANTS = ("covariates", "own_lane_within_15_m", "lane_by_distance", "never_behind_the_sdc", "neighbours_without_possible_cutters")
NO_CUTTERS = "map_no_cutters"                                           # the lanes told by the map for the last of them
PLACE_BINS = (-30.0, -15.0, 15.0, 30.0)                                 # m along the SDC's heading
HERE, FARTHEST = 2, 4                                                   # the bin at the SDC itself and the one 30 to 60 m ahead
LINKS, REACH = 4, 100.0                                                 # how far a lane is followed: links, m beyond its end
UNTOLD = -1
OF_RATIO = {"lane": (1,), "beyond_the_lane": (0,), "sdc_vs_beside": (0, 1), "lane_30_60_m": (1, 2)}     # the coefficients of `together` whose sum is the log of a ratio
PARTS = 50                                                              # parts of the segments for the jackknife


# ---- the lane of a follower ------------------------------------------------------------------------------

def onward(g: lg.LaneGraph, lane: int) -> set[int]:
    """The lane and those that follow it, up to LINKS links on, if they begin within REACH m of its end."""
    seen, ends = {lane}, [(lane, 0.0)]
    for _ in range(LINKS):
        ends = [(int(q), d + float(g.length[q])) for ln, d in ends if d <= REACH for q in g.succ[ln] if int(q) not in seen]
        seen |= {q for q, _ in ends}
    return seen


def lane_code(g: lg.LaneGraph, own: int, beside: list[int], lane: int, ahead: bool) -> int:
    """LANES (its place in the tuple) of a follower on `lane`, ahead of the SDC or behind it; own: the SDC's lane; beside: the lanes of the
    vehicles beside the SDC. UNTOLD where the lane goes on from both, or one of them is not known."""
    if own < 0 or lane < 0:
        return UNTOLD
    mine = onward(g, own)
    others = [b for b in beside if b >= 0 and b not in mine and own not in onward(g, b)]
    if ahead:
        same, next_ = lane in mine, any(lane in onward(g, b) for b in others)
    else:
        to = onward(g, lane)
        same, next_ = own in to, any(b in to for b in others)
    return UNTOLD if same and next_ else 0 if same else 1 if next_ else 2


def tell_by_map(s: ScenarioArrays, rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
    """The lane_code of the followers of the rows (step, follower_id, lon) of one scenario; beside: step and object_id of the vehicles
    beside the SDC."""
    g = lg.build(s.map)
    lane = la.associate(s, g, km.smooth(s)).lane_c
    track, out = {int(o): i for i, o in enumerate(s.object_id)}, np.full(len(rows), UNTOLD)
    near = beside.groupby("step")["object_id"].agg(list).to_dict()
    step, who, lon = (rows[k].to_numpy() for k in ("step", "follower_id", "lon"))
    for i in range(len(rows)):
        u = int(np.argmin(np.abs(s.timestamps - step[i] / 10)))
        out[i] = lane_code(g, int(lane[s.sdc_track_index, u]), [int(lane[track[int(o)], u]) for o in near.get(step[i], ())],
                           int(lane[track[int(who[i])], u]), lon[i] > 0)
    return out


def from_store(index: pa.Table) -> Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]:
    """tell_by_map for rows (uid, step, follower_id, lon) of several scenarios of the store with the index `index` (store.read_index)."""

    def tell(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
        out, near = np.full(len(rows), UNTOLD), dict(iter(beside.groupby("uid")))
        for uid, at in rows.groupby("uid").indices.items():
            out[at] = tell_by_map(store.load_scenario(int(uid), index=index), rows.iloc[at], near.get(uid, beside.iloc[:0]))
        return out

    return tell


def tell_by_place(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
    """The same from the distance across the SDC's heading. rows: uid, step, lat; beside: uid, step, lat."""
    own = np.abs(rows["lat"].to_numpy()) < rl.BESIDE_LAT
    m = rows[["uid", "step", "lat"]].assign(row=np.arange(len(rows))).merge(beside[["uid", "step", "lat"]], on=["uid", "step"], suffixes=("", "_beside"))
    next_ = np.zeros(len(rows), dtype=bool)
    next_[m.loc[np.abs(m["lat"] - m["lat_beside"]) < rl.BESIDE_LAT, "row"].to_numpy()] = True
    return np.where(own & next_, UNTOLD, np.where(own, 0, np.where(next_, 1, 2)))


# ---- the rows ----------------------------------------------------------------------------------------------

def beside_the_sdc(records: pd.DataFrame, at: pd.DataFrame) -> pd.DataFrame:
    """uid, step, object_id, lat of the vehicles beside the SDC at the instants `at` (uid, step), from the vehicle records (scripts/s25)."""
    rec = records[records["uid"].isin(at["uid"].unique()) & ~records["is_sdc"].to_numpy(bool)]
    n = rec["grid_t"].map(len).to_numpy()
    if n.sum() == 0:
        return pd.DataFrame({"uid": np.zeros(0, np.int64), "step": np.zeros(0, np.int64), "object_id": np.zeros(0, np.int64), "lat": np.zeros(0)})
    long = {k: np.concatenate([np.asarray(v) for v in rec[k]]) for k in ("grid_t", "with_sdc", "place_lon", "place_lat")}
    d = pd.DataFrame({"uid": np.repeat(rec["uid"].to_numpy(), n), "step": np.rint(long["grid_t"] * 10).astype(np.int64),
                      "object_id": np.repeat(rec["object_id"].to_numpy(), n), "lat": long["place_lat"].astype(float)})
    d = d[(long["with_sdc"] == 1) & (np.abs(long["place_lon"]) <= rl.BESIDE) & (np.abs(long["place_lat"]) >= rl.BESIDE_LAT)]
    return d.merge(at[["uid", "step"]].drop_duplicates(), on=["uid", "step"]).reset_index(drop=True)


def first_behind(records: pd.DataFrame, uids: np.ndarray) -> pd.Series:
    """(uid, object_id) -> the first step (0.1 s) at which the vehicle drives with the SDC with its centre behind that of the SDC; only the
    vehicles that do so at some instant."""
    rec = records[records["uid"].isin(uids) & ~records["is_sdc"].to_numpy(bool)]
    n = rec["grid_t"].map(len).to_numpy()
    if n.sum() == 0:
        return pd.Series(np.zeros(0, np.int64), index=pd.MultiIndex.from_arrays([np.zeros(0, np.int64)] * 2))
    t, along, lon = (np.concatenate([np.asarray(v) for v in rec[k]]) for k in ("grid_t", "with_sdc", "place_lon"))
    d = pd.DataFrame({"uid": np.repeat(rec["uid"].to_numpy(), n), "object_id": np.repeat(rec["object_id"].to_numpy(), n), "step": np.rint(t * 10).astype(np.int64)})
    return d[(along == 1) & (lon < 0)].groupby(["uid", "object_id"])["step"].min()


def by_lane(d: pd.DataFrame, limits: tuple[float, float]) -> pd.DataFrame:
    """The rows of the human followers that drive with the SDC, between `limits` m ahead of it, with the group and the cell of D4's
    control: 0 in the SDC's lane by the distance across its heading, 1 in another."""
    lon = d["lon"].to_numpy()
    q = d[((d["sdc"] == 0) & (d["group"] <= 2)).to_numpy() & (lon > limits[0]) & (lon <= limits[1])]
    group = (np.abs(q["lat"].to_numpy()) >= rl.BESIDE_LAT).astype(int)
    return q.assign(group=group, cell=group * len(rl.DISTANCES) + q["cell"].to_numpy() % len(rl.DISTANCES))


def at_events(d: pd.DataFrame) -> pd.DataFrame:
    """The rows of the instants with a cut-in or an attempt in front of one of the followers of d."""
    if d.empty:
        return d
    now = pd.MultiIndex.from_frame(d[["uid", "step"]]).factorize()[0]
    event = ((d["y"] == 1) | np.isfinite(d["touch"])).to_numpy()
    return d[(np.bincount(now, weights=event) > 0)[now]]


def collect(acc: dict, x: pd.DataFrame, records: pd.DataFrame, tell: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]) -> None:
    """Add one part (record_loss.columns() with like_for_like.COVARIATES and follower_id; whole scenarios) to acc. `tell(rows, beside)`: the
    codes of tell_by_map for rows of several scenarios."""
    d = x[(x["junction"] == 0).to_numpy()].reset_index(drop=True)
    d = d.assign(step=np.rint(d["t"].to_numpy(float) * 10).astype(np.int64), band=d["gb"] * lfl.SPEEDS + d["vb"])
    part = parts_of(d["uid"].to_numpy())
    acc.setdefault("uids", []).append(np.asarray(x["uid"].unique()))

    def lasting(name: str, rows: pd.DataFrame, of: np.ndarray) -> None:
        for p in np.unique(of):
            rl.collect(acc.setdefault("records", {}).setdefault(name, {}).setdefault(int(p), {}), rows[of == p])

    lasting("main", d, part)
    near = (d["near"] == 1).to_numpy()
    acc.setdefault("main", []).append(at_events(d[near & lfl.followers(d, "beside_sdc")]))
    rows, farther = {}, []
    for name, limits in RANGES.items():
        q = by_lane(d, limits)
        lasting(name, q, part[q.index])
        rows[name] = at_events(q[(q["near"] == 1).to_numpy()])
        if name in SOURCES:
            farther.append(q)
    q = by_lane(d, (0.0, rl.BESIDE))
    q = q[(q["group"] == 0).to_numpy()]
    lasting(OWN_NEAR, q, part[q.index])
    both = at_events(pd.concat([d[near & lfl.followers(d, "beside_sdc")].assign(source=0),
                                *(q[(q["near"] == 1).to_numpy()].assign(source=i) for i, q in enumerate((*farther, q), 1))]))
    far = np.isin(both["source"], (1, 2))
    every = pd.concat([*rows.values(), both[far].drop(columns="source")])
    every = every[~every.index.duplicated()]
    beside = beside_the_sdc(records, every[["uid", "step"]])
    could = pd.MultiIndex.from_frame(d.loc[near & (d["group"] <= 2).to_numpy(), ["uid", "step", "cutter_id"]])
    others = beside[~pd.MultiIndex.from_frame(beside[["uid", "step", "object_id"]]).isin(could)]
    codes = pd.DataFrame({"map": tell(every, beside), "place": tell_by_place(every, beside), NO_CUTTERS: tell(every, others)}, index=every.index)
    for name, q in rows.items():
        acc.setdefault(name, []).append(q.join(codes))
    at_hand = ((both["sdc"] != 1) & (both["source"] == 0)).astype(int)         # the SDC is in its lane, those beside it in a neighbour's
    since = first_behind(records, both["uid"].unique()).reindex(pd.MultiIndex.from_frame(both[["uid", "cutter_id"]])).to_numpy(float)
    acc.setdefault("together", []).append(both.assign(was_behind=since < both["step"].to_numpy(),
                                                      **{way: np.where(far, codes[way].reindex(both.index).fillna(0), at_hand).astype(int) for way in codes}))


def parts_of(uid: np.ndarray) -> np.ndarray:
    """0 to PARTS - 1 for each row: the part of the jackknife that its segment belongs to."""
    names, at = np.unique(np.asarray(uid, dtype=np.int64), return_inverse=True)
    return np.array([np.random.SeedSequence(int(u)).generate_state(1)[0] % PARTS for u in names], dtype=np.int64)[at] if len(names) else at


# ---- estimates -----------------------------------------------------------------------------------------------

def curves(records: dict, name: str, without: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """record_loss.curves of the counts of `name`, all parts of the jackknife or all but one."""
    none = {"ends": np.zeros((rl.CELLS, 2, rl.N + 1), dtype=np.int64), "after": np.zeros((len(rl.GROUPS), 2, rl.N + 1), dtype=np.int64)}
    use = [none, *(r for p, r in records.get(name, {}).items() if p != without)]
    return rl.curves({k: sum(r[k] for r in use) for k in none})


def block(d: pd.DataFrame, first: np.ndarray, weigh: tuple[np.ndarray, np.ndarray], outcome: str) -> dict:
    """The counted rows of one comparison: `first` marks the followers set against the others."""
    what = lfl.outcomes(d, *rl.weights(d, *weigh))[outcome]
    event, w, risk = what
    now = d["segment"].to_numpy(np.int64) * 10_000 + d["step"].to_numpy(np.int64)
    return lfl.table(now[risk], d["band"].to_numpy(np.int64)[risk] + lfl.BANDS * first[risk], first[risk], event[risk], w[risk],
                     d["unit"].to_numpy(np.int64)[risk])


def fit(blocks: list[dict]) -> dict | None:
    """The comparisons `blocks` fitted together, each with its own coefficients: the first of every block is that of its `first` rows. None
    where one of them holds no instant with an event and both kinds of follower."""
    if any(t["n"].size == 0 for t in blocks):
        return None
    x, width = [], 1 + len(lfl.band_columns(np.zeros(1, np.int64)))
    for i, t in enumerate(blocks):
        z = np.zeros((len(t["n"]), width * len(blocks)))
        z[:, i * width:(i + 1) * width] = np.column_stack([t["kind"] >= lfl.BANDS, *lfl.band_columns(t["kind"] % lfl.BANDS)])
        x.append(z)
    base = np.cumsum([0] + [int(t["stratum"].max()) + 1 for t in blocks[:-1]])
    r = clogit.fit(np.concatenate(x), *(np.concatenate([t[k] for t in blocks]) for k in ("n", "d")),
                   np.concatenate([t["stratum"] + b for t, b in zip(blocks, base, strict=True)]), np.concatenate([t["unit"] for t in blocks]))
    at = np.arange(len(blocks)) * width
    return {"log": r["beta"][at], "cov": r["cov"][np.ix_(at, at)], "converged": r["converged"]}


def odds(log: float, variance: float, converged: bool) -> dict:
    return lfl.ratio(float(log), float(np.sqrt(variance))) if converged and np.isfinite(variance) else {"log_odds_ratio": None}


def events(t: dict, names: tuple[str, str]) -> dict:
    own = t["kind"] >= lfl.BANDS
    return {"events_in_those_strata": {names[0]: int(t["k"][own].sum()), names[1]: int(t["k"][~own].sum())}, "segments_with_one": int(len(np.unique(t["unit"][t["k"] > 0])))}


def alone(main: pd.DataFrame, weigh: tuple[np.ndarray, np.ndarray], outcome: str) -> dict:
    """The main comparison by itself."""
    t = block(main, (main["sdc"] == 1).to_numpy(), weigh, outcome)
    r = fit([t])
    return {**(odds(r["log"][0], r["cov"][0, 0], r["converged"]) if r else {"log_odds_ratio": None}), **events(t, ("sdc", "human_beside_sdc"))}


def compare(main: pd.DataFrame, lane: pd.DataFrame, way: str, against: tuple[int, ...], weigh: dict, outcome: str) -> tuple[dict | None, dict]:
    """The main comparison and the followers of `lane` in the SDC's lane against those in the lanes `against`, fitted together; the counted
    rows of the second."""
    q = lane[np.isin(lane[way].to_numpy(), (0, *against))]
    blocks = [block(main, (main["sdc"] == 1).to_numpy(), weigh["main"], outcome), block(q, (q[way] == 0).to_numpy(), weigh["lane"], outcome)]
    return fit(blocks), blocks[1]


def together(d: pd.DataFrame, weigh: dict, along: tuple[str, ...], way: str, outcome: str, variant: str | None = None, models: dict[str, tuple[str, ...]] | None = None) -> dict:
    """The three ratios of the followers of the main comparison and those of the ranges `along` in one model: an effect of the SDC, of the
    lane and of the place along the road, and H1's bands, within the instant. variant: one of VARIANTS. models: name -> columns of d that are held
    constant as well, every row by itself and on the same rows for all: the three ratios by name, and the fits under `fits` (womdcut.other_trips)."""
    way = NO_CUTTERS if variant == "neighbours_without_possible_cutters" else way
    use = [0, *(SOURCES.index(a) for a in along), *([SOURCES.index(OWN_NEAR)] if variant == "own_lane_within_15_m" else [])]
    keep = np.isin(d["source"], use) & (d[way] != UNTOLD).to_numpy()
    if variant == "never_behind_the_sdc":
        keep &= ~(d["was_behind"].to_numpy(bool) & (d["source"] > 0).to_numpy())
    d = d[keep]
    source, cut_in, attempt = d["source"].to_numpy(), np.ones(len(d)), np.ones(len(d))
    for i, name in enumerate(SOURCES):
        here = source == i
        if here.any():
            cut_in[here], attempt[here] = rl.weights(d[here], *weigh[name])
    event, w, risk = lfl.outcomes(d, cut_in, attempt)[outcome]
    lane, at, places = d[way].to_numpy(np.int64), np.digitize(d["lon"].to_numpy(float), PLACE_BINS, right=True), len(PLACE_BINS) + 1
    cell = (lane * places + np.where(source == 0, HERE, at)) * 2 + (d["sdc"] == 1).to_numpy()
    kind, now, unit = cell * lfl.BANDS + d["band"].to_numpy(np.int64), d["segment"].to_numpy(np.int64) * 10_000 + d["step"].to_numpy(np.int64), d["unit"].to_numpy(np.int64)
    if variant == "covariates" or models is not None:                        # every row by itself
        i = np.flatnonzero(risk)[lfl.useful(now[risk], cell[risk], event[risk])]
        t = {"stratum": now[i], "kind": kind[i], "unit": unit[i], "n": np.ones(len(i)), "k": event[i].astype(float), "d": (event * w)[i]}
        more = list(d.iloc[i][list(lfl.COVARIATES)].to_numpy(float).T) if models is None else []
    else:
        t, more = lfl.table(now[risk], kind[risk], cell[risk], event[risk], w[risk], unit[risk]), []
    cell = t["kind"] // lfl.BANDS
    is_sdc, lane, at = cell % 2 == 1, cell // 2 // places, cell // 2 % places
    names = {"sdc": is_sdc, "own": (lane == 0) & ~is_sdc, "neighbour": lane == 1, "other": lane == 2}
    out = {"events_in_those_strata": {k: int(t["k"][m].sum()) for k, m in names.items()}, "segments_with_one": int(len(np.unique(t["unit"][t["k"] > 0])))}
    ratios, needs = ["lane", "beyond_the_lane", "sdc_vs_beside"], [names[k] for k in ("sdc", "own", "neighbour")]
    more = [m for m in (lane == 2, *(at == i for i in range(places) if i != HERE)) if m.any()] + more
    if variant == "lane_by_distance":
        far = names["own"] & (at == FARTHEST)
        ratios, needs, more = [*ratios, "lane_30_60_m"], [*needs, far, names["own"] & ~far], [far, *more]
    enough = all(t["k"][m].sum() > 0 for m in needs)

    def solve(held: tuple[str, ...]) -> tuple[dict | None, dict]:
        if not enough:
            return None, {k: {"log_odds_ratio": None} for k in ratios}
        x = np.column_stack([is_sdc, lane == 0, *more, *(d.iloc[i][k] for k in held), *lfl.band_columns(t["kind"] % lfl.BANDS)]).astype(float)
        r = clogit.fit(x, t["n"], t["d"], t["stratum"], t["unit"], each=models is not None)
        if models is not None:
            r |= {"x": x, "stratum": t["stratum"], "rows": d.index[i]}
        return r, {k: odds(r["beta"][list(OF_RATIO[k])].sum(), r["cov"][np.ix_(OF_RATIO[k], OF_RATIO[k])].sum(), r["converged"]) for k in ratios}

    if models is None:
        return {**out, **solve(())[1]}
    found = {name: solve(held) for name, held in models.items()}
    return {**out, **{name: q for name, (_, q) in found.items()}, "fits": {name: r for name, (r, _) in found.items()}}


def frames(acc: dict, cluster: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """The rows of collect() with the code of their segment and of the unit of the standard errors: the segment, or what `cluster` gives
    for its uid."""
    uids = np.concatenate(acc["uids"])
    segment = pd.Series(np.arange(len(uids), dtype=np.int64), index=uids)
    unit = segment if cluster is None else pd.Series(pd.factorize(cluster.reindex(uids))[0].astype(np.int64), index=uids)
    if (unit < 0).any():
        raise ValueError("a segment of the rows has no unit")
    return {k: (d := pd.concat(acc[k], ignore_index=True)).assign(segment=d["uid"].map(segment).astype(np.int64), unit=d["uid"].map(unit).astype(np.int64))
            for k in ("main", *RANGES, "together")}


def estimates(acc: dict, cluster: pd.Series | None = None) -> dict:
    """`main`, `lane` (the pairs), `together` and its `variants` of the rows collected. cluster: uid -> the unit of the standard errors
    (default: the segment)."""
    rows, whole = frames(acc, cluster), {k: curves(acc["records"], k) for k in ("main", *RANGES, OWN_NEAR)}
    out: dict = {"segments": sum(len(u) for u in acc["uids"]), "main": {o: alone(rows["main"], whole["main"], o) for o in OUTCOMES}, "lane": {}}
    out["together"] = {a: {way: {o: together(rows["together"], whole, along, way, o) for o in OUTCOMES} for way in WAYS} for a, along in ALONG.items()}
    out["variants"] = {v: {o: together(rows["together"], whole, ALONG["ahead"], "map", o, v) for o in ("completed", "attempts")} for v in VARIANTS}
    for name in RANGES:
        lane = rows[name]
        out["lane"][name] = {}
        for way in WAYS:
            told = {n: int((lane[way] == i).sum()) for i, n in enumerate(LANES)}
            here = out["lane"][name][way] = {"rows_at_instants_with_an_event": {**told, "not_told": int((lane[way] == UNTOLD).sum())}}
            for pair, against in PAIRS.items():
                here[pair] = {}
                for outcome in OUTCOMES:
                    r, counted = compare(rows["main"], lane, way, against, {"main": whole["main"], "lane": whole[name]}, outcome)
                    e = here[pair][outcome] = events(counted, ("sdcs_lane", "other_lanes" if len(against) > 1 else "neighbours_lane"))
                    if r is None:
                        e["log_odds_ratio"] = None
                        continue
                    own = fit([counted])                                     # by itself, as D4's control; together only for the ratio
                    e.update(odds(own["log"][0], own["cov"][0, 0], own["converged"]))
                    e["beyond_the_lane"] = odds(r["log"][0] - r["log"][1], r["cov"][0, 0] + r["cov"][1, 1] - 2 * r["cov"][0, 1], r["converged"])
    return out


def main_checks(acc: dict, drives: pd.DataFrame) -> dict:
    """The main comparison with other units and with the weights estimated anew. drives: womdcut.drives.components of the split (uid, drive,
    independent) for every segment of the sample."""
    main, weigh, known = frames(acc)["main"], curves(acc["records"], "main"), drives.set_index("uid")
    by_drive = frames(acc, known["drive"])["main"]
    apart, part = known["independent"].reindex(main["uid"].to_numpy()).to_numpy(bool), parts_of(main["uid"].to_numpy())
    out: dict = {"by_drive": {}, "independent_segments": {}, "jackknife": {"parts": PARTS}, "one_by_one": {}}
    for outcome in ("completed", "attempts"):
        out["by_drive"][outcome], out["independent_segments"][outcome] = alone(by_drive, weigh, outcome), alone(main[apart], weigh, outcome)
        logs = [alone(main[part != p], curves(acc["records"], "main", without=p), outcome)["log_odds_ratio"] for p in range(PARTS)]
        full, logs = alone(main, weigh, outcome)["log_odds_ratio"], np.array(logs, dtype=float)
        good = full is not None and bool(np.isfinite(logs).all())
        out["jackknife"][outcome] = odds(full, (PARTS - 1) / PARTS * float(((logs - logs.mean()) ** 2).sum()), good) if good else {"log_odds_ratio": None}
        t = block(main, (main["sdc"] == 1).to_numpy(), weigh, outcome)
        units = np.unique(t["unit"][t["k"] > 0])
        each = [fit([{k: v[t["unit"] != u] for k, v in t.items()}]) for u in units] if len(units) > 1 else [None]
        good = full is not None and all(r is not None and r["converged"] for r in each)
        logs = np.array([r["log"][0] for r in each]) if good else np.zeros(0)
        out["one_by_one"][outcome] = odds(full, (len(units) - 1) / len(units) * float(((logs - logs.mean()) ** 2).sum()), True) if good else {"log_odds_ratio": None}
    return out
