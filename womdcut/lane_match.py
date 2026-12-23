"""Is the excess of cut-ins in front of the SDC one in front of its lane? The lane control matched to the main comparison (deviation D5).

The main comparison of deviation D4 (womdcut.like_for_like) sets the SDC against the human followers beside it. It holds the instant and the
place along the road, not the lane: drivers may prefer the lane that the SDC is in, whoever drives there. D4's control (lane_control) found
more cut-ins in front of the human followers in the SDC's lane, 15 to 40 m ahead of it, than in front of those in all other lanes. That can hold
around any vehicle, as a vehicle is more likely to be in a lane that many drivers enter. Of two neighbours neither is, so here the
human followers in the SDC's lane are set against those in the lane of a vehicle beside the SDC: the main comparison moved along the
road, to followers that are not the SDC.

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
OUTCOMES  completed, completed_unweighted, attempts, as in like_for_like. Weights: D4's; for the followers of RANGES the curves of D4's
          control, by lane (told by place) and expected distance, from the rows of the same range.
Checks of the main comparison itself: standard errors over drives (womdcut.drives) in place of segments, the segments that share no
instant with another one alone, and a jackknife over PARTS of the segments that estimates the curves behind the weights anew each time.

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
SOURCES = ("main", "ahead_15_60_m", "behind_15_45_m")                   # whose curves their weights come from
PLACE_BINS = (-30.0, -15.0, 15.0, 30.0)                                 # m along the SDC's heading; the middle one is beside the SDC
LINKS, REACH = 4, 100.0                                                 # how far a lane is followed: links, m beyond its end
UNTOLD = -1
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
    both = at_events(pd.concat([d[near & lfl.followers(d, "beside_sdc")].assign(source=0),
                                *(q[(q["near"] == 1).to_numpy()].assign(source=i) for i, q in enumerate(farther, 1))]))
    far = both["source"].to_numpy() > 0
    every = pd.concat([*rows.values(), both[far].drop(columns="source")])
    every = every[~every.index.duplicated()]
    beside = beside_the_sdc(records, every[["uid", "step"]])
    codes = pd.DataFrame({"map": tell(every, beside), "place": tell_by_place(every, beside)}, index=every.index)
    for name, q in rows.items():
        acc.setdefault(name, []).append(q.join(codes))
    at_hand = (both["sdc"] != 1).astype(int)                                   # the SDC is in its lane, the others beside it in a neighbour's
    acc.setdefault("together", []).append(both.assign(**{way: np.where(far, codes[way].reindex(both.index).fillna(0), at_hand).astype(int) for way in WAYS}))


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


def together(d: pd.DataFrame, weigh: dict, along: tuple[str, ...], way: str, outcome: str) -> dict:
    """The three ratios of the followers of the main comparison and those of the ranges `along` in one model: an effect of the SDC, of the
    lane and of the place along the road, and H1's bands, within the instant."""
    d = d[np.isin(d["source"], [0, *(SOURCES.index(a) for a in along)]) & (d[way] != UNTOLD).to_numpy()]
    source, cut_in, attempt = d["source"].to_numpy(), np.ones(len(d)), np.ones(len(d))
    for i, name in enumerate(SOURCES):
        here = source == i
        if here.any():
            cut_in[here], attempt[here] = rl.weights(d[here], *weigh[name])
    event, w, risk = lfl.outcomes(d, cut_in, attempt)[outcome]
    lane, at = d[way].to_numpy(np.int64), np.digitize(d["lon"].to_numpy(float), PLACE_BINS, right=True)
    at = np.where(source == 0, 2, at)
    cell = (lane * (len(PLACE_BINS) + 1) + at) * 2 + (d["sdc"] == 1).to_numpy()
    now = d["segment"].to_numpy(np.int64) * 10_000 + d["step"].to_numpy(np.int64)
    t = lfl.table(now[risk], cell[risk] * lfl.BANDS + d["band"].to_numpy(np.int64)[risk], cell[risk], event[risk], w[risk], d["unit"].to_numpy(np.int64)[risk])
    cell = t["kind"] // lfl.BANDS
    is_sdc, lane, at = cell % 2 == 1, cell // 2 // (len(PLACE_BINS) + 1), cell // 2 % (len(PLACE_BINS) + 1)
    names = {"sdc": is_sdc, "own": (lane == 0) & ~is_sdc, "neighbour": lane == 1, "other": lane == 2}
    out = {"events_in_those_strata": {k: int(t["k"][m].sum()) for k, m in names.items()}, "segments_with_one": int(len(np.unique(t["unit"][t["k"] > 0])))}
    if not all(out["events_in_those_strata"][k] for k in ("sdc", "own", "neighbour")):
        return {**out, "lane": {"log_odds_ratio": None}, "beyond_the_lane": {"log_odds_ratio": None}, "sdc_vs_beside": {"log_odds_ratio": None}}
    more = [lane == 2] + [at == i for i in range(len(PLACE_BINS) + 1) if i != 2]
    r = clogit.fit(np.column_stack([is_sdc, lane == 0, *(m for m in more if m.any()), *lfl.band_columns(t["kind"] % lfl.BANDS)]), t["n"], t["d"], t["stratum"], t["unit"])
    b, v, good = r["beta"], r["cov"], r["converged"]
    return {**out, "lane": odds(b[1], v[1, 1], good), "beyond_the_lane": odds(b[0], v[0, 0], good),
            "sdc_vs_beside": odds(b[0] + b[1], v[0, 0] + v[1, 1] + 2 * v[0, 1], good)}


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
    """`main`, `lane` (the pairs) and `together` of the rows collected. cluster: uid -> the unit of the standard errors (default: the segment)."""
    rows, whole = frames(acc, cluster), {k: curves(acc["records"], k) for k in ("main", *RANGES)}
    out: dict = {"segments": sum(len(u) for u in acc["uids"]), "main": {o: alone(rows["main"], whole["main"], o) for o in OUTCOMES}, "lane": {}}
    out["together"] = {a: {way: {o: together(rows["together"], whole, along, way, o) for o in OUTCOMES} for way in WAYS} for a, along in ALONG.items()}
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
                    e.update(odds(r["log"][1], r["cov"][1, 1], r["converged"]))
                    e["beyond_the_lane"] = odds(r["log"][0] - r["log"][1], r["cov"][0, 0] + r["cov"][1, 1] - 2 * r["cov"][0, 1], r["converged"])
    return out


def main_checks(acc: dict, drives: pd.DataFrame) -> dict:
    """The main comparison with other units and with the weights estimated anew. drives: womdcut.drives.components of the split (uid, drive,
    independent) for every segment of the sample."""
    main, weigh, known = frames(acc)["main"], curves(acc["records"], "main"), drives.set_index("uid")
    by_drive = frames(acc, known["drive"])["main"]
    apart, part = known["independent"].reindex(main["uid"].to_numpy()).to_numpy(bool), parts_of(main["uid"].to_numpy())
    out: dict = {"by_drive": {}, "independent_segments": {}, "jackknife": {"parts": PARTS}}
    for outcome in ("completed", "attempts"):
        out["by_drive"][outcome], out["independent_segments"][outcome] = alone(by_drive, weigh, outcome), alone(main[apart], weigh, outcome)
        logs = [alone(main[part != p], curves(acc["records"], "main", without=p), outcome)["log_odds_ratio"] for p in range(PARTS)]
        full, logs = alone(main, weigh, outcome)["log_odds_ratio"], np.array(logs, dtype=float)
        good = full is not None and bool(np.isfinite(logs).all())
        out["jackknife"][outcome] = odds(full, (PARTS - 1) / PARTS * float(((logs - logs.mean()) ** 2).sum()), good) if good else {"log_odds_ratio": None}
    return out
