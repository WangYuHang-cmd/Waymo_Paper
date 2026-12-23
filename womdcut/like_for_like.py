"""H1 between followers that are recorded alike: the SDC against the human followers beside it, and other comparisons.

The odds ratio H1 compares the cut-ins in front of the SDC with those in front of every human follower whose cutter is
within 60 m of the SDC. These differ from the SDC in ways that have nothing to do with how anybody drives: the records of
their cutters end sooner (womdcut.record_loss), and they are elsewhere, on the SDC's own road or on another one, where lane
changes are recorded less often at some places than at others. A human follower beside the SDC, in another lane, is at the
same place along the road. Its cutters start partly in the SDC's lane and partly farther out, where they are recorded for less
long; the weights allow for this.

All comparisons use the near rows and, but for `completed_unweighted`, the weights of womdcut.record_loss, whose curves come from
the rows of the same kind of road (those from the line on from its near rows).
    ROADS     outside_junctions: the main rows, as for H2 to H5: lanes run side by side and a lane change crosses a lane line.
              all_rows: as H1. In a junction the lanes are turning paths drawn on the map, and in most cut-ins counted there
              the follower was already behind the cutter: their lane parts, and the car ahead takes the other branch.
    DESIGNS   the human followers compared with the SDC. beside_sdc is the main one; three others move its limit of 15 m along
              the road. beside_not_from_the_sdcs_lane leaves out the cutters that move from the SDC's own lane into the one
              next to it, behind most of which the SDC drives. with_sdc: every human follower that drives with the SDC, in its
              lane too; all_followers. same_cutter: a cutter that can move in front of the SDC on one side and in front of a human
              follower on the other, at the same instant.
    OUTCOMES  completed: H1's outcome, the onset of a valid lane change within 0.5 s. completed_unweighted: every cut-in counts
              once; completed_lost_twice: the weights squared, as if twice as many were lost. attempts: the onset of an attempt
              (womdcut.attempts) that touches the line, completed or not; attempts_reach_0.3_m: that comes 0.3 m or more
              over it. Rows of a cutter inside an attempt are left out of the last two.
    lane_control   the same for human followers alone, 15 to 40 m ahead of the SDC: those in its lane against those in other lanes.
              Do drivers cut in more often in the lane the SDC drives in, whoever is there?
ESTIMATORS of each:
    conditional_logit   within the instant (segment x time; same_cutter: cutter x time) with H1's bands of lag gap and cutter speed
              as covariates (womdcut.clogit). A cut-in changes the rows that follow it: its cutter leaves them, and may come back
              with another follower. Within an instant the past is the same for all rows, as in a partial likelihood.
    conditional_logit_adjusted   the same with the covariates of the registered hazard model added (COVARIATES).
    mantel_haenszel     H1's own, within segment x lag-gap band x cutter-speed band (same_cutter: cutter x time) with a
              bootstrap over segments. It pools the rows of a whole segment and comes out too high here, by 5 to 16% in
              simulations on the development rows (scripts/s52_estimator_simulation.py).
    by_place  conditional logit within the instant over the followers that drive with the SDC: the odds of a recorded cut-in and
              of an attempt for the SDC and for human followers at other PLACES, against those beside the SDC. Every segment
              counts, also those without a cutter in front of the SDC; `junction` is a further covariate.
    steps     H1 itself, by Mantel-Haenszel, over the followers of three of the designs: all rows (registered) and near rows, no weights.

    acc = {}
    for each part of whole scenarios:   collect(acc, record_loss.columns(rows, records, events, tries) with COVARIATES)
    result(acc)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from womdcut import clogit
from womdcut import record_loss as rl

GAPS, SPEEDS = 5, 3                    # number of bands gb and vb
BANDS = GAPS * SPEEDS
ROADS = ("all_rows", "outside_junctions")
# greatest distance of the human followers from the SDC along the road; inf: every one that drives with the SDC, None: every one
DESIGNS = {"beside_sdc": rl.BESIDE, "beside_10_m": 10.0, "beside_20_m": 20.0, "beside_30_m": 30.0,
           "beside_not_from_the_sdcs_lane": rl.BESIDE, "same_cutter": None, "with_sdc": math.inf, "all_followers": None}
STEPS = ("all_followers", "with_sdc", "beside_sdc")
OUTCOMES = ("completed", "completed_unweighted", "completed_lost_twice", "attempts", "attempts_reach_0.3_m")
ESTIMATORS = ("conditional_logit", "conditional_logit_adjusted", "mantel_haenszel")
REACH = 0.3                            # m over the line
NEXT_LANE = 5.5                        # m across the SDC's heading: a follower beside it and closer than this is in the next lane
CONTROL = (15.0, 40.0)                 # m ahead of the SDC, followers of lane_control
PLACES = {"behind_more_than_45_m": (-math.inf, -45.0), "behind_30_45_m": (-45.0, -30.0), "behind_15_30_m": (-30.0, -15.0),
          "ahead_15_30_m": (15.0, 30.0), "ahead_30_45_m": (30.0, 45.0), "ahead_more_than_45_m": (45.0, math.inf)}
# of the registered hazard model (scripts/s45): lag gap, gap to the leader in the target lane and whether there is one, the cutter's
# speed, its headway to its own leader and whether there is one, the end of its lane within 100 m, the side of the move
COVARIATES = ("lag_gap", "lead_gap_f", "has_lead", "v_c", "own_thw_f", "has_own", "lane_end_100", "to_left")


def followers(x: pd.DataFrame, name: str) -> np.ndarray:
    """bool: the rows of the SDC and of the human followers of a design (DESIGNS)."""
    limit = DESIGNS[name]
    if limit is None:
        return np.ones(len(x), dtype=bool)
    sdc, with_sdc = (x["sdc"] == 1).to_numpy(), (x["group"] <= 2).to_numpy()
    if math.isinf(limit):
        return with_sdc
    lat = x["lat"].to_numpy()
    beside = with_sdc & (np.abs(x["lon"].to_numpy()) <= limit) & (np.abs(lat) >= rl.BESIDE_LAT)
    if name == "beside_not_from_the_sdcs_lane":
        beside &= ~((np.abs(lat) < NEXT_LANE) & ((x["to_left"] == 1).to_numpy() == (lat > 0)))
    return sdc | beside


def on_road(x: pd.DataFrame, road: str) -> np.ndarray:
    return np.ones(len(x), dtype=bool) if road == "all_rows" else (x["junction"] == 0).to_numpy()


def lane_control(x: pd.DataFrame) -> pd.DataFrame:
    """The rows of the human followers that drive with the SDC, CONTROL m ahead of it, with those in its lane in the SDC's place:
    sdc 1 and group 0, those in the other lanes sdc 0 and group 1."""
    lon, own = x["lon"].to_numpy(), np.abs(x["lat"].to_numpy()) < rl.BESIDE_LAT
    i = (x["sdc"] == 0).to_numpy() & (x["group"] <= 2).to_numpy() & (lon > CONTROL[0]) & (lon <= CONTROL[1])
    group = 1 - own[i].astype(int)
    return x[i].assign(sdc=1 - group, group=group, cell=group * len(rl.DISTANCES) + x["cell"].to_numpy()[i] % len(rl.DISTANCES))


# ---- counted rows and the two estimators --------------------------------------------------------------

def useful(stratum: np.ndarray, group: np.ndarray, event: np.ndarray) -> np.ndarray:
    """bool: the rows of the strata with an event and with rows of two groups or more."""
    st, names = pd.factorize(stratum)
    m = len(names)
    low, high = np.full(m, np.iinfo(np.int64).max), np.full(m, -1, dtype=np.int64)
    np.minimum.at(low, st, group.astype(np.int64))
    np.maximum.at(high, st, group.astype(np.int64))
    return ((np.bincount(st, weights=event, minlength=m) > 0) & (high > low))[st]


def table(stratum: np.ndarray, kind: np.ndarray, group: np.ndarray, event: np.ndarray, weight: np.ndarray, unit: np.ndarray) -> dict:
    """The rows counted by stratum and kind (int codes >= 0; what tells the rows of a stratum apart, their group among it), only
    the useful() strata: for each count the stratum, the kind, the unit of the stratum (e.g. its segment), n rows, k events and
    d the sum of the events' weights."""
    keep, width = useful(stratum, group, event), int(kind.max(initial=0)) + 1
    st = np.unique(stratum[keep], return_inverse=True)[1]
    codes, first, row = np.unique(st.astype(np.int64) * width + kind[keep], return_index=True, return_inverse=True)
    event, m = event[keep], len(codes)
    return {"stratum": codes // width, "kind": codes % width, "unit": unit[keep][first], "n": np.bincount(row, minlength=m),
            "k": np.bincount(row, weights=event, minlength=m), "d": np.bincount(row, weights=event * weight[keep], minlength=m)}


def mantel_haenszel(t: dict, sdc: np.ndarray, extra: np.ndarray | None = None) -> dict:
    """Mantel-Haenszel sums of the counts `t` (table) within stratum (x extra) per unit: unit, num, den and the events in strata with
    both kinds of follower. sdc: which counts are rows of the SDC. Every row counts once: the events that a weight adds are
    taken from the stratum's rows without one, among which the lost ones are. (Were the rows to grow with the weights, a
    stratum would count less where a cut-in ahead of a human was recorded, and in strata of few rows the odds ratio would come
    out too high.)"""
    code = t["stratum"] if extra is None else t["stratum"] * (int(extra.max(initial=0)) + 1) + extra
    _, first, st = np.unique(code, return_index=True, return_inverse=True)
    m = len(first)
    e1, n1, e0, n0 = (np.bincount(st, weights=v, minlength=m) for v in (t["d"] * sdc, t["n"] * sdc, t["d"] * ~sdc, t["n"] * ~sdc))
    unit, of = np.unique(t["unit"][first], return_inverse=True)
    both = ((n1 > 0) & (n0 > 0))[st]
    return {"unit": unit, "num": np.bincount(of, weights=e1 * (n0 - e0) / (n1 + n0), minlength=len(unit)),
            "den": np.bincount(of, weights=e0 * (n1 - e1) / (n1 + n0), minlength=len(unit)),
            "events": {name: int(t["k"][both & (sdc == (v == 1))].sum()) for v, name in rl.KINDS}}


def join(parts: list[dict]) -> dict:
    """The sums of mantel_haenszel() of parts without a common unit as one."""
    return {**{k: np.concatenate([p[k] for p in parts]) for k in ("unit", "num", "den")},
            "events": {name: sum(p["events"][name] for p in parts) for _, name in rl.KINDS}}


def ratio(log: float, se: float) -> dict:
    return {"log_odds_ratio": log, "se": se, "odds_ratio": round(math.exp(log), 4),
            "ci95": [round(math.exp(log - 1.96 * se), 4), round(math.exp(log + 1.96 * se), 4)]}


def bootstrap(p: dict, units: int, n_boot: int, seed: int) -> dict:
    """The odds ratio of mantel_haenszel()'s sums with its bootstrap standard error (of the log), normal and percentile 95%
    intervals. `units`: how many units (segments) the sample has; those that add nothing to the sums are drawn as well."""
    use = (p["num"] != 0) | (p["den"] != 0)                               # below 0 where weighted events exceed the rows of a stratum
    num, den, k = p["num"][use], p["den"][use], int(use.sum())
    if not (num.sum() > 0 and den.sum() > 0):
        return {"log_odds_ratio": None, "events_in_those_strata": p["events"]}
    share = np.append(np.full(k, 1.0 / units), max(units - k, 0) / units)
    rng, draws = np.random.default_rng(seed), []
    for done in range(0, n_boot, 200):
        m = rng.multinomial(units, share, size=min(200, n_boot - done))[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            draws.append(np.log((m @ num) / (m @ den)))                   # a draw without events on one side: not finite
    log = np.concatenate(draws)
    good = log[np.isfinite(log)]
    if len(good) < 2:
        return {"log_odds_ratio": None, "events_in_those_strata": p["events"]}
    low, high = np.nanpercentile(np.exp(log), [2.5, 97.5])
    return {**ratio(float(np.log(num.sum() / den.sum())), float(np.std(good, ddof=1))),
            "percentile_ci": [round(float(v), 4) if np.isfinite(v) else None for v in (low, high)], "events_in_those_strata": p["events"]}


def band_columns(band: np.ndarray) -> list[np.ndarray]:
    """The indicators of the lag-gap and cutter-speed bands (band = gb * SPEEDS + vb), the lowest of each left out."""
    return [band // SPEEDS == i for i in range(1, GAPS)] + [band % SPEEDS == i for i in range(1, SPEEDS)]


def coefficient(r: dict, j: int = 0) -> dict:
    """The odds ratio of column j of a fit of womdcut.clogit."""
    v = float(r["cov"][j, j])
    return ratio(float(r["beta"][j]), math.sqrt(v)) if r["converged"] and np.isfinite(v) else {"log_odds_ratio": None}


def instants(x: pd.DataFrame, of: str = "segment") -> np.ndarray:
    """A code of segment (or cutter) x time for each row."""
    return x[of].to_numpy(np.int64) * 10_000 + x["step"].to_numpy(np.int64)


def compare(x: pd.DataFrame, event: np.ndarray, weight: np.ndarray, units: int, n_boot: int, seed: int, of: str = "segment") -> dict:
    """The ESTIMATORS for the rows x of one design: the odds of `event` in front of the SDC against in front of the others, within
    the instants of a segment or of a cutter (`of`)."""
    sdc, band, unit = (x["sdc"] == 1).to_numpy(), x["band"].to_numpy(np.int64), x["unit"].to_numpy()
    now = instants(x, of)
    t = table(now, band + BANDS * sdc, sdc, event, weight, unit)
    none, is_sdc = {"log_odds_ratio": None, "events_in_those_strata": {name: 0 for _, name in rl.KINDS}}, t["kind"] >= BANDS
    if t["n"].size == 0:
        logit = adjusted = none
    else:
        events = {"events_in_those_strata": {name: int(t["k"][is_sdc == (v == 1)].sum()) for v, name in rl.KINDS}}
        logit = {**coefficient(clogit.fit(np.column_stack([is_sdc, *band_columns(t["kind"] % BANDS)]), t["n"], t["d"], t["stratum"], t["unit"])), **events}
        i = useful(now, sdc, event)
        z = np.column_stack([sdc[i], *band_columns(band[i]), x.loc[i, list(COVARIATES)].to_numpy(float)])
        adjusted = {**coefficient(clogit.fit(z, np.ones(len(z)), (event * weight)[i], now[i], unit[i])), **events}
    if of == "segment":                                                                  # H1's strata
        t = table(x["segment"].to_numpy(np.int64), band + BANDS * sdc, sdc, event, weight, unit)
    sums = mantel_haenszel(t, t["kind"] >= BANDS, t["kind"] % BANDS if of == "segment" else None)
    return dict(zip(ESTIMATORS, (logit, adjusted, bootstrap(sums, units, n_boot, seed)), strict=True))


def places(x: pd.DataFrame) -> np.ndarray:
    """int: where the follower of each row is, of those that drive with the SDC: 0 the SDC, 1 beside it, 2 in its lane within
    rl.BESIDE m of it, 3 and more one of PLACES."""
    group, lon = x["group"].to_numpy(), x["lon"].to_numpy()
    low = [v[0] for v in PLACES.values()]
    return np.select([group == 0, group == 1, np.abs(lon) <= rl.BESIDE], [0, 1, 2], 2 + np.searchsorted(low, lon, side="right"))


def by_place(x: pd.DataFrame, event: np.ndarray, weight: np.ndarray) -> dict:
    """The odds of `event` for the SDC, for the human followers in its lane within rl.BESIDE m of it and for those at each of PLACES,
    against those beside the SDC, within the instant. x: rows of several_places()."""
    place, names = places(x), ["sdc", "human_beside_sdc", "in_the_sdcs_lane_within_15_m", *PLACES]
    kind = (place * 2 + (x["junction"].to_numpy() != 0)) * BANDS + x["band"].to_numpy(np.int64)
    t = table(instants(x), kind, place, event, weight, x["unit"].to_numpy())
    p, junction = t["kind"] // (2 * BANDS), t["kind"] // BANDS % 2
    shown = [0, *range(2, len(names))]
    r = clogit.fit(np.column_stack([*(p == i for i in shown), junction == 1, *band_columns(t["kind"] % BANDS)]), t["n"], t["d"], t["stratum"], t["unit"])
    n = {names[i]: {"rows": int(t["n"][p == i].sum()), "events": int(t["k"][p == i].sum())} for i in range(len(names))}
    return {"human_beside_sdc": n["human_beside_sdc"], **{names[i]: {**n[names[i]], **coefficient(r, j)} for j, i in enumerate(shown)}}


# ---- the block ------------------------------------------------------------------------------------------

def both_kinds(d: pd.DataFrame) -> pd.DataFrame:
    """The near rows of the segments that hold such rows of both kinds of follower and a cut-in or an attempt."""
    d = d[d["near"].to_numpy() == 1]
    return d[useful(d["segment"].to_numpy(), d["sdc"].to_numpy(), ((d["y"] == 1) | np.isfinite(d["touch"])).to_numpy())]


def several_places(d: pd.DataFrame) -> pd.DataFrame:
    """The near rows of the followers that drive with the SDC, at the instants with a cut-in or an attempt and followers at two
    places() or more."""
    d = d[((d["near"] == 1) & (d["group"] <= 2)).to_numpy()]
    return d[useful(instants(d), places(d), ((d["y"] == 1) | np.isfinite(d["touch"])).to_numpy())]


def collect(acc: dict, x: pd.DataFrame) -> None:
    """Add one part (record_loss.columns() with COVARIATES, whole scenarios) to acc: the counts of record_loss.collect by kind of road,
    the unweighted sums of `steps`, and the rows that the comparisons need."""
    code, uids = pd.factorize(x["uid"])
    seen = acc.setdefault("uids", [])
    base, cutters = sum(len(u) for u in seen), acc.get("cutters", 0)
    pair = pd.MultiIndex.from_arrays([x["uid"], x["cutter_id"]]).factorize()[0]
    seen.append(np.asarray(uids))
    acc["cutters"] = cutters + int(pair.max(initial=-1)) + 1
    d = pd.DataFrame({"segment": (code + base).astype(np.int32), "cutter": (pair + cutters).astype(np.int32),
                      "step": np.rint(x["t"].to_numpy(float) * 10).astype(np.int32),
                      "band": (x["gb"].to_numpy() * SPEEDS + x["vb"].to_numpy()).astype(np.int8),
                      **{k: x[k].to_numpy().astype(np.int8) for k in ("junction", "sdc", "y", "group", "cell", "near", "inside", "lost")},
                      **{k: x[k].to_numpy().astype(np.float32) for k in ("lon", "lat", "left", "need", "line", "touch", "reach", *COVARIATES)}})
    control = lane_control(d)
    for road in ROADS:
        for name, rows in (("records", x), ("lane_records", control)):
            rl.collect(acc.setdefault(name, {}).setdefault(road, {}), rows[on_road(rows, road)])
    event, one = (d["y"] == 1).to_numpy(), np.ones(len(d))
    for rows, m in (("registered", np.ones(len(d), dtype=bool)), ("near", d["near"].to_numpy() == 1)):
        for road in ROADS:
            for name in STEPS:
                i = m & on_road(d, road) & followers(d, name)
                sdc, segment = (d["sdc"] == 1).to_numpy()[i], d["segment"].to_numpy(np.int64)[i]
                t = table(segment, d["band"].to_numpy(np.int64)[i] + BANDS * sdc, sdc, event[i], one[i], segment)
                acc.setdefault("steps", {}).setdefault((rows, road, name), []).append(mantel_haenszel(t, t["kind"] >= BANDS, t["kind"] % BANDS))
    acc.setdefault("rows", []).append(both_kinds(d))
    acc.setdefault("lane_rows", []).append(both_kinds(control))
    acc.setdefault("place_rows", []).append(several_places(d))


def by_unit(p: dict, unit: np.ndarray) -> dict:
    """The sums p by segment added up by the unit of each segment (unit[segment])."""
    names, code = np.unique(unit[p["unit"]], return_inverse=True)
    return {**p, "unit": names, **{k: np.bincount(code, weights=p[k], minlength=len(names)) for k in ("num", "den")}}


def outcomes(x: pd.DataFrame, cut_in: np.ndarray, attempt: np.ndarray) -> dict:
    """For each of OUTCOMES the rows with it, how much each counts, and the rows at risk of it."""
    done, tried, free = (x["y"] == 1).to_numpy(), np.isfinite(x["touch"].to_numpy()), x["inside"].to_numpy() == 0
    every, one = np.ones(len(x), dtype=bool), np.ones(len(x))
    return dict(zip(OUTCOMES, ((done, cut_in, every), (done, one, every), (done, cut_in ** 2, every), (tried, attempt, free),
                               (tried & (x["reach"] >= REACH).to_numpy(), attempt, free)), strict=True))


def by_group(x: pd.DataFrame, value: np.ndarray, rows: np.ndarray, of: callable) -> dict:
    """of(the values of the rows) for each kind of follower among them."""
    group = x["group"].to_numpy()[rows]
    return {g: of(value[rows][group == i]) for i, g in enumerate(rl.GROUPS) if (group == i).any()}


def mean_max(w: np.ndarray) -> dict:
    return {"mean": round(float(w.mean()), 4), "max": round(float(w.max()), 4), "n": len(w)}


def result(acc: dict, n_boot: int = 2000, seed: int = 20261213, cluster: pd.Series | None = None) -> dict:
    """The comparisons (module docstring) from the parts of collect(). cluster: uid -> name for every segment of the sample, e.g.
    the drive it comes from; then these are the units of the bootstrap and of the sandwich, in place of the segments."""
    uids = np.concatenate(acc["uids"])
    unit, units = np.arange(len(uids)), len(uids)
    if cluster is not None:
        name = cluster.reindex(uids)
        if name.isna().any():
            raise ValueError("a segment of the rows has no cluster")
        unit, units = pd.factorize(name.to_numpy())[0], int(cluster.nunique())
    every, control, placed = (pd.concat(acc[k], ignore_index=True) for k in ("rows", "lane_rows", "place_rows"))
    every, control, placed = (d.assign(unit=unit[d["segment"].to_numpy()]) for d in (every, control, placed))
    out: dict = {"segments": len(uids), **({} if cluster is None else {"clusters": units}), "draws": n_boot,
                 "records": {}, "after_touching_the_line_expected": {}, "weight": {}, "steps": {}, "designs": {}, "lane_control": {}, "by_place": {}}
    done = (every["y"] == 1).to_numpy()
    out["need_s"] = by_group(every, every["need"].to_numpy(float), done,
                             lambda v: dict(zip(("p05", "median", "p95"), np.round(np.percentile(v, [5, 50, 95]), 2).tolist(), strict=True)))
    for (rows, road, name), parts in acc["steps"].items():
        out["steps"].setdefault(rows, {}).setdefault(road, {})[name] = bootstrap(by_unit(join(parts), unit), units, n_boot, seed)
    for road in ROADS:
        x, records = every[on_road(every, road)], acc["records"][road]
        cells, after = rl.curves(records)
        cut_in, attempt = rl.weights(x, cells, after)
        what = outcomes(x, cut_in, attempt)
        out["records"][road] = rl.summary(records)
        out["after_touching_the_line_expected"][road] = {
            rl.GROUPS[int(i)]: [round(v, 4) for v in rl.expected_after(cells, q["cell"].to_numpy(), q["touch"].to_numpy(float))]
            for i, q in rl.on_the_line(x).groupby("group")}
        out["weight"][road] = {"completed": by_group(x, cut_in, what["completed"][0], mean_max), "attempts": by_group(x, attempt, what["attempts"][0], mean_max)}
        out["designs"][road] = {}
        for name in DESIGNS:
            i, of = followers(x, name), "cutter" if name == "same_cutter" else "segment"
            out["designs"][road][name] = {k: compare(x[i & risk], event[i & risk], w[i & risk], units, n_boot, seed, of) for k, (event, w, risk) in what.items()}
        x = placed[on_road(placed, road)]
        what = outcomes(x, *rl.weights(x, cells, after))
        out["by_place"][road] = {k: by_place(x[risk], event[risk], w[risk]) for k, (event, w, risk) in what.items() if k in ("completed", "attempts")}
        x = control[on_road(control, road)]
        what = outcomes(x, *rl.weights(x, *rl.curves(acc["lane_records"][road])))
        out["lane_control"][road] = {k: compare(x[risk], event[risk], w[risk], units, n_boot, seed) for k, (event, w, risk) in what.items()}
    return out
