"""H1 between followers that are recorded alike: the SDC against the human followers beside it, and other designs.

The odds ratio H1 compares the cut-ins in front of the SDC with those in front of every human follower whose cutter is
within 60 m of the SDC. These differ from the SDC in two ways that have nothing to do with how anybody drives: the records
of their cutters end sooner (womdcut.record_loss), and they are elsewhere. Their cutters are ahead of the SDC, abreast of it or
behind it, on its own road or on another one, and lane changes are recorded less often at some of these places than at
others. The cutters of the human followers beside the SDC are where the SDC's own cutters are. Such a follower differs
from the SDC in little else than in not being the SDC.

All comparisons here use the near rows and, for completed cut-ins and for attempts, the weights of womdcut.record_loss.
    DESIGNS   which human followers are compared with the SDC, and within what. The first is the main one: H1 as it is, with only
              the human followers beside the SDC. The others move the limit of 15 m, compare rows of the same instant, rows of the
              same cutter (it can move in front of the SDC or of a human follower), or take in the followers at other places.
    ROADS     all rows, as H1; and those outside junctions, as H2 to H5: where lanes run side by side and a lane change crosses
              a lane line. In a junction the lanes are turning paths drawn on the map.
    OUTCOMES  completed: H1's outcome, the onset of a valid lane change within 0.5 s. completed_unweighted: the same, every
              cut-in counted once. attempts: the onset of an attempt (womdcut.attempts) that touches the line, completed or not;
              attempts_reach_0.3_m: that comes 0.3 m or more over it. Rows of a cutter inside an attempt are left out of the last two.
Each is given by two estimators. mantel_haenszel: H1's own, the Mantel-Haenszel odds ratio within segment x lag-gap band
x cutter-speed band (within the instant or cutter in those two designs) with a bootstrap over segments; it uses only the
strata with rows of both kinds of follower. conditional_logit: within the segment (instant, cutter), the bands as
covariates (womdcut.clogit), which also uses segments in which the SDC and the humans are never in the same bands.
    by_place  conditional logit within segments over the followers that drive with the SDC: the odds of a recorded cut-in and of
              an attempt for the SDC and for human followers at other PLACES along the road, against those beside the SDC.
    steps     H1 itself over the followers of three of the designs: all rows (registered) and near rows, no weights.

    acc = {}
    for each part of whole scenarios:   collect(acc, record_loss.columns(rows, records, events, tries))
    result(acc)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from womdcut import clogit
from womdcut import record_loss as rl

GAPS, SPEEDS = 5, 3                    # number of bands gb and vb
H1_STRATA = ("segment", "bands")
# name: (greatest distance of the follower from the SDC along the road, inf: any follower that drives with the SDC, None: every
# follower; what the rows of a stratum share)
DESIGNS = {"beside_sdc": (rl.BESIDE, "segment"), "beside_10_m": (10.0, "segment"), "beside_20_m": (20.0, "segment"),
           "beside_30_m": (30.0, "segment"), "beside_same_instant": (rl.BESIDE, "instant"), "same_cutter": (None, "cutter"),
           "with_sdc": (math.inf, "segment"), "all_followers": (None, "segment")}
STEPS = ("all_followers", "with_sdc", "beside_sdc")
ROADS = ("all_rows", "outside_junctions")
OUTCOMES = ("completed", "completed_unweighted", "attempts", "attempts_reach_0.3_m")
REACH = 0.3                            # m over the line
PLACES = {"behind_more_than_45_m": (-math.inf, -45.0), "behind_30_45_m": (-45.0, -30.0), "behind_15_30_m": (-30.0, -15.0),
          "ahead_15_30_m": (15.0, 30.0), "ahead_30_45_m": (30.0, 45.0), "ahead_more_than_45_m": (45.0, math.inf)}


def followers(x: pd.DataFrame, limit: float | None) -> np.ndarray:
    """bool: the rows of the SDC and of the human followers of a design (DESIGNS)."""
    if limit is None:
        return np.ones(len(x), dtype=bool)
    along = (x["group"] <= 2).to_numpy()
    return along if math.isinf(limit) else (x["sdc"] == 1).to_numpy() | (along & (np.abs(x["lon"].to_numpy()) <= limit))


def on_road(x: pd.DataFrame, road: str) -> np.ndarray:
    return np.ones(len(x), dtype=bool) if road == "all_rows" else (x["junction"] == 0).to_numpy()


# ---- counted rows and the two estimators --------------------------------------------------------------

def table(stratum: np.ndarray, kind: np.ndarray, group: np.ndarray, event: np.ndarray, weight: np.ndarray, unit: np.ndarray) -> dict:
    """The rows counted by stratum and kind (int codes >= 0; what tells the rows of a stratum apart, their group among it), only
    the strata with an event and with rows of two groups or more: for each count the stratum, the kind, the unit of the stratum
    (e.g. its segment), n rows, k events and d the sum of the events' weights."""
    _, st = np.unique(stratum, return_inverse=True)
    m = int(st.max(initial=-1)) + 1
    low, high = np.full(m, np.iinfo(np.int64).max), np.full(m, -1, dtype=np.int64)
    np.minimum.at(low, st, group.astype(np.int64))
    np.maximum.at(high, st, group.astype(np.int64))
    keep = ((np.bincount(st, weights=event, minlength=m) > 0) & (high > low))[st]
    width = int(kind.max(initial=0)) + 1
    code = st[keep].astype(np.int64) * width + kind[keep]
    event, weight, unit = event[keep], weight[keep], unit[keep]
    codes, first, row = np.unique(code, return_index=True, return_inverse=True)
    m = len(codes)
    return {"stratum": codes // width, "kind": codes % width, "unit": unit[first], "n": np.bincount(row, minlength=m),
            "k": np.bincount(row, weights=event, minlength=m), "d": np.bincount(row, weights=event * weight, minlength=m)}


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
    use = (p["num"] > 0) | (p["den"] > 0)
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


def logit(t: dict, x: list[np.ndarray], cluster: np.ndarray) -> dict:
    return clogit.fit(np.column_stack(x).astype(float), t["n"], t["d"], t["stratum"], cluster)


def compare(x: pd.DataFrame, share: str, event: np.ndarray, weight: np.ndarray, units: int, n_boot: int, seed: int) -> dict:
    """Both estimators for the rows x of one design: the odds of `event` in front of the SDC against in front of the others,
    within the segment, instant or cutter (`share`)."""
    seg, sdc, band = x["segment"].to_numpy(), (x["sdc"] == 1).to_numpy(), x["band"].to_numpy(np.int64)
    stratum = {"segment": seg, "cutter": x["cutter"].to_numpy(), "instant": seg.astype(np.int64) * 10_000 + x["step"].to_numpy()}[share]
    t = table(stratum, band + GAPS * SPEEDS * sdc, sdc, event, weight, x["unit"].to_numpy())
    if t["n"].size == 0:
        none = {"log_odds_ratio": None, "events_in_those_strata": {"sdc": 0, "hdv": 0}}
        return {"mantel_haenszel": none, "conditional_logit": none}
    is_sdc, b = t["kind"] >= GAPS * SPEEDS, t["kind"] % (GAPS * SPEEDS)
    sums = mantel_haenszel(t, is_sdc, b if share == "segment" else None)
    events = {name: int(t["k"][is_sdc == (v == 1)].sum()) for v, name in rl.KINDS}
    r = logit(t, [is_sdc, *band_columns(b)], t["unit"])
    v = float(r["cov"][0, 0])
    fit = ratio(float(r["beta"][0]), math.sqrt(v)) if r["converged"] and np.isfinite(v) else {"log_odds_ratio": None}
    return {"mantel_haenszel": bootstrap(sums, units, n_boot, seed), "conditional_logit": {**fit, "events_in_those_strata": events}}


def by_place(x: pd.DataFrame, event: np.ndarray, weight: np.ndarray) -> dict:
    """The odds of `event` for the SDC and for the human followers at each of PLACES against those beside the SDC."""
    keep = ((x["group"] <= 2) & np.isfinite(x["lon"])).to_numpy()
    x, event, weight = x[keep], event[keep], weight[keep]
    group, lon = x["group"].to_numpy(), x["lon"].to_numpy()
    low = [v[0] for v in PLACES.values()]
    place = np.where(group < 2, group, 1 + np.searchsorted(low, lon, side="right"))         # 0 the SDC, 1 beside it, then PLACES
    names = ["sdc", "human_beside_sdc", *PLACES]
    kind = (place * 2 + (x["junction"].to_numpy() != 0)) * GAPS * SPEEDS + x["band"].to_numpy(np.int64)
    t = table(x["segment"].to_numpy(), kind, place, event, weight, x["unit"].to_numpy())
    p, junction, b = t["kind"] // (2 * GAPS * SPEEDS), t["kind"] // (GAPS * SPEEDS) % 2, t["kind"] % (GAPS * SPEEDS)
    shown = [0, *range(2, len(names))]
    r = logit(t, [*(p == i for i in shown), junction == 1, *band_columns(b)], t["unit"])
    out = {"human_beside_sdc": {"rows": int(t["n"][p == 1].sum()), "events": int(t["k"][p == 1].sum())}}
    for j, i in enumerate(shown):
        n = {"rows": int(t["n"][p == i].sum()), "events": int(t["k"][p == i].sum())}
        v = float(r["cov"][j, j])
        out[names[i]] = {**n, **(ratio(float(r["beta"][j]), math.sqrt(v)) if r["converged"] and np.isfinite(v) else {"log_odds_ratio": None})}
    return out


# ---- the block ------------------------------------------------------------------------------------------

def collect(acc: dict, x: pd.DataFrame) -> None:
    """Add one part (record_loss.columns(), whole scenarios) to acc: the counts of record_loss.collect, the unweighted sums of
    `steps`, and the near rows of the segments that hold such rows of both kinds of follower and a cut-in or an attempt."""
    rl.collect(acc.setdefault("records", {}), x)
    code, uids = pd.factorize(x["uid"])
    seen = acc.setdefault("uids", [])
    base, cutters = sum(len(u) for u in seen), acc.get("cutters", 0)
    pair = pd.MultiIndex.from_arrays([x["uid"], x["cutter_id"]]).factorize()[0]
    seen.append(np.asarray(uids))
    acc["cutters"] = cutters + int(pair.max(initial=-1)) + 1
    d = pd.DataFrame({"segment": (code + base).astype(np.int32), "cutter": (pair + cutters).astype(np.int32),
                      "step": np.rint(x["t"].to_numpy(float) * 10).astype(np.int32),
                      "band": (x["gb"].to_numpy() * SPEEDS + x["vb"].to_numpy()).astype(np.int8),
                      **{k: x[k].to_numpy().astype(np.int8) for k in ("junction", "sdc", "y", "group", "cell", "near", "inside")},
                      **{k: x[k].to_numpy().astype(np.float32) for k in ("lon", "left", "need", "line", "touch", "reach")}})
    near, event, one = d["near"].to_numpy() == 1, (d["y"] == 1).to_numpy(), np.ones(len(d))
    for rows, m in (("registered", np.ones(len(d), dtype=bool)), ("near", near)):
        for road in ROADS:
            for name in STEPS:
                i = m & on_road(d, road) & followers(d, DESIGNS[name][0])
                sdc, band = (d["sdc"] == 1).to_numpy()[i], d["band"].to_numpy(np.int64)[i]
                t = table(d["segment"].to_numpy()[i], band + GAPS * SPEEDS * sdc, sdc, event[i], one[i], d["segment"].to_numpy()[i])
                kind = t["kind"]
                acc.setdefault("steps", {}).setdefault((rows, road, name), []).append(
                    mantel_haenszel(t, kind >= GAPS * SPEEDS, kind % (GAPS * SPEEDS)))
    d = d[near]
    g = d.assign(event=(d["y"] == 1) | np.isfinite(d["touch"])).groupby("segment")
    acc.setdefault("rows", []).append(d[(g["event"].transform("max") & (g["sdc"].transform("max") > g["sdc"].transform("min"))).to_numpy(bool)])


def by_unit(p: dict, unit: np.ndarray) -> dict:
    """The sums p by segment added up by the unit of each segment (unit[segment])."""
    names, code = np.unique(unit[p["unit"]], return_inverse=True)
    return {**p, "unit": names, **{k: np.bincount(code, weights=p[k], minlength=len(names)) for k in ("num", "den")}}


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
    cells, after = rl.curves(acc["records"])
    x = pd.concat(acc["rows"], ignore_index=True)
    x["unit"] = unit[x["segment"].to_numpy()]
    cut_in, attempt = rl.weights(x, cells, after)
    done, tried, free = (x["y"] == 1).to_numpy(), np.isfinite(x["touch"].to_numpy()), x["inside"].to_numpy() == 0
    every, one = np.ones(len(x), dtype=bool), np.ones(len(x))
    outcome = {"completed": (done, cut_in, every), "completed_unweighted": (done, one, every), "attempts": (tried, attempt, free),
               "attempts_reach_0.3_m": (tried & (x["reach"] >= REACH).to_numpy(), attempt, free)}
    assert tuple(outcome) == OUTCOMES
    designs: dict = {}
    for road in ROADS:
        for name, (limit, share) in DESIGNS.items():
            for what, (event, weight, risk) in outcome.items():
                i = on_road(x, road) & followers(x, limit) & risk
                designs.setdefault(road, {}).setdefault(name, {})[what] = compare(x[i], share, event[i], weight[i], units, n_boot, seed)
    steps: dict = {}
    for (rows, road, name), parts in acc["steps"].items():
        steps.setdefault(rows, {}).setdefault(road, {})[name] = bootstrap(by_unit(join(parts), unit), units, n_boot, seed)
    places = {road: {what: by_place(x[on_road(x, road) & risk], event[on_road(x, road) & risk], weight[on_road(x, road) & risk])
                     for what, (event, weight, risk) in outcome.items() if what in ("completed", "attempts")} for road in ROADS}

    def by_group(value: np.ndarray, rows: np.ndarray, of: callable) -> dict:
        group = x["group"].to_numpy()[rows]
        return {g: of(value[rows][group == i]) for i, g in enumerate(rl.GROUPS) if (group == i).any()}

    def mean_max(w: np.ndarray) -> dict:
        return {"mean": round(float(w.mean()), 4), "max": round(float(w.max()), 4), "n": len(w)}

    expected = {rl.GROUPS[int(i)]: [round(v, 4) for v in rl.expected_after(cells, q["cell"].to_numpy(), q["touch"].to_numpy(float))]
                for i, q in rl.on_the_line(x).groupby("group")}
    return {"segments": len(uids), **({} if cluster is None else {"clusters": units}), "records": rl.summary(acc["records"]),
            "after_touching_the_line_expected": expected,
            "need_s": by_group(x["need"].to_numpy(float), done, lambda v: dict(zip(("p05", "median", "p95"), np.round(np.percentile(v, [5, 50, 95]), 2).tolist(), strict=True))),
            "weight": {"completed": by_group(cut_in, done, mean_max), "attempts": by_group(attempt, tried, mean_max)},
            "steps": steps, "designs": designs, "by_place": places}
