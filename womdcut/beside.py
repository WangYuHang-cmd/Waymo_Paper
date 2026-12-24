"""The main comparison of deviation D4 with the lane of each follower held constant: how many lanes lie between it and the kerb.

As in womdcut.like_for_like the reference vehicle (WOMD's SDC, nuPlan's ego) is set against the human followers beside it, outside junctions,
within the instant. These are at the same place along the road, but not in the same lane, and drivers enter some lanes more often than others,
whoever drives there. If the reference vehicle keeps to such lanes the comparison lies above 1 for that reason alone. That is so on nuPlan, whose
ego keeps to the lanes near the kerb. On WOMD's development subset the lanes of the SDC and of the vehicles beside it differ too, but the effects
nearly cancel (qc/external_side_numbers.py).

ROWS        the near rows outside junctions of the reference vehicle and of the human followers that drive with it, at the instants with a cut-in or an
            attempt in front of one of them. A row whose lane the map does not have is left out.
ESTIMATORS  (rows, lanes): conditional logit within the instant (womdcut.clogit) with H1's bands of lag gap and cutter speed, D4's weights, and
            rows    `beside`: the reference vehicle and the human followers beside it, the rows of the main comparison. `along_the_road`: every human
                    follower that drives with the reference vehicle, with its place along the road (like_for_like.places) as a covariate, as in
                    like_for_like.by_place: many more cut-ins, and those ahead of the reference vehicle count also at the instants at which nobody
                    is beside it. The odds ratio is still that of the reference vehicle against those beside it.
            lanes   the number of lanes to the kerb as a covariate (CLASSES): `none` of it; `alike` at every place along the road; `by_place`, with
                    odds of their own for the followers beside the reference vehicle (and itself) and for those farther along the road; or
                    `other_days`: by_place and, as one covariate more, how often drivers entered that very lane of the map ahead of human followers
                    on other days, against what by_place foretells for them (entered()). Single lanes are liked more or less than their place on
                    the road says, by the drivers of every day, and a recording car that passes the same streets again and again meets them again.
                    Where no two segments share a map (WOMD) it is by_place.
            Without the lanes these are the estimates of like_for_like, from the instants with followers at two places. With them an instant also
            counts if its followers are at one place but in lanes of two CLASSES: it tells the odds of the lanes, not those of the reference vehicle.
            One whose followers are at one place and in one class, though in different lanes of the map, does not count, nor do its cut-ins in entered().
OUTCOMES    those of like_for_like, e.g. `completed` and `attempts`.

    acc = {}
    for each part of whole scenarios:   collect(acc, rows, x, records, count)
    c = Comparison(acc, cluster, stretch, days)     standard errors over the units `cluster` (e.g. days) and, if given, over stretches of road as well
        .odds(estimator, outcome)               the odds ratio, the odds of the CLASSES against two lanes to the kerb, and the cut-ins behind it
        .by_band(estimator, outcome)            the odds ratio in each band of the cutter's speed, and in each band of the lag gap
        .without_one_unit(estimator, outcome)   the smallest and the largest when one unit of `cluster` is left out, or one stretch of road
        .lanes()                                how the reference vehicle and those beside it are spread over the CLASSES
        .how_it_drives()                        speed, gap and headway of the reference vehicle against those beside it
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from womdcut import attempt_rows as ar
from womdcut import clogit
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ESTIMATORS = {"beside": ("beside", "none"), "beside, lanes": ("beside", "alike"), "along_the_road": ("along_the_road", "none"),
              "along_the_road, lanes": ("along_the_road", "alike"), "along_the_road, lanes by place": ("along_the_road", "by_place"),
              "along_the_road, lanes by place and other days": ("along_the_road", "other_days")}
CLASSES = ("none", "one", "two", "three_or_more")                                    # lanes between the follower's lane and the kerb
KERB, TWO = len(CLASSES), CLASSES.index("two")                                       # TWO: the class that the others are set against
PLACED = len(lfl.PLACES) + 3                                                         # codes of like_for_like.places
KINDS = PLACED * KERB * lfl.BANDS                                                    # codes of place, class and bands in counted()
ONE = 1.0                                                                            # cut-in, added to both numbers of entered()
SPEEDS = ("below_8_m_s", "8_to_15_m_s", "above_15_m_s")                             # of the cutter: H1's bands
GAPS = ("below_5_m", "5_to_10_m", "10_to_20_m", "20_to_40_m", "above_40_m")          # lag gap: H1's bands
FAR, LONG, SLOW = 100.0, 10.0, 1.0       # m and s: the gap and the headway ahead of a follower count as at most this; m/s: the least speed in a headway
HOW = {"speed_m_s": "speed", "gap_ahead_m": "gap", "headway_s": "headway"}
KEPT = ["uid", "step", "sdc", "y", "group", "cell", "lon", "lat", "need", "line", "touch", "reach", "inside", "band", "lag_gap", "v_c", "vb"]


# ---- the rows ----------------------------------------------------------------------------------------------

def collect(acc: dict, rows: pd.DataFrame, x: pd.DataFrame, records: pd.DataFrame, count: Callable[[pd.DataFrame], np.ndarray]) -> None:
    """Add one part (whole scenarios) to acc. rows: opportunity rows; x: the same rows as like_for_like.collect takes them; records: the vehicles
    (scripts/s25_attempts.py); count: womdcut.kerb.from_store."""
    acc.setdefault("uids", []).append(np.asarray(x["uid"].unique()))
    rl.collect(acc.setdefault("records", {}), x[(x["junction"] == 0).to_numpy()])
    acc.setdefault("rows", []).append(near_rows(rows, x, records, count))


def near_rows(rows: pd.DataFrame, x: pd.DataFrame, records: pd.DataFrame, count: Callable[[pd.DataFrame], np.ndarray], every_instant: bool = False) -> pd.DataFrame:
    """ROWS of a part, or the same at every instant: KEPT, the follower with the length of its box, its speed, its gap and headway to the vehicle ahead
    of it, `lane`, the number on the map of the lane that is entered, `lanes` to the kerb and `kerb`, their class."""
    d = x.assign(step=np.rint(x["t"].to_numpy(float) * 10).astype(np.int64), band=(x["gb"].to_numpy() * lfl.SPEEDS + x["vb"].to_numpy()).astype(np.int64))
    i = ((d["near"] == 1) & (d["junction"] == 0) & (d["group"] <= 2)).to_numpy()
    if not every_instant and i.any():
        now = pd.MultiIndex.from_frame(d.loc[i, ["uid", "step"]]).factorize()[0]
        event = ((d["y"] == 1) | np.isfinite(d["touch"])).to_numpy()[i]
        i[i] = (np.bincount(now, weights=event) > 0)[now]
    d, rows = d[i], rows[i]
    lanes = np.asarray(count(rows[["uid", "t", "follower_id", "lane_b"]]), dtype=np.int64)
    length = {who: ar.tracked(rows, records, who)["length"].to_numpy(float) for who in ("follower", "cutter")}
    # from the follower to the vehicle ahead of it in its lane: the cutter's gaps to both and its own length
    gap = np.where(rows["has_lead"].to_numpy() == 1, (rows["lag_gap"] + rows["lead_gap"]).to_numpy(float) + length["cutter"], FAR).clip(max=FAR)
    speed = rows["v_f"].to_numpy(float)
    more = {"follower": rows["follower_id"].to_numpy(), "length": length["follower"], "speed": speed, "gap": gap, "headway": (gap / np.maximum(speed, SLOW)).clip(max=LONG),
            "lane": rows["lane_b"].to_numpy(np.int64), "lanes": lanes, "kerb": np.minimum(lanes, KERB - 1)}
    return d[KEPT].assign(**more)[lanes >= 0].reset_index(drop=True)


# ---- the estimates ------------------------------------------------------------------------------------------

class Comparison:
    def __init__(self, acc: dict, cluster: pd.Series | None = None, stretch: pd.Series | None = None, days: pd.DataFrame | None = None) -> None:
        """acc: from collect(); cluster: uid -> the unit of the standard errors (default: the segment); stretch: uid -> the stretch of road, for standard
        errors that allow for both (clogit.two_ways): lanes are liked more at one place than at another, by the drivers of every day. The column
        `unit` of the rows is unit x `roads` + stretch. days: uid -> `city`, whose segments share one map, and `date` there, for `other_days` (default:
        every segment has a map of its own)."""
        uids, x = np.concatenate(acc["uids"]), pd.concat(acc["rows"], ignore_index=True)
        segment = np.arange(len(uids), dtype=np.int64)
        unit, road = (default if of is None else pd.factorize(of.reindex(uids))[0].astype(np.int64) for of, default in ((cluster, segment), (stretch, segment * 0)))
        city, day = (segment, segment) if days is None else (days["city"].reindex(uids).factorize()[0], pd.MultiIndex.from_frame(days[["city", "date"]].reindex(uids)).factorize()[0])
        if min(k.min(initial=0) for k in (unit, road, city, day)) < 0:
            raise ValueError("a segment of the rows has no unit")
        self.roads = int(road.max(initial=0)) + 1
        of_row = x["uid"].map(pd.Series(segment, index=uids)).to_numpy(np.int64)
        self.rows = x.assign(now=of_row * 10_000 + x["step"].to_numpy(np.int64), unit=(unit * self.roads + road)[of_row], day=day[of_row],
                             lane=pd.MultiIndex.from_arrays([city[of_row], x["lane"]]).factorize()[0])
        self.beside, self.outcomes = lfl.followers(self.rows, "beside_sdc"), lfl.outcomes(self.rows, *rl.weights(self.rows, *rl.curves(acc["records"])))

    def counted(self, estimator: str, outcome: str, among: np.ndarray | None = None, band: np.ndarray | None = None) -> dict:
        """counted() for the rows of an estimator, or those `among` them; band: other bands than H1's own for the rows."""
        event, weight, risk = self.outcomes[outcome]
        i = risk & self.beside if ESTIMATORS[estimator][0] == "beside" else risk.copy()
        if among is not None:
            i &= among
        x = self.rows if band is None else self.rows.assign(band=band)
        return counted(x[i], event[i], weight[i], ESTIMATORS[estimator][1])

    def odds(self, estimator: str, outcome: str = "completed", among: np.ndarray | None = None, band: np.ndarray | None = None) -> dict:
        return fit(self.counted(estimator, outcome, among, band), ESTIMATORS[estimator][1], self.roads)

    def by_band(self, estimator: str, outcome: str = "completed") -> dict:
        t, out = self.counted(estimator, outcome), {}
        band = t["kind"] % lfl.BANDS
        for what, names, of in (("cutter_speed", SPEEDS, band % lfl.SPEEDS), ("lag_gap", GAPS, band // lfl.SPEEDS)):
            out[what] = dict(zip(names, fit_parts(t, ESTIMATORS[estimator][1], [of == j for j in range(len(names))], self.roads), strict=True))
        return out

    def without_one_unit(self, estimator: str, outcome: str = "completed", stretch: bool = False) -> dict:
        t = self.counted(estimator, outcome)
        unit = t["unit"] % self.roads if stretch else t["unit"] // self.roads
        units = np.unique(unit[t["k"] > 0])
        found = [r for u in units if (r := fit({k: v[unit != u] for k, v in t.items()}, ESTIMATORS[estimator][1], self.roads))["log_odds_ratio"] is not None]
        found.sort(key=lambda r: r["log_odds_ratio"])
        ends = {name: {k: found[i][k] for k in ("log_odds_ratio", "se", "odds_ratio", "ci95")} if found else None for name, i in (("smallest", 0), ("largest", -1))}
        return {"units": len(units), "without_an_estimate": len(units) - len(found), **ends}

    def at_both(self) -> pd.DataFrame:
        """The rows of the reference vehicle and of the human followers beside it at the instants with both."""
        return at_both(self.rows[self.beside])

    def lanes(self) -> dict:
        return lanes(self.at_both())

    def how_it_drives(self) -> dict:
        """For each of HOW the mean over the instants with a row of the reference vehicle and one of a human beside it: of the vehicle, of the mean of
        those beside it (each follower once), and their difference with a standard error over units of `cluster`."""
        x, out = self.at_both().assign(unit=lambda d: d["unit"] // self.roads), {}
        for name, what in HOW.items():
            d = x.groupby(["unit", "now", "sdc", "follower"])[what].mean().groupby(["unit", "now", "sdc"]).mean().unstack("sdc")
            if d.empty:
                out[name] = None
                continue
            v = d[1].to_numpy() - d[0].to_numpy()
            by_unit = pd.Series(v - v.mean()).groupby(d.index.get_level_values("unit").to_numpy()).sum().to_numpy()
            se = float(np.sqrt((by_unit ** 2).sum()) / len(v))
            out[name] = {"reference": round(float(d[1].mean()), 3), "beside_it": round(float(d[0].mean()), 3), "difference": round(float(v.mean()), 3), "se": round(se, 3),
                         "ci95": [round(float(v.mean() - 1.96 * se), 3), round(float(v.mean() + 1.96 * se), 3)], "instants": len(v), "units": len(by_unit)}
        return out


def at_both(x: pd.DataFrame) -> pd.DataFrame:
    """The rows x (with `now`) of the instants with a row of the reference vehicle and one of another."""
    kind = x.groupby("now")["sdc"]
    return x[((kind.transform("max") == 1) & (kind.transform("min") == 0)).to_numpy()]


def lanes(x: pd.DataFrame) -> dict:
    """The share of the rows x in each of CLASSES, by kind of follower."""
    return {"rows": {name: int((x["sdc"] == v).sum()) for v, name in rl.KINDS},
            **{name: dict(zip(CLASSES, (np.bincount(k, minlength=KERB) / max(len(k), 1)).round(4).tolist(), strict=True))
               for name, k in ((name, x.loc[x["sdc"] == v, "kerb"]) for v, name in rl.KINDS)}}


def counted(x: pd.DataFrame, event: np.ndarray, weight: np.ndarray, lanes: str = "other_days") -> dict:
    """The rows x (with `now` and `unit`) counted by instant, place along the road, class of the lane and bands (like_for_like.table), and for `other_days`
    (see ESTIMATORS) also by `lane` and `day`."""
    what = lfl.places(x) * KERB + (0 if lanes == "none" else x["kerb"].to_numpy(np.int64))
    lane, day = (x[k].to_numpy(np.int64) if lanes == "other_days" else np.zeros(len(x), dtype=np.int64) for k in ("lane", "day"))
    days = int(day.max(initial=0)) + 1
    t = lfl.table(x["now"].to_numpy(np.int64), (lane * days + day) * KINDS + what * lfl.BANDS + x["band"].to_numpy(np.int64), what, event, weight, x["unit"].to_numpy(np.int64))
    return {**t, "kind": t["kind"] % KINDS, "lane": t["kind"] // KINDS // days, "day": t["kind"] // KINDS % days}


def entered(t: dict, odds: np.ndarray) -> np.ndarray:
    """For each of the rows counted() the log of how often drivers entered its lane ahead of human followers on other days, over how often the model
    foretells it, whose `odds` share out the cut-ins ahead of human followers of each instant among these followers. ONE is added to both numbers: 0
    where no other day tells of the lane."""
    human = t["kind"] >= KERB * lfl.BANDS
    seen, expected = map(on_other_days(t), (t["d"] * human, foretold(t, odds, human)))
    return np.log((seen + ONE) / (expected + ONE))


def foretold(t: dict, odds: np.ndarray, among: np.ndarray) -> np.ndarray:
    """The cut-ins ahead of the followers `among` at each instant, shared out among them by the `odds` of the rows counted()."""
    instant, there = np.unique(t["stratum"], return_inverse=True)[1], t["n"] * odds * among
    total = np.bincount(instant, there)
    return there * np.divide(np.bincount(instant, t["d"] * among), total, out=np.zeros_like(total), where=total > 0)[instant]


def on_other_days(t: dict, unit: np.ndarray | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """A function that gives each of the rows counted() the sum of a column over the rows of its lane on other days, and, with the codes of a `unit` for
    each row, over those of them that are not in its unit."""
    def over(code: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.bincount(code, v)[code]

    own = np.unique(t["lane"] * (t["day"].max() + 1) + t["day"], return_inverse=True)[1]
    if unit is None:
        return lambda v: over(t["lane"], v) - over(own, v)
    here = np.unique(t["lane"] * (unit.max() + 1) + unit, return_inverse=True)[1]
    both = np.unique(own * (here.max() + 1) + here, return_inverse=True)[1]
    return lambda v: over(t["lane"], v) - over(own, v) - over(here, v) + over(both, v)


def through_other_days(t: dict, x: np.ndarray, first: dict, r: dict) -> Callable[[np.ndarray], np.ndarray]:
    """What the rows of a unit add to the score of those outside it through the last column of x, entered(): their cut-ins are counted there, and without
    them the fit `first`, whose odds entered() takes, would be another one. To first order, for the fit r with this column, as clogit.two_ways() wants it:
    a unit that is left out is then left out of the covariate as well. Without this the standard error is too small, by about a tenth on nuPlan."""
    human, instant, cluster = t["kind"] >= KERB * lfl.BANDS, *(np.unique(t[k], return_inverse=True)[1] for k in ("stratum", "unit"))
    known, free = (np.isfinite(np.diag(f["cov"])) for f in (first, r))

    def off(columns: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """the columns less their mean in the instant"""
        total = np.bincount(instant, weight)
        return np.stack([v - np.divide(np.bincount(instant, weight * v), total, out=np.zeros_like(total), where=total > 0)[instant] for v in columns.T], axis=1)

    seen, expected, every = t["d"] * human, foretold(t, np.exp(x[:, :-1] @ first["beta"]), human), foretold(t, np.exp(x @ r["beta"]), np.ones(len(x), dtype=bool))
    gain = -r["beta"][-1] * every[:, None] * off(x, every)                             # of the score, for a covariate larger by 1 in the row
    gain[:, -1] += t["d"] - every
    others = on_other_days(t)
    by_seen, by_expected = (gain[:, free] / (others(v) + ONE)[:, None] for v in (seen, expected))
    by_first = by_expected.T @ np.stack([others(v) for v in (expected[:, None] * off(x[:, :-1], expected)[:, known]).T], axis=1)

    def more(code: np.ndarray) -> np.ndarray:
        unit = code[cluster]
        outside = on_other_days(t, unit)
        add = [np.bincount(unit, seen * outside(a) - expected * outside(b)) for a, b in zip(by_seen.T, by_expected.T, strict=True)]
        return np.stack(add, axis=1) - np.stack([np.bincount(code, v) for v in first["influence"][:, known].T], axis=1) @ by_first.T

    return more


def fit(t: dict, lanes: str, roads: int = 1) -> dict:
    """The odds ratio of the reference vehicle against the human followers beside it from the rows counted(); lanes: see ESTIMATORS; roads: the
    number of stretches of road, the unit of a row being unit x roads + stretch (Comparison)."""
    return fit_parts(t, lanes, [np.ones(len(t["kind"]), dtype=bool)], roads)[0]


def fit_parts(t: dict, lanes: str, parts: list[np.ndarray], roads: int = 1) -> list[dict]:
    """The same with an odds ratio of its own in each of `parts` of the counted rows, from one model."""
    place, kerb = t["kind"] // (lfl.BANDS * KERB), t["kind"] // lfl.BANDS % KERB
    kinds = {"sdc": place == 0, "human_beside_sdc": place == 1, "human_elsewhere": place > 1}
    held = [{"events_in_those_strata": {k: int(t["k"][m & i].sum()) for k, m in kinds.items()}, "units_with_one": int(len(np.unique(t["unit"][i & (t["k"] > 0)] // roads)))} for i in parts]
    if t["n"].size == 0:
        return [{"log_odds_ratio": None, **h} for h in held]
    where = {"none": {}, "alike": {"": place >= 0}}.get(lanes, {"beside": place <= 1, "elsewhere": place > 1})
    of_lane = [(name, k) for name in where for k in range(KERB) if k != TWO]
    columns = [*(kinds["sdc"] & i for i in parts), *(where[name] & (kerb == k) for name, k in of_lane), *(place == p for p in range(2, PLACED) if (place == p).any()),
               *lfl.band_columns(t["kind"] % lfl.BANDS)]
    x = np.column_stack(columns).astype(float)
    r = clogit.fit(x, t["n"], t["d"], t["stratum"], t["unit"], each=roads > 1)
    if days := lanes == "other_days" and r["converged"]:
        x, first = np.column_stack([x, entered(t, np.exp(x @ r["beta"]))]), r
        r = clogit.fit(x, t["n"], t["d"], t["stratum"], t["unit"], each=roads > 1)
    if roads > 1:
        pairs = np.unique(t["unit"])                                                   # the clusters of the fit, in their order
        r = clogit.two_ways(r, pairs // roads, pairs % roads, through_other_days(t, x, first, r) if days and r["converged"] else None)
    odds = {name: {CLASSES[k]: coefficient(r, len(parts) + j) for j, (n, k) in enumerate(of_lane) if n == name} for name in where}
    more = {"lanes_to_the_kerb": odds.get("", odds)} if len(parts) == 1 and where else {}
    if more and days:                                          # the odds rise with this power of the ratio in entered(); gain: in the log likelihood
        more["other_days"] = {"power": round(float(r["beta"][-1]), 4), "gain": round(r["log_likelihood"] - first["log_likelihood"], 4)}
    return [{**coefficient(r, j), **h, **more} for j, h in enumerate(held)]


def coefficient(r: dict, j: int) -> dict:
    """like_for_like.coefficient(); after clogit.two_ways with its degrees of freedom `df`, and the interval by them."""
    c = lfl.coefficient(r, j)
    if "df" not in r or c["log_odds_ratio"] is None:
        return c
    df = float(r["df"][j])
    z = clogit.reach(0.95, df) * c["se"]
    return {**c, "ci95": [round(math.exp(c["log_odds_ratio"] + s * z), 4) for s in (-1, 1)], "df": df}
