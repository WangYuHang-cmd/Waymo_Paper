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
HELD        each of them also with what the follower does at that instant held constant. `speeds`: the cutter's own, and the follower's less the cutter's with one
            slope where the follower is faster and one where it is slower. `speeds_and_room`: also the room from the follower to the vehicle ahead of it, by the
            distance, by its log, and by whether there is none on record within FAR. A driver who passes a slower vehicle and moves in ahead of it does
            so whoever drives there, and H1's bands hold the gap and the cutter's speed only; and a vehicle that wants to drive slower has more room
            ahead of it, into which drivers move. In simulated traffic in which nobody knows the reference vehicle the speeds alone leave most of what
            such a wish does to its odds ratio, and the speeds with the room take it out (scripts/s66_slower_simulation.py). How the reference vehicle
            is driven is a part of it, so the estimate without them is not wrong for leaving them out: the two answer different questions.
OUTCOMES    those of like_for_like, e.g. `completed` and `attempts`.

    acc = {}
    for each part of whole scenarios:   collect(acc, rows, x, records, count)
    c = Comparison(acc, cluster, stretch, days)     standard errors over the units `cluster` (e.g. days) and, if given, over stretches of road as well
        .odds(estimator, outcome)               the odds ratio, the odds of the CLASSES against two lanes to the kerb, and the cut-ins behind it
        .at_equal_speeds(estimator, outcome)    the odds ratio with the speeds held, and by how much it differs from the one without; with room=True the
                                                room ahead of the follower as well
        .by_band(estimator, outcome)            the odds ratio in each band of the cutter's speed, and in each band of the lag gap
        .without_one_unit(estimator, outcome)   the smallest and the largest when one unit of `cluster` is left out, or one stretch of road
        .lanes()                                how the reference vehicle and those beside it are spread over the CLASSES
        .how_it_drives()                        speed, gap and headway of the reference vehicle against those beside it
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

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
FASTER, FINE = 10.0, 0.5                 # m/s: the follower's speed less the cutter's counts as at most this, either way, and in steps of FINE
FASTEST = 35.0                           # m/s: the cutter's speed counts as at most this, and in steps of 1 m/s
PACE = ("follower_faster", "follower_slower", "cutter")                              # the columns of the speeds: the difference above 0 and below 0, the cutter's speed
ROOM = ("room", "room_log", "room_free")                                             # of the room ahead of the follower, in steps of 1 m: each 10 m of it, its log, none ahead
HELD = {"": (), "speeds": PACE, "speeds_and_room": (*PACE, *ROOM)}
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
    length = ar.tracked(rows, records, "follower")["length"].to_numpy(float)
    gap, speed = room_ahead(rows, records), rows["v_f"].to_numpy(float)
    more = {"follower": rows["follower_id"].to_numpy(), "length": length, "speed": speed, "gap": gap, "headway": (gap / np.maximum(speed, SLOW)).clip(max=LONG),
            "lane": rows["lane_b"].to_numpy(np.int64), "lanes": lanes, "kerb": np.minimum(lanes, KERB - 1)}
    return d[KEPT].assign(**more)[lanes >= 0].reset_index(drop=True)


def room_ahead(rows: pd.DataFrame, records: pd.DataFrame) -> np.ndarray:
    """m from the follower of each opportunity row to the vehicle ahead of it in its lane, at most FAR: the cutter's gaps to both and its own length."""
    length = ar.tracked(rows, records, "cutter")["length"].to_numpy(float)
    return np.where(rows["has_lead"].to_numpy() == 1, (rows["lag_gap"] + rows["lead_gap"]).to_numpy(float) + length, FAR).clip(max=FAR)


def driven(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """The columns PACE and ROOM of rows with the `speed` of the follower and the `gap` ahead of it, and the speed of the cutter, v_c."""
    faster = np.rint((x["speed"] - x["v_c"]).to_numpy(float).clip(-FASTER, FASTER) / FINE) * FINE
    cutter, room = np.rint(x["v_c"].to_numpy(float)).clip(0.0, FASTEST), np.rint(x["gap"].to_numpy(float).clip(max=FAR))
    return dict(zip(HELD["speeds_and_room"], (faster.clip(min=0.0), faster.clip(max=0.0), cutter, room / 10, np.log(np.maximum(room, 1.0)), (room >= FAR).astype(float)), strict=True))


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

    def counted(self, estimator: str, outcome: str, among: np.ndarray | None = None, band: np.ndarray | None = None, held: str = "") -> dict:
        """counted() for the rows of an estimator, or those `among` them; band: other bands than H1's own for the rows; held: of HELD, counted by it as well."""
        event, weight, risk = self.outcomes[outcome]
        i = risk & self.beside if ESTIMATORS[estimator][0] == "beside" else risk.copy()
        if among is not None:
            i &= among
        x = self.rows if band is None else self.rows.assign(band=band)
        return counted(x[i], event[i], weight[i], ESTIMATORS[estimator][1], held)

    def odds(self, estimator: str, outcome: str = "completed", among: np.ndarray | None = None, band: np.ndarray | None = None) -> dict:
        return fit(self.counted(estimator, outcome, among, band), ESTIMATORS[estimator][1], self.roads)

    def at_equal_speeds(self, estimator: str, outcome: str = "completed", room: bool = False) -> dict:
        """The odds ratio with the speeds HELD, or these and the room, with their slopes, and by how much its log is above the one without: the difference of two
        estimates from the same rows, with the standard errors of the one-step jackknife (clogit.moves) over the units of `cluster` and over the
        stretches of road; `se` is the larger one."""
        what = "speeds_and_room" if room else "speeds"
        t, lanes = self.counted(estimator, outcome, held=what), ESTIMATORS[estimator][1]
        both, out = [{k: v for k, v in t.items() if k not in HELD[what]}, t], fit(t, lanes, self.roads)
        without = fit(both[0], lanes, self.roads)["log_odds_ratio"]
        if without is None or out["log_odds_ratio"] is None:
            return {**out, "above_the_one_without": None}
        pairs, whole = np.unique(t["unit"]), [np.ones(len(t["kind"]), dtype=bool)]
        models = [solve(of, lanes, whole) for of in both]
        se = {}
        for name, unit in (("cluster", pairs // self.roads), *([("stretches", pairs % self.roads)] if self.roads > 1 else [])):
            off = np.subtract(*(clogit.moves(m.fit["score"], m.fit["information"], unit, m.through)[0][:, 0] for m in models))
            se[name] = float(np.sqrt((len(off) - 1) / len(off) * np.square(off).sum()))
        return {**out, "above_the_one_without": {"log": out["log_odds_ratio"] - without, "se": max(se.values()), "se_over": se}}

    def by_band(self, estimator: str, outcome: str = "completed") -> dict:
        t, out = self.counted(estimator, outcome), {}
        band = t["kind"] % lfl.BANDS
        for what, names, of in (("cutter_speed", SPEEDS, band % lfl.SPEEDS), ("lag_gap", GAPS, band // lfl.SPEEDS)):
            out[what] = dict(zip(names, fit_parts(t, ESTIMATORS[estimator][1], [of == j for j in range(len(names))], self.roads), strict=True))
        return out

    def without_one_unit(self, estimator: str, outcome: str = "completed", stretch: bool = False) -> dict:
        """The smallest and the largest estimate with one unit left out, or one stretch of road, and the standard error over these units by such refits,
        in which the covariate of other days is made anew too: a check on `se_over_days` and `se_over_stretches`."""
        t = self.counted(estimator, outcome)
        whole, unit = fit(t, ESTIMATORS[estimator][1], self.roads)["log_odds_ratio"], t["unit"] % self.roads if stretch else t["unit"] // self.roads
        units = np.unique(unit[t["k"] > 0])
        found = [r for u in units if (r := fit({k: v[unit != u] for k, v in t.items()}, ESTIMATORS[estimator][1], self.roads))["log_odds_ratio"] is not None]
        found.sort(key=lambda r: r["log_odds_ratio"])
        ends = {name: {k: found[i][k] for k in ("log_odds_ratio", "se", "odds_ratio", "ci95")} if found else None for name, i in (("smallest", 0), ("largest", -1))}
        off = np.array([r["log_odds_ratio"] for r in found]) - (np.nan if whole is None else whole)
        se = float(np.sqrt((len(off) - 1) / len(off) * np.square(off).sum())) if len(off) == len(units) > 1 and whole is not None else None
        return {"units": len(units), "without_an_estimate": len(units) - len(found), "se_by_refits": se, **ends}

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


def counted(x: pd.DataFrame, event: np.ndarray, weight: np.ndarray, lanes: str = "other_days", held: str = "") -> dict:
    """The rows x (with `now` and `unit`) counted by instant, place along the road, class of the lane and bands (like_for_like.table), and for `other_days`
    (see ESTIMATORS) also by `lane` and `day`; with `held` also by the columns HELD[held], which fit() then holds constant."""
    what = lfl.places(x) * KERB + (0 if lanes == "none" else x["kerb"].to_numpy(np.int64))
    by = {k: x[k].to_numpy(np.int64) if lanes == "other_days" else np.zeros(len(x), dtype=np.int64) for k in ("lane", "day")}
    if held:
        by |= {k: v for k, v in driven(x).items() if k in HELD[held]}
    # one number for each combination that occurs, in their order: no more than there are rows, so that the codes fit into 64 bits
    number = pd.DataFrame(by).groupby(list(by), dropna=False).ngroup().to_numpy(np.int64)
    first = np.unique(number, return_index=True)[1]
    t = lfl.table(x["now"].to_numpy(np.int64), number * KINDS + what * lfl.BANDS + x["band"].to_numpy(np.int64), what, event, weight, x["unit"].to_numpy(np.int64))
    row = first[t["kind"] // KINDS]
    return {**t, "kind": t["kind"] % KINDS, **{k: v[row] for k, v in by.items()}}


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


class Model(NamedTuple):
    fit: dict                                                # of clogit, with the score and the information of each unit
    of_lane: list[tuple[str, int]]                           # its columns after those of the reference vehicle: (where, class), then
    held: list[str]                                          # the columns of HELD
    through: Callable[[np.ndarray], np.ndarray] | None       # through_other_days(), for the estimators with that covariate
    gain: float | None                                       # and what it adds to the log likelihood


def solve(t: dict, lanes: str, parts: list[np.ndarray]) -> Model:
    """The model of the rows counted() with an odds ratio of the reference vehicle in each of `parts` of them, its first columns; lanes: see ESTIMATORS."""
    place, kerb, where = t["kind"] // (lfl.BANDS * KERB), t["kind"] // lfl.BANDS % KERB, lane_places(t, lanes)
    of_lane, held = [(name, k) for name in where for k in range(KERB) if k != TWO], [k for k in HELD["speeds_and_room"] if k in t]
    columns = [*((place == 0) & i for i in parts), *(where[name] & (kerb == k) for name, k in of_lane), *(t[k] for k in held),
               *(place == p for p in range(2, PLACED) if (place == p).any()), *lfl.band_columns(t["kind"] % lfl.BANDS)]
    x = np.column_stack(columns).astype(float)
    r = clogit.fit(x, t["n"], t["d"], t["stratum"], t["unit"], each=True)
    if lanes != "other_days" or not r["converged"]:
        return Model(r, of_lane, held, None, None)
    x, first = np.column_stack([x, entered(t, np.exp(x @ r["beta"]))]), r
    r = clogit.fit(x, t["n"], t["d"], t["stratum"], t["unit"], each=True)
    return Model(r, of_lane, held, through_other_days(t, x, first, r) if r["converged"] else None, r["log_likelihood"] - first["log_likelihood"])


def lane_places(t: dict, lanes: str) -> dict[str, np.ndarray]:
    """The rows counted() among which the CLASSES of lane have odds of their own."""
    place = t["kind"] // (lfl.BANDS * KERB)
    return {"none": {}, "alike": {"": place >= 0}}.get(lanes, {"beside": place <= 1, "elsewhere": place > 1})


def fit(t: dict, lanes: str, roads: int = 1) -> dict:
    """The odds ratio of the reference vehicle against the human followers beside it from the rows counted(); lanes: see ESTIMATORS; roads: the
    number of stretches of road, the unit of a row being unit x roads + stretch (Comparison)."""
    return fit_parts(t, lanes, [np.ones(len(t["kind"]), dtype=bool)], roads)[0]


def fit_parts(t: dict, lanes: str, parts: list[np.ndarray], roads: int = 1) -> list[dict]:
    """The same with an odds ratio of its own in each of `parts` of the counted rows, from one model."""
    place = t["kind"] // (lfl.BANDS * KERB)
    kinds = {"sdc": place == 0, "human_beside_sdc": place == 1, "human_elsewhere": place > 1}
    held = [{"events_in_those_strata": {k: int(t["k"][m & i].sum()) for k, m in kinds.items()}, "units_with_one": int(len(np.unique(t["unit"][i & (t["k"] > 0)] // roads)))} for i in parts]
    if t["n"].size == 0:
        return [{"log_odds_ratio": None, **h} for h in held]
    m = solve(t, lanes, parts)
    r = m.fit
    if roads > 1:
        pairs = np.unique(t["unit"])                                                   # the clusters of the fit, in their order
        r = clogit.two_ways(r, pairs // roads, pairs % roads, m.through)
    odds = {name: {CLASSES[k]: coefficient(r, len(parts) + j) for j, (n, k) in enumerate(m.of_lane) if n == name} for name in lane_places(t, lanes)}
    more = {"lanes_to_the_kerb": odds.get("", odds)} if len(parts) == 1 and odds else {}
    if more and m.gain is not None:                            # the odds rise with this power of the ratio in entered(); gain: in the log likelihood
        more["other_days"] = {"power": round(float(r["beta"][-1]), 4), "gain": round(m.gain, 4)}
    if m.held and len(parts) == 1:                             # what one m/s more does to the odds, and 10 m more room ahead of the follower
        more["held"] = {k: coefficient(r, len(parts) + len(m.of_lane) + j) for j, k in enumerate(m.held)}
    return [{**coefficient(r, j), **h, **more} for j, h in enumerate(held)]


def coefficient(r: dict, j: int) -> dict:
    """like_for_like.coefficient(); after clogit.two_ways with its degrees of freedom `df`, the interval by them, and the standard errors over either kind
    of unit alone."""
    c = lfl.coefficient(r, j)
    if "df" not in r or c["log_odds_ratio"] is None:
        return c
    z = clogit.reach(0.95, r["df"]) * c["se"]
    return {**c, "ci95": [round(math.exp(c["log_odds_ratio"] + s * z), 4) for s in (-1, 1)], "df": r["df"],
            **{f"se_over_{what}": float(v) for what, v in zip(("days", "stretches"), r["either"][:, j], strict=True)}}
