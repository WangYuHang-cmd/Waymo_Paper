"""Stage 57: how the planned test on nuPlan was chosen, and how precise it will be. From the mini split, without the ego's outcomes.

    python scripts/s57_nuplan_design.py ROOT [--studies 400] [--jobs 3]          # results/external/nuplan_design.json; ROOT: the store of mini

The main comparison of deviation D4 sets the recording vehicle against the human-driven vehicles beside it. It is fair if these are in the same kind of
lane. On nuPlan they are not (womdcut.beside). Read are the rows of H1 on mini near the ego and outside junctions of the followers that drive with
it: for human followers with their cut-ins, for the ego WITHOUT: its outcomes are blanked while reading (blank()) and nothing here depends on them. Of
val + test only the link table is read: the hours, the vehicle and the date of each drive.

lanes          the number of lanes between the follower and the kerb, for the ego and for the human followers beside it, at the instants with both
odds_by_lane   among human followers alone: the odds of a cut-in by that number, with the place along the road and H1's bands as covariates; `alike` at
               every place, and `by_place`: apart for the followers beside the ego and for those farther along the road
without_an_effect_of_the_ego    what each of the ESTIMATORS of womdcut.beside gives if drivers cut in ahead of the ego as often as those odds say for a human
               follower in its lane and place, with the same gap and speed: the estimate from very many events (each row counts with its odds).
               single_lanes, single_lanes_attempts: the odds `by_place` times what the cut-ins, or attempts, of other days tell of every lane of the map
single_lanes   among human followers alone: how well the cut-ins of other days in the same lane of the map foretell those of a day (womdcut.beside.entered:
               the power of the ratio, and what it adds to the log likelihood), for completed cut-ins and for attempts; and the same with as many
               simulated cut-ins, if every lane of the map has odds of its own on top of those of its place: normal log odds with each standard deviation
               of TRIED. at_least_mini: the share of these simulations with a gain as large as mini's
studies        simulated studies of the size of val + test in Las Vegas: the instants of mini's drives, each as often as the hours ask and each time as a part
               of a drive of val + test, with cut-ins drawn by those odds (`by_place`) times the ego's true odds ratio. The days of a vehicle differ in the
               effect of the ego, if asked, the drives in how often anybody cuts in (FREQUENCY). CASES give every lane of the map, or every class of lane
               in every square of SQUARE_M, odds of its own, the same on all days: the studies pass the streets of mini again and again, as val and test do.
               Mean and spread of the estimates, their standard errors over the days of each vehicle and stretches of road (womdcut.clogit.two_ways) and
               degrees of freedom, how often the 95% interval holds the truth, and how often the plan's decision "difference" or "equivalent" comes out; of
               the planned estimator also with standard errors over the days of each vehicle alone, and with stretches of road of SMALL_M instead of
               womdcut.nuplan_h1.CELL_M. Cut-ins are as frequent as ahead of mini's human followers, or as rare as on WOMD.
rows_outside_the_main_stretch    for squares of either size: the share of the rows outside the stretch of road that holds most rows of their lane
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import beside, clogit, external, kerb, paths, store
from womdcut import like_for_like as lfl
from womdcut import nuplan_h1 as nh
from womdcut import record_loss as rl

_spec = importlib.util.spec_from_file_location("s62", Path(__file__).with_name("s62_nuplan_h1.py"))
s62 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s62)

FREQUENCY = 0.7                      # sd over drives of the log rate of cut-ins (assumed; the results hardly depend on it)
RARE = 0.6                           # WOMD's cut-ins per row of a human follower against mini's (development subset, instants with both)
TRIED = (0.0, 0.3, 0.6, 0.9, 1.2)    # sd of the log odds of single lanes, against mini's human followers
SINGLE = 0.9                         # the one that fits them
SQUARE_M, OF_SQUARES = 62.5, 0.75    # m and sd: classes of lane that differ by squares go together among mini's human followers as much as the cut-ins do


class Case(NamedTuple):
    ratio: float = 1.0               # the ego's odds ratio over all cut-ins
    of_a_lane: float = 0.0           # sd over the lanes of the map of the log odds of each
    of_a_square: float = 0.0         # sd over squares of SQUARE_M of the log odds of each class of lane
    over_days: float = 0.0           # sd over the days of a vehicle of the ego's log odds ratio
    frequent: float = 1.0            # how frequent cut-ins are against mini


CASES = {"lanes by their place alone": Case(), "lanes by their place alone, 1.33": Case(1.33),
         **{f"single lanes{f', {r}' if r != 1 else ''}": Case(r, SINGLE) for r in (1.0, 1.33, 0.75, 1.1, 1.2)},
         "single lanes with sd 0.6": Case(1.0, 0.6), "single lanes with sd 1.2": Case(1.0, 1.2),
         "classes of lane by squares": Case(of_a_square=OF_SQUARES), "classes of lane by squares, 1.33": Case(1.33, of_a_square=OF_SQUARES),
         "single lanes, sd 0.5 over days": Case(1.0, SINGLE, over_days=0.5), "single lanes, cut-ins as rare as on WOMD": Case(1.0, SINGLE, frequent=RARE),
         "single lanes, 1.33, cut-ins as rare as on WOMD": Case(1.33, SINGLE, frequent=RARE), "single lanes, 1.25": Case(1.25, SINGLE)}
SMALL_M = 250.0                      # m, the other size of the squares of the stretches of road
BY_DAY, SMALLER = f"{nh.PRIMARY}; standard errors over days alone", f"{nh.PRIMARY}; stretches of road of {SMALL_M:g} m"
OUTCOMES = {"y": 0, "touch": np.nan, "reach": np.nan, "need": np.nan, "line": np.nan, "inside": 0}
STUDIES = 400                        # of each case; with fewer nothing is written
OUT = paths.RESULTS / "external" / "nuplan_design.json"


def blank(p: nh.Part) -> nh.Part:
    """The part without any outcome of the ego: no cut-in, no attempt, no time of one."""
    ego = (p.alike["sdc"] == 1).to_numpy()
    alike = p.alike.assign(**{k: np.where(ego, v, p.alike[k]) for k, v in OUTCOMES.items() if k in p.alike})
    return p._replace(alike=alike, h1=p.h1.assign(y=np.where(ego, 0, p.h1["y"])))


def squares(root: Path) -> pd.Series:
    """(uid, step) -> the number of the square of SQUARE_M in which the ego is, with the quarter of the compass towards which it drives. The grid is moved by
    half a square against that of womdcut.nuplan_h1.stretch: what drivers like need not end where the units of the standard errors do."""
    found = {}
    for part in store.list_parts("nuplan_seg", root / "store"):
        for s in store.read_part("nuplan_seg", part, root / "store", with_map=False):
            ego = s.sdc_track_index
            found[int(s.uid)] = pd.DataFrame(np.column_stack([np.floor(s.global_xy(ego) / SQUARE_M + 0.5), np.rint(s.heading[ego] / (np.pi / 2)) % 4]).astype(np.int64))
    x = pd.concat(found)
    return pd.Series(pd.MultiIndex.from_frame(x).factorize()[0], index=x.index)


def read(root: Path) -> tuple[pd.DataFrame, dict]:
    """The rows of womdcut.beside at every instant, with the numbers of their drive (`unit`), stretch of road (`street`; `smaller`: with squares of
    SMALL_M), `square`, `lane` of the map and `day`, and the counts of human records for the weights."""
    links = pq.read_table(root / "links" / "nuplan_seg.parquet", columns=["uid", "drive", "city", "start_us"]).to_pandas()
    links = links.assign(date=nh.dates(links)).set_index("uid")
    rows, records = [], {}
    with s62.in_place_of_womd(root):
        count = kerb.from_store(store.read_index("nuplan_seg"), s62.keeps_left(links["city"]))
        for p in map(blank, nh.read_parts(s62.s46, set())):
            rl.collect(records, p.alike[((p.alike["sdc"] == 0) & (p.alike["junction"] == 0)).to_numpy()])
            rows.append(beside.near_rows(p.h1, p.alike, p.records, count, every_instant=True))
    d, road, smaller = pd.concat(rows, ignore_index=True), *(nh.stretches("nuplan_seg", root / "store", cell) for cell in (nh.CELL_M, SMALL_M))
    code, names = pd.factorize(d["uid"])
    of = links.loc[names]
    d = d.assign(now=code.astype(np.int64) * 10_000 + d["step"].to_numpy(), unit=pd.factorize(of["drive"])[0][code], street=pd.factorize(road.reindex(names))[0][code],
                 smaller=pd.factorize(smaller.reindex(names))[0][code], city=of["city"].to_numpy()[code], day=pd.MultiIndex.from_frame(of[["city", "date"]]).factorize()[0][code])
    d["lane"], d["square"] = pd.MultiIndex.from_frame(d[["city", "lane"]]).factorize()[0], squares(root).loc[pd.MultiIndex.from_frame(d[["uid", "step"]])].to_numpy()
    return d.sort_values("now", kind="stable").reset_index(drop=True), records


def human_odds(d: pd.DataFrame, records: dict, by_place: bool) -> tuple[dict, np.ndarray]:
    """The model of the cut-ins ahead of human followers (odds_by_lane), and the odds that it gives every row, the ego as if it were one beside
    itself. by_place: the lanes with odds of their own for the followers beside the ego."""
    h = d[(d["sdc"] == 0).to_numpy()]
    weight = rl.weights(h, *rl.curves(records))[0]
    t = beside.counted(h, (h["y"] == 1).to_numpy(), weight)
    names = [f"{where}{beside.CLASSES[k]}" for where in (("beside, ", "elsewhere, ") if by_place else ("",)) for k in (0, 1, 3)]

    def columns(kind: np.ndarray) -> np.ndarray:
        place, lane = kind // (lfl.BANDS * beside.KERB), kind // lfl.BANDS % beside.KERB
        where = (place <= 1, place > 1) if by_place else (place >= 0,)
        return np.column_stack([*(i & (lane == k) for i in where for k in (0, 1, 3)), *(place == p for p in range(2, beside.PLACED)), *lfl.band_columns(kind % lfl.BANDS)]).astype(float)

    r = clogit.fit(columns(t["kind"]), t["n"], t["d"], t["stratum"], t["unit"])
    place = np.where(d["sdc"] == 1, 1, lfl.places(d))
    kind = (place * beside.KERB + d["kerb"].to_numpy(np.int64)) * lfl.BANDS + d["band"].to_numpy(np.int64)
    out = {"cut_ins": int(t["k"].sum()), "drives": int(len(np.unique(t["unit"][t["k"] > 0]))),
           "against_two_lanes_to_the_kerb": {n: lfl.coefficient(r, j) for j, n in enumerate(names)}}
    return out, np.exp(columns(kind) @ r["beta"])


def estimate(d: pd.DataFrame, event: np.ndarray, weight: np.ndarray) -> dict[str, dict]:
    """beside.ESTIMATORS for the rows d with `event` (rows that hold one) and `weight`, and the planned one BY_DAY and with SMALLER stretches of road."""
    among = {"beside": lfl.followers(d, "beside_sdc"), "along_the_road": np.ones(len(d), dtype=bool)}

    def table(rows: str, road: str) -> tuple[dict, int]:
        """the rows counted, their unit being that of the day and the stretch of road together, and the number of stretches"""
        i, roads = among[rows], int(d[road].max()) + 1
        x = d.assign(unit=d["unit"].to_numpy(np.int64) * roads + d[road].to_numpy(np.int64))
        return beside.counted(x[i], event[i], weight[i]), roads

    tables = {rows: table(rows, "street") for rows in among}
    out = {name: beside.fit(tables[rows][0], lanes, tables[rows][1]) for name, (rows, lanes) in beside.ESTIMATORS.items()}
    rows, lanes = beside.ESTIMATORS[nh.PRIMARY]
    t, streets = tables[rows]
    smaller, roads = table(rows, "smaller")
    return {**out, BY_DAY: beside.fit({**t, "unit": t["unit"] // streets}, lanes), SMALLER: beside.fit(smaller, lanes, roads)}


def outside(d: pd.DataFrame, road: str) -> float:
    """The share of the rows outside the stretch of `road` that holds most rows of their lane."""
    n = d.groupby(["lane", road]).size()
    return round(1 - float(n.groupby("lane").max().sum() / n.sum()), 4)


def liked(d: pd.DataFrame, odds: np.ndarray, of: list[str], sd: float, rng: np.random.Generator) -> np.ndarray:
    """The odds of the rows, with odds of its own for every combination of the columns `of` (normal log odds), as many cut-ins as without."""
    if not sd:
        return odds
    code = d[of[0]].to_numpy() if len(of) == 1 else pd.MultiIndex.from_frame(d[of]).factorize()[0]
    new = odds * np.exp(rng.normal(0, sd, code.max() + 1))[code]
    return new * odds.sum() / new.sum()


def often(n: int, rng: np.random.Generator) -> np.ndarray:
    """How often anybody cuts in on each of n drives, 1 on average."""
    return np.exp(rng.normal(-FREQUENCY ** 2 / 2, FREQUENCY, n))


def single_lanes(d: pd.DataFrame, odds: np.ndarray, trials: int, rng: np.random.Generator) -> dict:
    """See the head of this file. odds: human_odds() of the rows."""
    human = (d["sdc"] == 0).to_numpy()
    h, odds, out = d[human], odds[human], {}

    def told(event: np.ndarray) -> dict:
        """what the other days add for the human followers with these cut-ins"""
        return beside.fit(beside.counted(h, event, np.ones(len(h))), "other_days")["other_days"]

    for name, event in (("completed", h["y"] == 1), ("attempts", np.isfinite(h["touch"]))):
        mini, out[name] = told(event.to_numpy()), {"cut_ins": int(event.sum())}
        for sd in TRIED:
            found = []
            for _ in range(trials):
                p = liked(h, odds, ["lane"], sd, rng) * often(int(d["unit"].max()) + 1, rng)[h["unit"]]
                found.append(told(rng.random(len(h)) < p * event.sum() / p.sum()))
            power, gain = (np.array([r[k] for r in found]) for k in ("power", "gain"))
            out[name][f"sd {sd}"] = {"power": round(float(power.mean()), 3), "gain": round(float(gain.mean()), 2), "at_least_mini": round(float((gain >= mini["gain"]).mean()), 3)}
        out[name]["mini"] = mini
    return out


def fleet(city: str = "las_vegas") -> pd.DataFrame:
    """The drives of val + test in a city: hours, and the numbers of the vehicle's day (`shift`) and of the date."""
    use = s62.segments(s62.ROOT)[0].query("city == @city")
    g = use.assign(shift=pd.factorize(nh.vehicle_days(use))[0], date=pd.factorize(nh.dates(use))[0]).groupby("drive")
    return g.agg(hours=("duration_s", lambda v: v.sum() / 3600), shift=("shift", "first"), date=("date", "first")).reset_index(drop=True)


def study(d: pd.DataFrame, start: np.ndarray, odds: np.ndarray, rate: float, times: float, drives: pd.DataFrame, case: Case, rng: np.random.Generator) -> pd.DataFrame:
    """One simulated study: mini's rows `times` over, each copy of a drive of mini as a part of one of the `drives` of val + test (fleet()), drawn by its
    hours. Returns the rows of the instants with a cut-in and which hold one; `unit` is the vehicle's day."""
    odds = liked(d, liked(d, odds, ["lane"], case.of_a_lane, rng), ["square", "kerb"], case.of_a_square, rng)
    sdc, unit, units, instant = (d["sdc"] == 1).to_numpy(), d["unit"].to_numpy(), int(d["unit"].max()) + 1, np.repeat(np.arange(len(start) - 1), np.diff(start))
    shift, date, rows = drives["shift"].to_numpy(), drives["date"].to_numpy(), []
    many, effect = often(len(drives), rng), rng.normal(-case.over_days ** 2 / 2, case.over_days, shift.max() + 1)[shift]       # the mean of the odds ratios is the case's
    for c in range(int(np.ceil(times))):
        use = rng.random(units) < times - c                                             # the last copy: a part of the drives
        part = rng.choice(len(drives), units, p=drives["hours"] / drives["hours"].sum())
        p = rate * case.frequent * odds * many[part][unit] * np.exp((math.log(case.ratio) + effect[part][unit]) * sdc) * use[unit]
        hit = np.flatnonzero(rng.random(len(d)) < np.minimum(p, 1.0))
        at = np.unique(instant[hit])
        if len(at) == 0:
            continue
        i = np.concatenate([np.arange(start[a], start[a + 1]) for a in at])
        rows.append(pd.DataFrame({"row": i, "event": np.isin(i, hit), "copy": c, "part": part[unit[i]]}))
    r = pd.concat(rows, ignore_index=True)
    x = d.iloc[r["row"]]
    return x.assign(now=x["now"].to_numpy() + r["copy"].to_numpy() * (int(d["now"].max()) + 1), unit=shift[r["part"]], day=date[r["part"]], event=r["event"].to_numpy())


def summary(found: list[dict], ratio: float) -> dict:
    """What the studies give for each estimator."""
    out = {}
    for name in (*beside.ESTIMATORS, BY_DAY, SMALLER):
        r = [f[name] for f in found if f[name]["log_odds_ratio"] is not None]
        b, se = (np.array([x[k] for x in r]) for k in ("log_odds_ratio", "se"))
        z95, z90 = (np.array([clogit.reach(level, x.get("df")) for x in r]) for level in (0.95, 0.90))
        low, high = np.exp(b - z90 * se), np.exp(b + z90 * se)
        different = np.abs(b / se) > z95
        out[name] = {"studies": len(r), "odds_ratio": round(float(np.exp(b.mean())), 3), "sd_of_the_log": round(float(b.std(ddof=1)), 4), "mean_se": round(float(se.mean()), 4),
                     **({"mean_df": round(float(np.mean([x["df"] for x in r])), 1)} if all("df" in x for x in r) else {}),
                     "interval_holds_the_truth": round(float((np.abs(b - math.log(ratio)) <= z95 * se).mean()), 3),
                     "difference_above_1": round(float((different & (b > 0)).mean()), 3), "difference_below_1": round(float((different & (b < 0)).mean()), 3),
                     "equivalent": round(float((~different & (low > nh.BOUNDS[0]) & (high < nh.BOUNDS[1])).mean()), 3),
                     "cut_ins": {k: round(float(np.mean([x["events_in_those_strata"][k] for x in r]))) for k in r[0]["events_in_those_strata"]}}
    return out


SHARED: dict = {}                    # for the worker processes: set before they are forked


def simulated(name: str) -> dict:
    """summary() of the studies of one of CASES."""
    case, rng, found = CASES[name], np.random.default_rng([20261223, list(CASES).index(name)]), []
    for _ in range(SHARED["studies"]):
        x = study(*SHARED["of"], case, rng)
        found.append(estimate(x, x["event"].to_numpy(), np.ones(len(x))))
    return summary(found, case.ratio)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--studies", type=int, default=STUDIES)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--cache", type=Path, default=None, help="a file for the rows, to try the simulation again (nothing of the ego's outcomes is in it)")
    a = ap.parse_args(argv)
    if a.cache and a.cache.exists():
        d, records = pd.read_pickle(a.cache)
    else:
        d, records = read(a.root)
        if a.cache:
            pd.to_pickle((d, records), a.cache)
    assert not (d.loc[d["sdc"] == 1, "y"] != 0).any() and not np.isfinite(d.loc[d["sdc"] == 1, "touch"]).any()
    both = beside.at_both(d[lfl.followers(d, "beside_sdc")])
    res = {"rows": len(d), "stretches_of_road": int(both["street"].nunique()),
           "rows_outside_the_main_stretch": {f"{cell:g} m": outside(d, road) for cell, road in ((nh.CELL_M, "street"), (SMALL_M, "smaller"))}, "instants_with_both": int(both["now"].nunique()), "by_city": both.groupby("city")["now"].nunique().to_dict(), "ego_rows": int((d["sdc"] == 1).sum()),
           "lanes": beside.lanes(both)}
    every, res["odds_by_lane"], res["without_an_effect_of_the_ego"] = np.ones(len(d), dtype=bool), {}, {}
    for name in ("alike", "by_place"):
        res["odds_by_lane"][name], odds = human_odds(d, records, name == "by_place")
        res["without_an_effect_of_the_ego"][name] = {k: r["odds_ratio"] for k, r in estimate(d, every, odds).items()}
    print(json.dumps(res, indent=1), flush=True)

    res["single_lanes"] = single_lanes(d, odds, a.studies, np.random.default_rng(20261223))
    print(json.dumps(res["single_lanes"], indent=1), flush=True)
    for name, k, event in (("completed", "single_lanes", d["y"] == 1), ("attempts", "single_lanes_attempts", np.isfinite(d["touch"]))):
        kind = np.where(d["sdc"] == 1, 0, beside.KINDS - 1)                             # a code of the ego and one of a human follower
        told = beside.entered({"kind": kind, "stratum": d["now"].to_numpy(), "n": every, "d": event.to_numpy(float), "lane": d["lane"].to_numpy(), "day": d["day"].to_numpy()}, odds)
        res["without_an_effect_of_the_ego"][k] = {e: r["odds_ratio"] for e, r in estimate(d, every, odds * np.exp(res["single_lanes"][name]["mini"]["power"] * told)).items()}
        print(k, res["without_an_effect_of_the_ego"][k], flush=True)

    human, drives = (d["sdc"] == 0).to_numpy(), fleet()
    rate, start = float(d["y"][human].sum() / odds[human].sum()), np.append(np.flatnonzero(np.diff(d["now"], prepend=-1)), len(d))
    hours = float(pq.read_table(a.root / "links" / "nuplan_seg.parquet", columns=["city", "duration_s"]).to_pandas().query("city == 'las_vegas'")["duration_s"].sum() / 3600)
    res["size"] = {"hours": round(float(drives["hours"].sum()), 2), "hours_of_mini": round(hours, 2), "drives": len(drives), "days_of_a_vehicle": int(drives["shift"].nunique()),
                   "dates": int(drives["date"].nunique())}
    res["studies"] = {}
    SHARED.update(studies=a.studies, of=(d, start, odds, rate, res["size"]["hours"] / hours, drives))
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("fork")) as pool:
        for name, r in zip(CASES, pool.map(simulated, CASES), strict=True):
            res["studies"][name] = r
            print(name, "|", json.dumps(r), flush=True)
    if a.studies >= STUDIES:
        with open(OUT, "w") as fh:
            json.dump(external.stamp({"note": "nuPlan mini, without the ego's outcomes", **res}), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
