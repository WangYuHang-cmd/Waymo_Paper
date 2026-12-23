"""Stage 57: how the planned test on nuPlan was chosen, and how precise it will be. From the mini split, without the ego's outcomes.

    python scripts/s57_nuplan_design.py ROOT [--studies 300]          # results/external/nuplan_design.json; ROOT: the store of mini

The main comparison of deviation D4 sets the recording vehicle against the human-driven vehicles beside it. It is fair if these are in the same kind of
lane. On nuPlan they are not (womdcut.beside). Read are the rows of H1 on mini near the ego and outside junctions of the followers that drive with
it: for human followers with their cut-ins, for the ego WITHOUT: its outcomes are blanked while reading (blank()) and nothing here depends on them.

lanes          the number of lanes between the follower and the kerb, for the ego and for the human followers beside it, at the instants with both
odds_by_lane   among human followers alone: the odds of a cut-in by that number, with the place along the road and H1's bands as covariates; `alike` at
               every place, and `by_place`: apart for the followers beside the ego and for those farther along the road
without_an_effect_of_the_ego    what each of the ESTIMATORS of womdcut.beside gives if drivers cut in ahead of the ego as often as those odds say for a human
               follower in its lane and place, with the same gap and speed: the estimate from very many events (each row counts with its odds)
studies        simulated studies of the size of val + test, and with two more archives of Las Vegas: the instants of mini's drives, each as often as the
               hours ask, with cut-ins drawn by those odds (`by_place`) times the ego's true odds ratio; drives differ in how often anybody cuts in
               (FREQUENCY) and, if asked, in the effect of the ego. CASES may also give every stretch of road lanes that drivers like more or less than
               its lanes to the kerb say, the same for all drives that pass it: the copies of mini's drives pass the streets of mini again, the worst case
               for val and test. Mean and spread of the estimates, their standard errors over drives and stretches of road (womdcut.clogit.two_ways), how
               often the 95% interval holds the truth, and how often the plan's decision "difference" or "equivalent" comes out; of the planned
               estimator also with standard errors over drives alone. Cut-ins are as frequent as ahead of mini's human followers, or as rare as on WOMD.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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

# hours recorded in Las Vegas, where nearly all of the rows are, and for one study of how many this size is simulated
SIZES = {"val_and_test": (117.526, 1), "and_two_archives_of_train": (117.526 + 210.9, 3)}
FREQUENCY = 0.7                      # sd over drives of the log rate of cut-ins
RARE = 0.6                           # WOMD's cut-ins per row of a human follower against mini's (development subset, instants with both)


class Case(NamedTuple):
    ratio: float = 1.0               # the ego's odds ratio
    over_drives: float = 0.0         # its sd over drives (log)
    frequent: float = 1.0            # how frequent cut-ins are against mini
    of_a_street: float = 0.0         # sd over stretches of road of the log odds of each class of lane


CASES = {"none": Case(), "1.33": Case(1.33), "0.75": Case(0.75), "none, sd 0.5 over drives": Case(over_drives=0.5),
         "none, cut-ins as rare as on WOMD": Case(frequent=RARE), "1.33, cut-ins as rare as on WOMD": Case(1.33, frequent=RARE),
         "none, lanes with sd 0.3 over streets": Case(of_a_street=0.3), "none, lanes with sd 0.45 over streets": Case(of_a_street=0.45),
         "1.33, lanes with sd 0.45 over streets": Case(1.33, of_a_street=0.45)}
OF_THE_LARGER = ("none", "1.33", "none, lanes with sd 0.45 over streets")           # the CASES that are simulated with two more archives as well
BY_DRIVE = f"{nh.PRIMARY}; standard errors over drives alone"
OUTCOMES = {"y": 0, "touch": np.nan, "reach": np.nan, "need": np.nan, "line": np.nan, "inside": 0}
STUDIES = 300                        # of each case, a third of it for the larger size; with fewer nothing is written
OUT = paths.RESULTS / "external" / "nuplan_design.json"


def blank(p: nh.Part) -> nh.Part:
    """The part without any outcome of the ego: no cut-in, no attempt, no time of one."""
    ego = (p.alike["sdc"] == 1).to_numpy()
    alike = p.alike.assign(**{k: np.where(ego, v, p.alike[k]) for k, v in OUTCOMES.items() if k in p.alike})
    return p._replace(alike=alike, h1=p.h1.assign(y=np.where(ego, 0, p.h1["y"])))


def read(root: Path) -> tuple[pd.DataFrame, dict]:
    """The rows of womdcut.beside at every instant, with the numbers of their drive (`unit`) and stretch of road (`street`), and the counts of human
    records for the weights."""
    links = pq.read_table(root / "links" / "nuplan_seg.parquet", columns=["uid", "drive", "city"]).to_pandas().set_index("uid")
    rows, records = [], {}
    with s62.in_place_of_womd(root):
        count = kerb.from_store(store.read_index("nuplan_seg"), s62.keeps_left(links["city"]))
        for p in map(blank, nh.read_parts(s62.s46, set())):
            rl.collect(records, p.alike[((p.alike["sdc"] == 0) & (p.alike["junction"] == 0)).to_numpy()])
            rows.append(beside.near_rows(p.h1, p.alike, p.records, count, every_instant=True))
    d, road = pd.concat(rows, ignore_index=True), nh.stretches("nuplan_seg", root / "store")
    code, names = pd.factorize(d["uid"])
    d = d.assign(now=code.astype(np.int64) * 10_000 + d["step"].to_numpy(), unit=pd.factorize(links["drive"].reindex(names))[0][code],
                 street=pd.factorize(road.reindex(names))[0][code], city=links["city"].reindex(d["uid"]).to_numpy())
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
    """beside.ESTIMATORS for the rows d with `event` (rows that hold one) and `weight`, and the planned one BY_DRIVE."""
    own, every, streets = lfl.followers(d, "beside_sdc"), np.ones(len(d), dtype=bool), int(d["street"].max()) + 1
    d = d.assign(unit=d["unit"].to_numpy(np.int64) * streets + d["street"].to_numpy(np.int64))
    tables = {rows: beside.counted(d[i], event[i], weight[i]) for rows, i in (("beside", own), ("along_the_road", every))}
    out = {name: beside.fit(tables[rows], lanes, streets) for name, (rows, lanes) in beside.ESTIMATORS.items()}
    rows, lanes = beside.ESTIMATORS[nh.PRIMARY]
    return {**out, BY_DRIVE: beside.fit({**tables[rows], "unit": tables[rows]["unit"] // streets}, lanes)}


def study(d: pd.DataFrame, start: np.ndarray, odds: np.ndarray, rate: float, times: float, case: Case, rng: np.random.Generator) -> pd.DataFrame:
    """One simulated study: mini's rows `times` over, each copy with drives of its own on the same streets. Returns the rows of the instants with a cut-in and
    which hold one."""
    ratio, spread, frequent, of_a_street = case
    if of_a_street:
        liked = np.exp(rng.normal(0, of_a_street, (int(d["street"].max()) + 1, beside.KERB)))[d["street"].to_numpy(), d["kerb"].to_numpy()]
        odds = odds * liked * odds.sum() / (odds * liked).sum()                         # as many cut-ins as without
    sdc, unit, units, instant = (d["sdc"] == 1).to_numpy(), d["unit"].to_numpy(), int(d["unit"].max()) + 1, np.repeat(np.arange(len(start) - 1), np.diff(start))
    rows, copies = [], int(np.ceil(times))
    for c in range(copies):
        share = min(1.0, times - c)                                                     # the last copy: a part of the drives
        use = rng.random(units) < share
        often, effect = np.exp(rng.normal(-FREQUENCY ** 2 / 2, FREQUENCY, units)), rng.normal(0, spread, units) if spread else np.zeros(units)
        p = rate * frequent * odds * often[unit] * np.exp((math.log(ratio) + effect[unit]) * sdc) * use[unit]
        hit = np.flatnonzero(rng.random(len(d)) < np.minimum(p, 1.0))
        at = np.unique(instant[hit])
        if len(at) == 0:
            continue
        i = np.concatenate([np.arange(start[a], start[a + 1]) for a in at])
        rows.append((i, np.isin(i, hit), c))
    i = np.concatenate([r[0] for r in rows])
    copy = np.concatenate([np.full(len(r[0]), r[2]) for r in rows])
    x = d.iloc[i]
    return x.assign(now=x["now"].to_numpy() + copy * (int(d["now"].max()) + 1), unit=x["unit"].to_numpy() + copy * units, event=np.concatenate([r[1] for r in rows]))


def summary(found: list[dict], ratio: float) -> dict:
    """What the studies give for each estimator."""
    out = {}
    for name in (*beside.ESTIMATORS, BY_DRIVE):
        r = [f[name] for f in found if f[name]["log_odds_ratio"] is not None]
        b, se = (np.array([x[k] for x in r]) for k in ("log_odds_ratio", "se"))
        low, high = np.exp(b - nh.Z90 * se), np.exp(b + nh.Z90 * se)
        different = np.abs(b / se) > nh.Z95
        out[name] = {"studies": len(r), "odds_ratio": round(float(np.exp(b.mean())), 3), "sd_of_the_log": round(float(b.std(ddof=1)), 4), "mean_se": round(float(se.mean()), 4),
                     "interval_holds_the_truth": round(float((np.abs(b - math.log(ratio)) <= nh.Z95 * se).mean()), 3),
                     "difference_above_1": round(float((different & (b > 0)).mean()), 3), "difference_below_1": round(float((different & (b < 0)).mean()), 3),
                     "equivalent": round(float((~different & (low > nh.BOUNDS[0]) & (high < nh.BOUNDS[1])).mean()), 3),
                     "cut_ins": {k: round(float(np.mean([x["events_in_those_strata"][k] for x in r]))) for k in r[0]["events_in_those_strata"]}}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--studies", type=int, default=STUDIES)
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
    res = {"rows": len(d), "stretches_of_road": int(both["street"].nunique()), "instants_with_both": int(both["now"].nunique()), "by_city": both.groupby("city")["now"].nunique().to_dict(), "ego_rows": int((d["sdc"] == 1).sum()),
           "lanes": beside.lanes(both)}
    every, res["odds_by_lane"], res["without_an_effect_of_the_ego"] = np.ones(len(d), dtype=bool), {}, {}
    for name in ("alike", "by_place"):
        res["odds_by_lane"][name], odds = human_odds(d, records, name == "by_place")
        res["without_an_effect_of_the_ego"][name] = {k: r["odds_ratio"] for k, r in estimate(d, every, odds).items()}
    print(json.dumps(res, indent=1), flush=True)

    human = (d["sdc"] == 0).to_numpy()
    rate, start = float(d["y"][human].sum() / odds[human].sum()), np.append(np.flatnonzero(np.diff(d["now"], prepend=-1)), len(d))
    hours = float(pq.read_table(a.root / "links" / "nuplan_seg.parquet", columns=["city", "duration_s"]).to_pandas().query("city == 'las_vegas'")["duration_s"].sum() / 3600)
    rng, res["studies"] = np.random.default_rng(20261223), {}
    for size, (h, one_in) in SIZES.items():
        for name, case in CASES.items():
            if one_in > 1 and name not in OF_THE_LARGER:
                continue
            found = []
            for _ in range(max(a.studies // one_in, 2)):
                x = study(d, start, odds, rate, h / hours, case, rng)
                found.append(estimate(x, x["event"].to_numpy(), np.ones(len(x))))
            res["studies"].setdefault(size, {})[name] = summary(found, case[0])
            print(size, "|", name, "|", json.dumps(res["studies"][size][name]), flush=True)
    if a.studies >= STUDIES:
        with open(OUT, "w") as fh:
            json.dump(external.stamp({"note": "nuPlan mini, without the ego's outcomes", **res}), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
