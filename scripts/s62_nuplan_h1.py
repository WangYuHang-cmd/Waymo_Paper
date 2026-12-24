"""Stage 62: H1 and its companions on nuPlan, where a human drives the sensor vehicle (prereg/EXTERNAL_PLAN.md, section 3).

    WOMD_EXTERNAL=final python scripts/s62_nuplan_h1.py      # once, after the external plan is frozen: nuPlan val + test
    python scripts/s62_nuplan_h1.py                          # dry run: the same code on the WOMD development subset, whose
                                                             # H1-H5 and D4 blocks it must reproduce (results/dev/)
    python scripts/s62_nuplan_h1.py --blind ROOT             # dry run on another nuPlan store (mini) with scrambled labels:
                                                             # the ego's rows are dropped, random followers take its place
    python scripts/s62_nuplan_h1.py --check                  # reads the parts of val + test with scrambled labels, estimates nothing, prints how many

Rows, strata and estimators of H1 by the code of s45, s46, s50 and womdcut.like_for_like; the ego of nuPlan in the place of the
SDC. The logs that the mini split also contains are left out. Standard errors: over the days of each vehicle and stretches of road at once
(womdcut.nuplan_h1.vehicle_days, stretches) for the first question in all its versions and for H2 to H5; over the days of each vehicle for `lane`,
`registered`, `like_for_like` and `responses_near_the_ego`.
  first_question   the ego against the human followers beside it, at the same instant and outside junctions, with the lane of each held constant: how many
                 lanes lie between it and the kerb, and how often drivers entered it on other days (womdcut.beside, the estimator
                 womdcut.nuplan_h1.PRIMARY): N1, the odds ratio is 1, by the rule of deviation D4; its ratio to WOMD's as an estimate; the reading that
                 the plan attaches to it
  second_question  H2 to H4, Holm over the three, each with its reading and its difference from WOMD's; H3 with the ego's values as they would have come
                 out, had its track been as rough as those of the human followers (womdcut.seen_twice), and beside it by the ego's own track
Secondary, without a correction for multiple tests:
  attempts_by_the_same_rule   attempts in place of completed cut-ins in the first question
  estimators     the first question by every estimator of womdcut.beside, among them D4's main comparison, which does not hold the lane constant
  taken_apart    the first question by the cutter's speed and by the lag gap, with the speeds of follower and cutter held constant, and with these and the
                 room ahead of the follower, with followers of a car's length, without one day of a vehicle and without one stretch of road at a
                 time, with errors over the drives, those of recording cars that met taken as one, and without the segments in which they did, with
                 the boxes of the others LATE_S late; the lanes, and how the ego drives beside the others
  by_city        the first question within each city, with the weights of all
  lane           womdcut.lane_match (deviation D5): the lane of the ego against that of the vehicles beside it, told by human followers
                 farther along the road, and what is left for the ego beyond its lane; each with its ratio to WOMD's where that exists
  registered     H1 as registered for WOMD, and its ratio to WOMD's
  like_for_like  all of womdcut.like_for_like, every odds ratio with its ratio to WOMD's
  attempts       how the attempts of deviation D4 end, by kind of follower
  rows           exposure, rates and balance of the rows of H1
  responses      H2-H5 with the models of s50, their difference from WOMD's, and the same against the pairs of human-driven
                 vehicles near the ego (s48.near_sdc)
An odds ratio from fewer than LEAST cut-ins ahead of either kind of follower is marked `few`; the paper gives its numbers of cut-ins only.
Reads the tables of s20, s22, s25 and s58. Writes results/external/nuplan_h1.json once (dry runs: results/external/dev/), aggregates only.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import patsy
import pyarrow.parquet as pq

from womdcut import beside, drives, external, kerb, lane_match, paths, seen_twice, store
from womdcut import like_for_like as lfl
from womdcut import nuplan_h1 as nh
from womdcut.beside import ESTIMATORS
from womdcut.clogit import reach

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parent / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s43, s44, s46, s48 = s50.s43, s50.s44, s50.s46, s50.s48

ROOT = paths.FAST / "external" / "nuplan_valtest"         # store/, links/ (s60 --root) and derived/ (s20, s22 with WOMD_FAST_ROOT)
IN_MINI = paths.CODE / "prereg" / "nuplan_logs_in_mini.json"
MET = paths.CODE / "prereg" / "nuplan_cars_that_met.json"               # qc/nuplan_cars_that_met.py
SEEN_TWICE = ROOT / "derived" / "v1" / "cars_seen_twice.parquet"        # s58
WOMD, WOMD_DEV = paths.RESULTS / "confirm", paths.RESULTS / "dev"       # results the final run and the dry runs are set beside
WOMD_ALSO = paths.RESULTS / "validation" / "cutin_checks.V2.json"       # WOMD's other sample (deviation V2), for the mean of both
LEAST = 15                                                             # cut-ins ahead of either kind of follower for an estimate that is shown
LATE_S = 0.03                                                          # s, how late nuPlan's boxes are (s58: 0.027 for cars that went the same way, 0.037 for others)
WOMD_FILES = {"hypotheses": ("confirmatory.json",), "checks": ("cutin_checks.D4.json", "cutin_checks.json"),
              "headway": ("headway_recovery.D4.json", "headway_recovery.json"),
              "lane": ("lane_match.D5.json", "lane_match.json")}     # the first that exists is read; `lane` only if there is one
ANSWERS = ("completed", "attempts")                                     # outcomes of the first question; the first one decides
RESPONSES = {"H2": ("follower_is_sdc", "response"), "H3": ("follower_is_sdc", "f_min_after"),
             "H4": ("follower_is_sdc", "open_3"), "H5": ("cutter_is_sdc", "response")}


class Sums:
    """What the parts of the rows add up to: womdcut.like_for_like (`same`), womdcut.beside (`near`), womdcut.lane_match (`lane`), the attempts of
    s46 (`tries`) and the balance table. tell: the lanes of followers (lane_match.from_store); count: the lanes to the kerb (kerb.from_store)."""

    def __init__(self, tell: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], count: Callable[[pd.DataFrame], np.ndarray]) -> None:
        self.same, self.near, self.lane, self.tries, self.balance, self.tell, self.count = {}, {}, {}, {}, {}, tell, count

    def add(self, p: nh.Part) -> None:
        if p.h1.empty:
            return
        lfl.collect(self.same, p.alike)
        beside.collect(self.near, p.h1, p.alike, p.records, self.count)
        lane_match.collect(self.lane, p.alike.assign(follower_id=p.h1["follower_id"].to_numpy()), p.records, self.tell)
        d = s46.bands(p.h1)
        s46.balance_sums(self.balance, d)
        s46.attempt_sums(self.tries, d, p.raw, p.attempts)


def detected_like_the_others(ev: pd.DataFrame, detection: seen_twice.Detection) -> tuple[pd.Series, dict]:
    """f_min_after of the events, with the ego's values as they would have come out, had its track been detected as well as those of the human followers of
    human cutters of its class of speed; and how many events of each kind that rests on."""
    value, human = ev["f_min_after"].astype(float), ~ev["is_sdc"] & ev["f_min_after"].notna()
    ego, others = (human & ev["lag_is_sdc"]).to_numpy(), (human & ~ev["lag_is_sdc"]).to_numpy()
    if not ego.any() or not others.any():
        return value, {"ego": int(ego.sum()), "others": int(others.sum())}
    index = store.read_index("nuplan_seg")
    track = seen_twice.as_detected(ev[others], lambda uid: store.load_scenario(uid, index=index, with_map=False))
    kind = seen_twice.kinds(track["rough"], track["same_way"])
    change = detection.change(value[ego], seen_twice.shares(kind, ev.loc[others, "lag_v_rear_x"], ev.loc[ego, "lag_v_rear_x"]))
    out = value.copy()
    out[ego] += change
    return out, {"ego": int(ego.sum()), "others": int(others.sum()), "mean_change": round(float(change.mean()), 4), "others_drive_the_same_way": round(float(track["same_way"].mean()), 3),
                 "roughness_of_the_others": [round(float(q), 3) for q in track["rough"].quantile([0.25, 0.5, 0.75])]}


class Measured(NamedTuple):
    events: pd.DataFrame               # every lane change, with the measures of s44
    headways: pd.DataFrame             # those of human cutters, with the headways of s48
    alike: pd.Series | None            # f_min_after with the ego detected_like_the_others, None without `detection`
    counts: dict | None                # the events behind it


def measured(drop: set[int], scramble: np.random.Generator | None = None, detection: seen_twice.Detection | None = None) -> Measured:
    """The lane changes behind H2-H5, without the segments of `drop`. `scramble`: a dry run without the reference vehicle's events; one event in ten gets its
    label at random."""
    ev = s43.load()
    ev = ev[~ev["uid"].isin(drop)]
    if scramble is not None:
        ev = ev[~ev["is_sdc"] & ~ev["lag_is_sdc"]]
    ev = s44.measure(ev.reset_index(drop=True))
    if scramble is not None:
        label = scramble.choice(3, len(ev), p=[0.8, 0.1, 0.1])
        ev = ev.assign(is_sdc=label == 1, lag_is_sdc=label == 2)
    alike, counts = detected_like_the_others(ev, detection) if detection else (None, None)
    hw = s48.measure(ev.loc[~ev["is_sdc"], [c for c in ev.columns if c not in ("a_before", "a_during", "response")]])
    return Measured(ev, hw, alike, counts)


def responses(cluster: pd.Series, drop: set[int], scramble: np.random.Generator | None = None, road: pd.Series | None = None,
              detection: seen_twice.Detection | None = None) -> tuple[dict, dict, dict | None]:
    """The estimates of H2-H5 with the models of s50, s48.near_sdc, and H3 with the ego detected_like_the_others (None without `detection`), from the
    lane changes measured(); standard errors clustered by `cluster` (uid -> unit); where `road` (uid -> stretch) is given, for H2-H5 by the jackknife over
    both kinds of unit (nh.two_ways)."""
    ev, hw, alike, counts = measured(drop, scramble, detection)
    hc, hf, few = ev[~ev["is_sdc"]], ev[~ev["lag_is_sdc"]], road is not None

    def on(d: pd.DataFrame, unit: pd.Series) -> pd.DataFrame:                           # the models cluster on uid
        return d.assign(uid=d["uid"].astype(np.int64).map(unit), follower_is_sdc=d["lag_is_sdc"], cutter_is_sdc=d["is_sdc"])

    def fits(unit: pd.Series) -> dict:
        own = {h: ols(on(d, unit), *RESPONSES[h], thw0="thw_0" if h == "H4" else None, jackknife=few) for h, d in {"H2": hc, "H3": hc, "H4": hw, "H5": hf}.items()}
        return own if alike is None else own | {"H3 alike": ols(on(hc.assign(f_min_after=alike), unit), *RESPONSES["H3"], jackknife=few)}

    r = fits(cluster) if road is None else nh.two_ways(fits, cluster, road)
    out = {h: {"what": s50.SPEC[h][0], **r[h], "ci95": [round(r[h]["estimate"] + s * reach(0.95, r[h].get("df")) * r[h]["se"], 4) for s in (-1, 1)],
               "p_uncorrected": nh.two_sided(r[h]["estimate"] / r[h]["se"], r[h].get("df"))} for h in RESPONSES}
    near = s48.near_sdc(on(ev[ev["mining"] == "neither"], cluster), on(hw, cluster))
    return out, near, None if alike is None else {**{k: r["H3 alike"][k] for k in ("estimate", "se", "df") if k in r["H3 alike"]}, "detection": counts}


def ols(d: pd.DataFrame, group: str, col: str, thw0: str | None = None, jackknife: bool = False) -> dict:
    """s50.ols(); jackknife: with the standard error by the jackknife over the clusters (the column uid), womdcut.nuplan_h1.least_squares()."""
    r = s50.ols(d, group, col, thw0)
    if not jackknife:
        return r
    x = d[(d["mining"] == "neither") & np.isfinite(d[[col, *s50.MODEL_COLS, *([thw0] if thw0 else [])]].to_numpy(float)).all(axis=1)]
    y, z = patsy.dmatrices(s50.BASE + (" + bs(thw_spline, df=4)" if thw0 else ""), x.assign(g=x[group].astype(int), y=x[col], thw_spline=x[thw0] if thw0 else 0.0))
    again = nh.least_squares(np.asarray(z), np.asarray(y)[:, 0], pd.factorize(x["uid"])[0], z.design_info.column_names.index("g"))
    if len(x) != r["n_sdc"] + r["n_hdv"] or abs(again["estimate"] - r["estimate"]) > 1e-8:
        raise ValueError(f"not the model of s50.ols for {col}: {len(x)} rows, {again['estimate']} against {r['estimate']}")
    return {**r, **again}


def womd_files(folder: Path) -> dict[str, Path]:
    """The files of WOMD's results in `folder` that the analysis reads (WOMD_FILES)."""
    out = {what: next((folder / n for n in names if (folder / n).exists()), None) for what, names in WOMD_FILES.items()}
    if missing := [WOMD_FILES[what] for what, f in out.items() if f is None and what != "lane"]:
        raise FileNotFoundError(f"{folder} holds none of {missing}")
    return {what: f for what, f in out.items() if f is not None}


def womd_reference(folder: Path, also: Path | None = None) -> dict:
    """What the analysis takes from the frozen WOMD results: H1-H5 (log odds ratio or difference, standard error) and womdcut.like_for_like, with
    the counterpart() of the first question, s48.near_sdc (deviation D4) and womdcut.lane_match (deviation D5; None if it was not run). also: the
    file of WOMD's other sample; `both` holds the means of the counterparts in the two."""
    d = {what: json.loads(f.read_text()) for what, f in womd_files(folder).items()}
    same = d["checks"]["post_hoc_h1_like_for_like"]
    other = json.loads(also.read_text())["post_hoc_h1_like_for_like"] if also else None
    return {"H": {h: {"estimate": r["estimate"], "se": r["se"]} for h, r in d["hypotheses"]["hypotheses"].items()}, "like_for_like": same,
            "both": {o: nh.mean_of(counterpart(same, o), counterpart(other, o)) for o in ANSWERS} if other else None, "near": d["headway"]["post_hoc_near_sdc"],
            "lane": {k: d["lane"][k] for k in ("together", "lane", "lanes_to_the_kerb") if k in d["lane"]} if "lane" in d else None}


def beside_womd(r: dict, womd: dict) -> dict:
    """The estimate r with its ratio to WOMD's (none where either has no estimate)."""
    known = r.get("log_odds_ratio") is not None and womd.get("log_odds_ratio") is not None
    return {**r, "over_womd": nh.ratio(r, womd) if known else None}


def every_odds_ratio(res: dict) -> dict[tuple[str, ...], dict]:
    """The odds ratios of womdcut.like_for_like.result under their path in it."""
    out = {("steps", rows, road, name): r for rows, x in res["steps"].items() for road, y in x.items() for name, r in y.items()}
    out |= {("designs", road, name, what, how): r for road, x in res["designs"].items() for name, y in x.items()
            for what, z in y.items() for how, r in z.items()}
    out |= {("lane_control", road, what, how): r for road, x in res["lane_control"].items() for what, z in x.items() for how, r in z.items()}
    return out | {("by_place", road, what, place): r for road, x in res["by_place"].items() for what, z in x.items() for place, r in z.items() if "log_odds_ratio" in r}


def counterpart(res: dict, outcome: str) -> dict:
    """The estimate on WOMD that the first question is set beside: like_for_like.by_place, the same rows and covariates but for the lanes, which make no
    difference there (results/dev/lane_match.json, lanes_to_the_kerb)."""
    r = res["by_place"]["outside_junctions"][outcome]["sdc"]
    return {k: r[k] for k in ("log_odds_ratio", "se", "odds_ratio", "ci95")}


def lane_ratios(res: dict) -> dict[tuple[str, ...], dict]:
    """The odds ratios of womdcut.lane_match.estimates under their path in it."""
    out = {("together", along, way, outcome, name): r[name] for along, x in res["together"].items() for way, y in x.items() for outcome, r in y.items()
           for name in ("lane", "beyond_the_lane", "sdc_vs_beside")}
    return out | {("lane", limits, way, pair, outcome): r for limits, x in res["lane"].items() for way, y in x.items() for pair, z in y.items() if pair in lane_match.PAIRS
                  for outcome, r in z.items()}


def by_city(c: beside.Comparison, city: pd.Series) -> dict:
    """The first question within each city (uid -> city), the records of all cities behind the weights."""
    where = city.reindex(c.rows["uid"]).to_numpy()
    return {name: c.odds(nh.PRIMARY, among=where == name) for name in sorted(city.unique())}


def mark_few(res: object) -> None:
    """`few` for every odds ratio below res that rests on fewer than LEAST cut-ins ahead of one of the kinds of follower that it compares: the first two
    of its events_in_those_strata, or the first three of a block of womdcut.lane_match.together."""
    if not isinstance(res, dict):
        return
    if isinstance(n := res.get("events_in_those_strata"), dict) and min(list(n.values())[:3 if "own" in n else 2]) < LEAST:
        res["few"] = True
    elif "log_odds_ratio" in res and res.get("events", LEAST) < LEAST:                       # like_for_like.by_place
        res["few"] = True
    for v in res.values():
        mark_few(v)


def joined(cluster: pd.Series, pairs: list[list[str]]) -> pd.Series:
    """uid -> cluster with the clusters of each of `pairs` taken as one."""
    to: dict[str, str] = {}

    def last(name: str) -> str:
        while name in to:
            name = to[name]
        return name

    for a, b in pairs:
        if last(a) != last(b):
            to[last(a)] = last(b)
    return cluster.map(last)


class Met(NamedTuple):
    """Recording cars that came near each other (qc/nuplan_cars_that_met.py)."""
    cluster: pd.Series        # uid -> drive, with the drives of two such cars taken as one
    segments: set[int]        # the segments in which one did


class Where(NamedTuple):
    """Of the segments of a recording car (uid -> ...)."""
    road: pd.Series           # the stretch of road (womdcut.nuplan_h1.stretches)
    days: pd.DataFrame        # `city` and the `date` there


def estimators(c: beside.Comparison, womd: dict) -> dict:
    """Every estimator of womdcut.beside, with its ratio to WOMD's where that exists: D4's for those without the lane, D5's for the others."""
    known = {o: {"beside": womd["like_for_like"]["designs"]["outside_junctions"]["beside_sdc"][o]["conditional_logit"], "along_the_road": counterpart(womd["like_for_like"], o),
                 **{k: v for k, v in ((womd["lane"] or {}).get("lanes_to_the_kerb", {}).get(o, {})).items() if ESTIMATORS[k][1] != "none"}} for o in ANSWERS}
    return {o: {name: beside_womd(c.odds(name, o), known[o].get(name, {})) for name in ESTIMATORS} for o in ANSWERS}


def by_units(cluster: pd.Series, city: pd.Series) -> dict:
    """The number of clusters in each city, and the share of the city's segments in the largest."""
    size = cluster.groupby([city.reindex(cluster.index), cluster]).size()
    return {c: {"clusters": len(n), "share_of_the_largest": round(float(n.max() / n.sum()), 3)} for c, n in size.groupby(level=0)}


def taken_apart(c: beside.Comparison, near: dict, met: Met | None, where: Where | None) -> dict:
    """Versions of the first question. near: Sums.near; met: None in dry runs; where: as in analyse()."""
    x, how = c.rows, nh.PRIMARY
    ego = (x["sdc"] == 1).to_numpy()
    later = np.digitize(x["lag_gap"] + np.where(ego, LATE_S * x["v_c"], 0.0), s46.GAP_CUTS) * lfl.SPEEDS + x["vb"]        # of the vehicles in a row only the ego's box is not late
    return {"units_with_a_cut_in": c.odds(how)["units_with_one"], "by_band": c.by_band(how),
            "followers_of_a_cars_length": c.odds(how, among=x["length"].between(*s46.CAR, inclusive="left").to_numpy() | ego),
            "without_one_day_of_a_vehicle": c.without_one_unit(how), "without_one_stretch": None if where is None else c.without_one_unit(how, stretch=True),
            "boxes_late": c.odds(how, band=later.to_numpy(np.int64)),
            **{k: {o: {name: c.at_equal_speeds(name, o, room) for name in (how, nh.WITHOUT_DAYS, "beside")} for o in ANSWERS}
               for k, room in (("at_equal_speeds", False), ("at_equal_speeds_and_room", True))},
            "drives_that_met_as_one": None if met is None else {**beside.Comparison(near, met.cluster, *where).odds(how), "by_city": by_units(met.cluster, where.days["city"])},
            "without_segments_where_cars_met": None if met is None else c.odds(how, among=~x["uid"].isin(met.segments).to_numpy()),
            "lanes": c.lanes(), "how_the_ego_drives": c.how_it_drives()}


def difference(r: dict, womd: dict) -> dict:
    d, (se, df) = r["estimate"] - womd["estimate"], nh.apart(r, womd)
    return {"estimate": d, "se": se, "ci95": [round(d + s * reach(0.95, df) * se, 4) for s in (-1, 1)], "p_uncorrected": nh.two_sided(d / se, df)}


def analyse(parts: Iterable[nh.Part], resp: tuple[dict, dict, dict | None], cluster: pd.Series, womd: dict, sums: Sums, met: Met | None = None,
            where: Where | None = None) -> dict:
    """The planned output from the parts of the tables and responses(). cluster: uid -> the unit of the standard errors of every segment; sums: an empty
    one; where: None for WOMD, whose segments share no map (standard errors over `cluster` alone, nothing by city)."""
    for p in parts:
        sums.add(p)
    same, c = lfl.result(sums.same, nh.BOOT, cluster=cluster), beside.Comparison(sums.near, cluster, *(where or ()))
    first, tries = (nh.first_question(c.odds(nh.PRIMARY, o), counterpart(womd["like_for_like"], o), (womd["both"] or {}).get(o), c.odds(nh.WITHOUT_DAYS, o)) for o in ANSWERS)
    theirs = every_odds_ratio(womd["like_for_like"])
    for path, r in every_odds_ratio(same).items():
        r["over_womd"] = beside_womd(r, theirs[path])["over_womd"]
    lane, theirs = lane_match.estimates(sums.lane, cluster), lane_ratios(womd["lane"]) if womd["lane"] else {}
    for path, r in lane_ratios(lane).items():
        r["over_womd"] = beside_womd(r, theirs.get(path, {}))["over_womd"]
    hyp, near, alike = resp
    second = {h: {**r, "minus_womd": difference(r, womd["H"][h])} for h, r in nh.second_question(hyp, womd["H"], alike).items()}
    if alike:
        second["H3"]["detection"] = alike["detection"]
        second["H3"]["by_its_own_track"]["minus_womd"] = difference(hyp["H3"], womd["H"]["H3"])
    registered = same["steps"]["registered"]["all_rows"]["all_followers"]
    ends = s46.attempts_from(sums.tries)
    res = {"first_question": {"estimate": nh.PRIMARY, **first}, "second_question": second, "attempts_by_the_same_rule": tries,
           "estimators": estimators(c, womd), "taken_apart": taken_apart(c, sums.near, met, where), "by_city": where and by_city(c, where.days["city"]), "lane": lane,
           "registered": beside_womd(registered, {"log_odds_ratio": womd["H"]["H1"]["estimate"], "se": womd["H"]["H1"]["se"]}), "like_for_like": same,
           "attempts": {k: ends[k] for k in ("rows", "outcomes", "share_completed_of_resolved")}, "rows": s46.balance_from(sums.balance),
           "responses": {h: {**r, "minus_womd": difference(r, womd["H"][h])} for h, r in hyp.items()},
           "responses_near_the_ego": {limit: {h: {**r, "minus_womd": difference(r, womd["near"][limit][h])
                                                  if {"estimate"} <= r.keys() & womd["near"][limit][h].keys() else None}
                                              for h, r in x.items()} for limit, x in near.items()}}
    mark_few(res)
    return res


def inputs(root: Path) -> list[Path]:
    """Every file the analysis of the nuPlan store under `root` reads (pinned by womdcut.external for the final run)."""
    split = "nuplan_seg"
    folders = [root / "store" / split / "tracks", root / "store" / split / "maps", root / "derived" / "v1" / "events" / split,
               *(root / "derived" / "v1" / table / split for table in ("opportunity", "attempts", "records"))]
    return [root / "store" / "index" / f"{split}.parquet", root / "links" / f"{split}.parquet",
            *(p for f in folders for p in sorted(f.glob("*.parquet")))]


def in_place_of_womd(root: Path) -> contextlib.AbstractContextManager[None]:
    """womdcut.nuplan_h1.dataset for the nuPlan store under `root`. s46 holds the parts of attempts and records against the hashes of
    WOMD's tables (prereg/attempt_tables.json); those of nuPlan's are in the manifest of womdcut.external, checked before a final run."""
    return nh.dataset("nuplan_seg", root / "store", root / "derived", {(s46, "as_pinned"): lambda p: p})


def keeps_left(city: pd.Series) -> set[int]:
    """The segments (uid -> city) recorded where traffic keeps left."""
    return set(city.index[city == "singapore"].tolist())


def segments(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The segments (link table) of the nuPlan store under `root`: those that are analysed, and those of the logs that mini also contains."""
    links = pq.read_table(root / "links" / "nuplan_seg.parquet", columns=["uid", "archive", "log", "drive", "vehicle", "city", "start_us", "duration_s"]).to_pandas()
    in_mini = json.loads(IN_MINI.read_text())
    out_of = links["log"].isin(in_mini["val"] + in_mini["test"])
    return links[~out_of], links[out_of]


def cars_seen_twice() -> seen_twice.Detection:
    """What detection does to H3's measure, from the table of scripts/s58_nuplan_errors.py."""
    return seen_twice.Detection(pq.read_table(SEEN_TWICE).to_pandas())


def check(root: Path) -> int:
    """The number of parts of the store under `root`, after measuring the lane changes behind H2-H5 and reading the parts and adding them up like analyse():
    it shows errors that only these tables can cause. The labels are scrambled, the ego's rows and events dropped, and nothing is estimated but the
    weights of lost records."""
    use, left_out = segments(root)
    of, drop, n, rng = use.set_index("uid"), set(left_out["uid"].tolist()), 0, np.random.default_rng(0)
    with in_place_of_womd(root):
        measured(drop, rng, cars_seen_twice())
        index = store.read_index("nuplan_seg")
        sums = Sums(lane_match.from_store(index), kerb.from_store(index, keeps_left(of["city"])))
        for p in nh.read_parts(s46, drop, rng):
            sums.add(p)
            n += 1
    beside.Comparison(sums.near, nh.vehicle_days(use))
    return n


def nuplan(root: Path, blind: bool) -> dict:
    """The analysis of the nuPlan store under `root`; blind: with scrambled labels, and all logs (mini itself)."""
    use, left_out = segments(root)
    if blind:
        use, left_out = pd.concat([use, left_out]).sort_index(), left_out[:0]
    drop, cluster, days = set(left_out["uid"].tolist()), nh.vehicle_days(use), use.assign(date=nh.dates(use)).set_index("uid")[["city", "date"]]
    known = json.loads(MET.read_text())
    met = None if blind else Met(joined(use.set_index("uid")["drive"], known["pairs_of_drives"]), set(known["uids"]))
    rng, road = np.random.default_rng(20261222), nh.stretches("nuplan_seg", root / "store")
    with in_place_of_womd(root):
        resp, index = responses(cluster, drop, rng if blind else None, road, cars_seen_twice()), store.read_index("nuplan_seg")
        res = analyse(nh.read_parts(s46, drop, rng if blind else None), resp, cluster, womd_reference(WOMD_DEV) if blind else womd_reference(WOMD, WOMD_ALSO),
                      Sums(lane_match.from_store(index), kerb.from_store(index, keeps_left(days["city"]))), met, Where(road, days))
    data = {"segments": len(use), "logs": int(use["log"].nunique()), "drives": int(use["drive"].nunique()), "days_of_a_vehicle": int(cluster.nunique()),
            "dates_by_city": days.groupby("city")["date"].nunique().to_dict(), "stretches_of_road": int(road.reindex(use["uid"]).nunique()),
            "hours": round(float(use["duration_s"].sum()) / 3600, 2), "logs_left_out": int(left_out["log"].nunique()),
            "segments_by_city": use["city"].value_counts().to_dict(), "logs_by_archive": use.groupby("archive")["log"].nunique().to_dict()}
    return {"data": data, **res}


def womd_dev() -> dict:
    """The same code on the WOMD development subset, beside the results there: the estimates of H1-H5, of s46's and s48's blocks of
    deviation D4 and of s54 with womdcut.beside (whose intervals draw or cluster by segment), and the standard errors of s50 clustered by drive
    (deviation D2; H1's up to the chance of its bootstrap)."""
    want = json.loads((WOMD_DEV / "confirmatory.json").read_text())["post_hoc"]["overlap_D2"]["cluster_by_drive"]
    womd = womd_reference(WOMD_DEV)
    d = drives.components("training_20s").set_index("uid")
    drv, index = d.loc[d["dev"], "drive"], store.read_index("training_20s")
    res = analyse(nh.read_parts(s46, set()), responses(drv, set()), drv, womd, Sums(lane_match.from_store(index), kerb.from_store(index)))
    theirs, lanes, known = every_odds_ratio(womd["like_for_like"]), lane_ratios(womd["lane"]), womd["lane"]["lanes_to_the_kerb"]
    check = {"H1": [res["registered"]["log_odds_ratio"], want["H1"]["estimate"]],
             **{h: [r["estimate"], want[h]["estimate"]] for h, r in res["responses"].items()},
             **{f"{h} se": [r["se"], want[h]["se"]] for h, r in res["responses"].items()},
             **{" ".join(k): [r["log_odds_ratio"], theirs[k]["log_odds_ratio"]] for k, r in every_odds_ratio(res["like_for_like"]).items()},
             **{" ".join(k): [r["log_odds_ratio"], lanes[k]["log_odds_ratio"]] for k, r in lane_ratios(res["lane"]).items()},
             **{f"{o} {name}": [r["log_odds_ratio"], known[o][name if name != nh.PRIMARY else nh.WITHOUT_DAYS]["log_odds_ratio"]] for o, x in res["estimators"].items() for name, r in x.items()},
             **{f"{limit} {h}": [r.get("estimate"), womd["near"][limit][h].get("estimate")]
                for limit, x in res["responses_near_the_ego"].items() for h, r in x.items()}}
    bad = [k for k, (a, b) in check.items() if a != b and (a is None or b is None or abs(a - b) > 1e-9)]
    if not 0.95 < res["registered"]["se"] / want["H1"]["se"] < 1.05:
        bad.append("H1 se")
    return {"reproduces_womd_dev": not bad, "differs": bad, "check": check, **res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", type=Path, metavar="ROOT", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    final = external.name() == "final"                       # refuses unless code and inputs equal the frozen plan
    if a.check:
        print(f"{check(ROOT)} parts read")
        return 0
    name = "nuplan_h1.json" if final else ("nuplan_h1_blind.json" if a.blind else "nuplan_h1_womd_dev.json")
    out_file = external.output_file(name)                    # refuses before any work if the result exists
    external.require([*inputs(ROOT), IN_MINI, MET, SEEN_TWICE, *womd_files(WOMD).values(), WOMD_ALSO])      # in dry runs too: what the final run will read is pinned
    res = nuplan(ROOT, blind=False) if final else (nuplan(a.blind, blind=True) if a.blind else womd_dev())
    note = {True: "nuPlan val + test, frozen external plan", False: "dry run: " + ("nuPlan with scrambled labels" if a.blind else
                                                                                   "WOMD development subset")}[final]
    print(external.write(out_file, external.stamp({"note": note, "alpha": nh.ALPHA, "boot": nh.BOOT, **res})), end="")
    return 0 if final or a.blind or res["reproduces_womd_dev"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
