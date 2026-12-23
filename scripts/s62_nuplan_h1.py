"""Stage 62: H1 and its companions on nuPlan, where a human drives the sensor vehicle (prereg/EXTERNAL_PLAN.md, section 3).

    WOMD_EXTERNAL=final python scripts/s62_nuplan_h1.py      # once, after the external plan is frozen: nuPlan val + test
    python scripts/s62_nuplan_h1.py                          # dry run: the same code on the WOMD development subset, whose
                                                             # H1-H5 and D4 blocks it must reproduce (results/dev/)
    python scripts/s62_nuplan_h1.py --blind ROOT             # dry run on another nuPlan store (mini) with scrambled labels:
                                                             # the ego's rows are dropped, random followers take its place

Rows, strata and estimators of H1 by the code of s45, s46, s50 and womdcut.like_for_like; the ego of nuPlan in the place of the
SDC; intervals over drives (womdcut/nuplan_h1.py). The logs that the mini split also contains are left out.
  family         the ego against the human followers beside it, at the same instant and outside junctions
                 (womdcut.nuplan_h1.PRIMARY). N1: the odds ratio is 1; N2: it equals the same estimate on WOMD's confirmation part
                 (deviation D4); Holm over the two; the reading that the plan attaches to the decisions
  registered     H1 as registered for WOMD, and its ratio to WOMD's
  like_for_like  all of womdcut.like_for_like, every odds ratio with its ratio to WOMD's
  beyond_the_lane  the estimate of the family divided by the control of the lane, which leaves the ego out; the same for WOMD
  lane           womdcut.lane_match (deviation D5): the lane of the ego against that of the vehicles beside it, told by human followers
                 farther along the road, and what is left for the ego beyond its lane; each with its ratio to WOMD's where that exists
  by_city        the estimate of the family within each city, with the weights of all of them
  attempts       how the attempts of deviation D4 end, by kind of follower
  rows           exposure, rates and balance of the rows of H1
  responses      H2-H5 with the models of s50, their difference from WOMD's, and the same against the pairs of human-driven
                 vehicles near the ego (s48.near_sdc)
All but the family are secondary: no correction for multiple tests.
Reads the tables of s20, s22 and s25. Writes results/external/nuplan_h1.json once (dry runs: results/external/dev/), aggregates only.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import drives, external, lane_match, paths, store
from womdcut import like_for_like as lfl
from womdcut import nuplan_h1 as nh

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parent / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s43, s44, s46, s48 = s50.s43, s50.s44, s50.s46, s50.s48

ROOT = paths.FAST / "external" / "nuplan_valtest"         # store/, links/ (s60 --root) and derived/ (s20, s22 with WOMD_FAST_ROOT)
IN_MINI = paths.CODE / "prereg" / "nuplan_logs_in_mini.json"
WOMD, WOMD_DEV = paths.RESULTS / "confirm", paths.RESULTS / "dev"       # results the final run and the dry runs are set beside
WOMD_FILES = {"hypotheses": ("confirmatory.json",), "checks": ("cutin_checks.D4.json", "cutin_checks.json"),
              "headway": ("headway_recovery.D4.json", "headway_recovery.json"),
             "lane": ("lane_match.D5.json", "lane_match.json")}      # the first that exists is read; `lane` only if there is one
RESPONSES = {"H2": ("follower_is_sdc", "response"), "H3": ("follower_is_sdc", "f_min_after"),
             "H4": ("follower_is_sdc", "open_3"), "H5": ("cutter_is_sdc", "response")}


class Sums:
    """What the parts of the rows add up to: womdcut.like_for_like (`same`), womdcut.lane_match (`lane`; `tell` tells the lanes), the
    attempts of s46 (`tries`) and the balance table."""

    def __init__(self, tell: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]) -> None:
        self.same, self.lane, self.tries, self.balance, self.tell = {}, {}, {}, {}, tell

    def add(self, p: nh.Part) -> None:
        if p.h1.empty:
            return
        lfl.collect(self.same, p.alike)
        lane_match.collect(self.lane, p.alike.assign(follower_id=p.h1["follower_id"].to_numpy()), p.records, self.tell)
        d = s46.bands(p.h1)
        s46.balance_sums(self.balance, d)
        s46.attempt_sums(self.tries, d, p.raw, p.attempts)


def responses(cluster: pd.Series, drop: set[int], scramble: np.random.Generator | None = None) -> tuple[dict, dict]:
    """The estimates of H2-H5 with the models of s50, and s48.near_sdc; standard errors clustered by `cluster` (uid -> drive).
    `scramble`: a dry run without the reference vehicle's events; one event in ten gets its label at random."""
    ev = s43.load()
    ev = ev[~ev["uid"].isin(drop)]
    if scramble is not None:
        ev = ev[~ev["is_sdc"] & ~ev["lag_is_sdc"]]
    ev = s44.measure(ev.reset_index(drop=True))
    if scramble is not None:
        label = scramble.choice(3, len(ev), p=[0.8, 0.1, 0.1])
        ev = ev.assign(is_sdc=label == 1, lag_is_sdc=label == 2)
    hc, hf = ev[~ev["is_sdc"]], ev[~ev["lag_is_sdc"]]
    hw = s48.measure(hc[[c for c in hc.columns if c not in ("a_before", "a_during", "response")]])
    ev, hc, hf, hw = (d.assign(uid=d["uid"].astype(np.int64).map(cluster)) for d in (ev, hc, hf, hw))       # ols clusters on uid
    out = {}
    for h, d in {"H2": hc, "H3": hc, "H4": hw, "H5": hf}.items():
        group, col = RESPONSES[h]
        r = s50.ols(d.assign(follower_is_sdc=d["lag_is_sdc"], cutter_is_sdc=d["is_sdc"]), group, col, thw0="thw_0" if h == "H4" else None)
        b, se = r["estimate"], r["se"]
        out[h] = {"what": s50.SPEC[h][0], **r, "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)], "p_uncorrected": nh.two_sided(b / se)}
    return out, s48.near_sdc(ev[ev["mining"] == "neither"], hw)


def womd_files(folder: Path) -> dict[str, Path]:
    """The files of WOMD's results in `folder` that the analysis reads (WOMD_FILES)."""
    out = {what: next((folder / n for n in names if (folder / n).exists()), None) for what, names in WOMD_FILES.items()}
    if missing := [WOMD_FILES[what] for what, f in out.items() if f is None and what != "lane"]:
        raise FileNotFoundError(f"{folder} holds none of {missing}")
    return {what: f for what, f in out.items() if f is not None}


def womd_reference(folder: Path) -> dict:
    """What the analysis takes from the frozen WOMD results: H1-H5 (log odds ratio or difference, standard error) and womdcut.like_for_like,
    whose main estimates the family is set beside, s48.near_sdc (deviation D4) and womdcut.lane_match (deviation D5; None if it was not run)."""
    d = {what: json.loads(f.read_text()) for what, f in womd_files(folder).items()}
    return {"H": {h: {"estimate": r["estimate"], "se": r["se"]} for h, r in d["hypotheses"]["hypotheses"].items()},
            "like_for_like": d["checks"]["post_hoc_h1_like_for_like"], "near": d["headway"]["post_hoc_near_sdc"],
            "lane": {k: d["lane"][k] for k in ("together", "lane")} if "lane" in d else None}


def beside_womd(r: dict, womd: dict) -> dict:
    """The estimate r with its ratio to WOMD's (none where either has no estimate)."""
    known = r.get("log_odds_ratio") is not None and womd.get("log_odds_ratio") is not None
    return {**r, "over_womd": nh.ratio(r, womd) if known else None}


def every_odds_ratio(res: dict) -> dict[tuple[str, ...], dict]:
    """The odds ratios of womdcut.like_for_like.result under their path in it, but for those by place, which have more than one row
    for a comparison."""
    out = {("steps", rows, road, name): r for rows, x in res["steps"].items() for road, y in x.items() for name, r in y.items()}
    out |= {("designs", road, name, what, how): r for road, x in res["designs"].items() for name, y in x.items()
            for what, z in y.items() for how, r in z.items()}
    return out | {("lane_control", road, what, how): r for road, x in res["lane_control"].items() for what, z in x.items() for how, r in z.items()}


def main_estimate(res: dict) -> dict:
    """womdcut.nuplan_h1.PRIMARY."""
    road, design, outcome, how = nh.PRIMARY
    return res["designs"][road][design][outcome][how]


def beyond_the_lane(res: dict, womd: dict) -> dict | None:
    """The main estimate over the control on the same kind of road (lane_control: human followers in the reference vehicle's lane against
    those in other lanes): what is left for the vehicle if its lane adds as much in front of it. The two are taken as independent.
    The same from WOMD's results, and the one over the other; None without an estimate of a control."""
    road, _, outcome, how = nh.PRIMARY
    controls = [x["lane_control"][road][outcome][how] for x in (res, womd)]
    if any(c["log_odds_ratio"] is None for c in controls):
        return None
    ours, theirs = (nh.ratio(main_estimate(x), c) for x, c in zip((res, womd), controls, strict=True))
    return {**ours, "womd": theirs, "over_womd": nh.ratio(*({"log_odds_ratio": r["log_ratio"], "se": r["se"]} for r in (ours, theirs)))}


def lane_ratios(res: dict) -> dict[tuple[str, ...], dict]:
    """The odds ratios of womdcut.lane_match.estimates under their path in it."""
    out = {("together", along, way, outcome, name): r[name] for along, x in res["together"].items() for way, y in x.items() for outcome, r in y.items()
           for name in ("lane", "beyond_the_lane", "sdc_vs_beside")}
    return out | {("lane", limits, way, pair, outcome): r for limits, x in res["lane"].items() for way, y in x.items() for pair, z in y.items() if pair in lane_match.PAIRS
                  for outcome, r in z.items()}


def by_city(acc: dict, city: pd.Series, cluster: pd.Series) -> dict:
    """The main estimate within each city (uid -> city), the records of all cities behind the weights."""
    where = city.reindex(np.concatenate(acc["uids"])).to_numpy()
    out = {}
    for c in sorted(city.unique()):
        part = {k: [r[where[r["segment"].to_numpy()] == c] for r in acc[k]] for k in ("rows", "lane_rows", "place_rows")}
        out[c] = main_estimate(lfl.result({**acc, **part}, nh.BOOT, cluster=cluster)) if sum(len(r) for r in part["rows"]) else None
    return out


def difference(r: dict, womd: dict) -> dict:
    d, se = r["estimate"] - womd["estimate"], math.hypot(r["se"], womd["se"])
    return {"estimate": d, "se": se, "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)], "p_uncorrected": nh.two_sided(d / se)}


def analyse(parts: Iterable[nh.Part], resp: tuple[dict, dict], cluster: pd.Series, city: pd.Series | None, womd: dict,
            tell: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]) -> dict:
    """The planned output from the parts of the tables and responses(). cluster: uid -> drive of every segment; tell: the lanes of
    followers (womdcut.lane_match.from_store)."""
    sums = Sums(tell)
    for p in parts:
        sums.add(p)
    same = lfl.result(sums.same, nh.BOOT, cluster=cluster)
    main, reference = main_estimate(same), main_estimate(womd["like_for_like"])
    fam = nh.family(main, {k: reference[k] for k in ("log_odds_ratio", "se", "odds_ratio", "ci95")})
    theirs = every_odds_ratio(womd["like_for_like"])
    for path, r in every_odds_ratio(same).items():
        r["over_womd"] = beside_womd(r, theirs[path])["over_womd"]
    lane, theirs = lane_match.estimates(sums.lane, cluster), lane_ratios(womd["lane"]) if womd["lane"] else {}
    for path, r in lane_ratios(lane).items():
        r["over_womd"] = beside_womd(r, theirs.get(path, {}))["over_womd"]
    hyp, near = resp
    registered = same["steps"]["registered"]["all_rows"]["all_followers"]
    ends = s46.attempts_from(sums.tries)
    return {"family": {"estimate": " / ".join(nh.PRIMARY), "tests": fam},
            "registered": beside_womd(registered, {"log_odds_ratio": womd["H"]["H1"]["estimate"], "se": womd["H"]["H1"]["se"]}),
            "like_for_like": same, "beyond_the_lane": beyond_the_lane(same, womd["like_for_like"]), "lane": lane,
            "by_city": None if city is None else by_city(sums.same, city, cluster),
            "attempts": {k: ends[k] for k in ("rows", "outcomes", "share_completed_of_resolved")}, "rows": s46.balance_from(sums.balance),
            "responses": {h: {**r, "minus_womd": difference(r, womd["H"][h])} for h, r in hyp.items()},
            "responses_near_the_ego": {limit: {h: {**r, "minus_womd": difference(r, womd["near"][limit][h])
                                                   if {"estimate"} <= r.keys() & womd["near"][limit][h].keys() else None}
                                               for h, r in x.items()} for limit, x in near.items()}}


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


def nuplan(root: Path, blind: bool) -> dict:
    """The analysis of the nuPlan store under `root`; blind: with scrambled labels."""
    links = pq.read_table(root / "links" / "nuplan_seg.parquet", columns=["uid", "archive", "log", "drive", "city", "duration_s"]).to_pandas()
    in_mini = json.loads(IN_MINI.read_text())
    out_of = links["log"].isin([] if blind else in_mini["val"] + in_mini["test"])
    drop, use = set(links.loc[out_of, "uid"].tolist()), links[~out_of]
    cluster, city = use.set_index("uid")["drive"], use.set_index("uid")["city"]
    rng = np.random.default_rng(20261222)
    with in_place_of_womd(root):
        resp = responses(cluster, drop, rng if blind else None)
        res = analyse(nh.read_parts(s46, drop, rng if blind else None), resp, cluster, city, womd_reference(WOMD_DEV if blind else WOMD),
                      lane_match.from_store(store.read_index("nuplan_seg")))
    data = {"segments": len(use), "logs": int(use["log"].nunique()), "drives": int(use["drive"].nunique()),
            "hours": round(float(use["duration_s"].sum()) / 3600, 2), "logs_left_out": int(links.loc[out_of, "log"].nunique()),
            "segments_by_city": use["city"].value_counts().to_dict(), "logs_by_archive": use.groupby("archive")["log"].nunique().to_dict()}
    return {"data": data, **res}


def womd_dev() -> dict:
    """The same code on the WOMD development subset, beside the results there: the estimates of H1-H5, of s46's and s48's blocks of
    deviation D4 and of s54 (whose intervals draw or cluster by segment), and the standard errors of s50 clustered by drive (deviation D2; H1's up to
    the chance of its bootstrap)."""
    want = json.loads((WOMD_DEV / "confirmatory.json").read_text())["post_hoc"]["overlap_D2"]["cluster_by_drive"]
    womd = womd_reference(WOMD_DEV)
    d = drives.components("training_20s").set_index("uid")
    drv = d.loc[d["dev"], "drive"]
    res = analyse(nh.read_parts(s46, set()), responses(drv, set()), drv, None, womd, lane_match.from_store(store.read_index("training_20s")))
    theirs, lanes = every_odds_ratio(womd["like_for_like"]), lane_ratios(womd["lane"])
    check = {"H1": [res["registered"]["log_odds_ratio"], want["H1"]["estimate"]],
             **{h: [r["estimate"], want[h]["estimate"]] for h, r in res["responses"].items()},
             **{f"{h} se": [r["se"], want[h]["se"]] for h, r in res["responses"].items()},
             **{" ".join(k): [r["log_odds_ratio"], theirs[k]["log_odds_ratio"]] for k, r in every_odds_ratio(res["like_for_like"]).items()},
             **{" ".join(k): [r["log_odds_ratio"], lanes[k]["log_odds_ratio"]] for k, r in lane_ratios(res["lane"]).items()},
             **{f"{limit} {h}": [r.get("estimate"), womd["near"][limit][h].get("estimate")]
                for limit, x in res["responses_near_the_ego"].items() for h, r in x.items()}}
    bad = [k for k, (a, b) in check.items() if a != b and (a is None or b is None or abs(a - b) > 1e-9)]
    if not 0.95 < res["registered"]["se"] / want["H1"]["se"] < 1.05:
        bad.append("H1 se")
    return {"reproduces_womd_dev": not bad, "differs": bad, "check": check, **res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", type=Path, metavar="ROOT", default=None)
    a = ap.parse_args(argv)
    final = external.name() == "final"                       # refuses unless code and inputs equal the frozen plan
    name = "nuplan_h1.json" if final else ("nuplan_h1_blind.json" if a.blind else "nuplan_h1_womd_dev.json")
    out_file = external.output_file(name)                    # refuses before any work if the result exists
    if final:
        external.require([*inputs(ROOT), IN_MINI, *womd_files(WOMD).values()])
    res = nuplan(ROOT, blind=False) if final else (nuplan(a.blind, blind=True) if a.blind else womd_dev())
    note = {True: "nuPlan val + test, frozen external plan", False: "dry run: " + ("nuPlan with scrambled labels" if a.blind else
                                                                                   "WOMD development subset")}[final]
    out = external.stamp({"note": note, "alpha": nh.ALPHA, "boot": nh.BOOT, **res})
    with open(out_file, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0 if final or a.blind or res["reproduces_womd_dev"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
