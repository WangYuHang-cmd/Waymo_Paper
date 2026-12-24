"""The results of deviations D5 (confirmation part) and V3 (validation split) as Markdown tables for docs/, from the committed JSON.

    python qc/d5_report.py confirm:D5 validation:V3 dev        # one column per sample; dev: the development subset
"""
from __future__ import annotations

import json
import sys

from d4_report import dec, table

from womdcut import paths

NAMES = {"confirm": "Confirmation part", "validation": "Validation split", "dev": "Development subset"}
RATIOS = {"lane": "`lane`: a human in the SDC's lane against one in a neighbour's", "beyond_the_lane": "`beyond_the_lane`: the SDC against a human in its lane",
          "sdc_vs_beside": "`sdc_vs_beside`: the SDC against a human in a neighbour's lane"}
KINDS = ("sdc", "own", "neighbour", "other")
ALONG = {"ahead": "humans 15 to 60 m ahead", "ahead_and_behind": "and 15 to 45 m behind"}
WAYS = {"map": "", "place": ", lanes by distance to the side"}
OUTCOMES = {"completed": "", "completed_unweighted": ", no weights", "attempts": ", attempts"}
VARIANTS = {"covariates": "more covariates", "own_lane_within_15_m": "with humans in its lane up to 15 m ahead", "lane_by_distance": "lane apart for 15 to 30 m and 30 to 60 m",
            "never_behind_the_sdc": "without cutters that were behind the SDC", "neighbours_without_possible_cutters": "neighbours' lanes without possible cutters"}
RANGES = {"ahead_15_40_m": "15 to 40 m ahead", "ahead_15_60_m": "15 to 60 m ahead", "behind_15_45_m": "15 to 45 m behind"}
PAIRS = {"sdc_vs_neighbour": "a neighbour's lane", "sdc_vs_others": "all other lanes"}
CHECKS = {"by_drive": "standard error over drives", "independent_segments": "segments that share no time with another", "one_by_one": "one segment left out at a time",
          "jackknife": "50 parts left out, weights anew"}
KERB = {"beside": "main comparison of D4", "beside, lanes": "the same, lanes to the kerb held constant", "along_the_road": "humans at all places along the road",
        "along_the_road, lanes": "the same, lanes to the kerb held constant", "along_the_road, lanes by place": "the same, lanes with odds of their own beside the SDC"}
LANES = {"none": "0", "one": "1", "two": "2", "three_or_more": "3 or more"}


def ratio(r: dict) -> str:
    return "no estimate" if r.get("odds_ratio") is None else f"{dec(r['odds_ratio'])} [{dec(r['ci95'][0])}, {dec(r['ci95'][1])}]"


def main(argv: list[str]) -> None:
    files = {}
    for a in argv:
        s, _, tag = a.partition(":")
        files[s] = json.loads((paths.RESULTS / s / f"lane_match{f'.{tag}' if tag else ''}.json").read_text())
    heads, x = [NAMES[s] for s in files], list(files.values())
    first = [f["together"]["ahead"]["map"]["completed"] for f in x]
    table(["Odds ratio of a cut-in", *heads], [[t, *(ratio(q[k]) for q in first)] for k, t in RATIOS.items()]
          + [["cut-ins ahead of the SDC / of humans in its lane, in neighbours' lanes, in third lanes", *(" / ".join(f"{q['events_in_those_strata'][k]:,}" for k in KINDS) for q in first)]])
    for f, head in zip(x, heads, strict=True):
        print(f"#### {head}\n")
        rows = [(f"{t}{w}{o}", f["together"][a][way][outcome]) for a, t in ALONG.items() for way, w in WAYS.items() for outcome, o in OUTCOMES.items()]
        rows += [(f"{t}{o}", f["variants"][v][outcome]) for v, t in VARIANTS.items() for outcome, o in OUTCOMES.items() if outcome in f["variants"][v]]
        table(["Model", *(f"`{k}`" for k in RATIOS)], [[t, *(ratio(q[k]) + (f"; 30 to 60 m {ratio(q['lane_30_60_m'])}" if k == "lane" and "lane_30_60_m" in q else "") for k in RATIOS)] for t, q in rows])
        table(["Humans in the SDC's lane against those in", *(f"{t}{o}" for t in RANGES.values() for o in ("", ", attempts"))],
              [[t + w, *(ratio(f["lane"][r][way][p][o]) for r in RANGES for o in ("completed", "attempts"))] for p, t in PAIRS.items() for way, w in WAYS.items()])
        kerb = f["lanes_to_the_kerb"]
        table(["The SDC against the humans beside it", "Cut-ins", "Attempts"],
              [[t, *(ratio(f["main_checks"][c][o]) for o in ("completed", "attempts"))] for c, t in CHECKS.items()] + [[t, *(ratio(kerb[o][k]) for o in ("completed", "attempts"))] for k, t in KERB.items()])
        table(["Lanes between it and the kerb, share of the rows", *LANES.values()], [[t, *(dec(kerb["lanes"][g][k]) for k in LANES)] for g, t in (("sdc", "the SDC"), ("hdv", "humans beside it"))])


if __name__ == "__main__":
    main(sys.argv[1:])
