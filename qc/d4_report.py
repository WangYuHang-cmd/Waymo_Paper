"""The results of deviation D4 (confirmation part) or V2 (validation split) as Markdown tables for docs/, from the committed JSON.

    python qc/d4_report.py confirm D4          # or: validation V2;  dev -
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal

from womdcut import paths

DESIGNS = {"beside_sdc": "**humans beside it, in another lane, within 15 m**", "beside_10_m": "within 10 m", "beside_20_m": "within 20 m",
           "beside_30_m": "within 30 m", "beside_not_from_the_sdcs_lane": "within 15 m, no cutters from the SDC's lane",
           "same_cutter": "the same cutter, human on its other side", "with_sdc": "all humans driving with the SDC", "all_followers": "all human followers"}
OUTCOMES = {"completed": "cut-ins", "completed_unweighted": "cut-ins, no weights", "completed_lost_twice": "cut-ins, weights squared",
            "attempts": "attempts", "attempts_reach_0.3_m": "attempts 0.3 m or more over the line"}
ESTIMATORS = {"conditional_logit": "same instant", "conditional_logit_adjusted": "same instant, more covariates", "mantel_haenszel": "H1's estimator"}
ROADS = {"outside_junctions": "Outside junctions", "all_rows": "All rows"}


def dec(v: float, nd: int = 2) -> str:
    """v to nd decimals, halves away from zero, as in the paper (figs/paper_numbers.py)."""
    return f"{Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP):f}"


def signed(v: float) -> str:
    return ("" if v < 0 else "+") + dec(v, 3)


def ratio(r: dict, events: bool = True) -> str:
    if r.get("odds_ratio") is None:
        return "no estimate"
    lo, hi = r.get("ci95") or r["ci"]
    n = next((v for k, v in r.items() if k.startswith(("events_in", "cut_ins_in", "attempts_in", "lost_rows_in"))), None) if events else None
    n = n if n is not None else {"sdc": r["events_sdc"], "hdv": r["events"] - r["events_sdc"]} if events and "events_sdc" in r else None
    return f"{dec(r['odds_ratio'])} [{dec(lo)}, {dec(hi)}]" + (f" ({n['sdc']:,} / {n['hdv']:,})" if n else "")


def slope(r: dict) -> str:
    n = f" ({r['n_sdc']:,} / {r['n_hdv']:,})"
    return "too few" + n if "estimate" not in r else f"{signed(r['estimate'])} [{signed(r['ci95'][0])}, {signed(r['ci95'][1])}]" + n


def table(head: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    print("\n".join("| " + " | ".join(r) + " |" for r in rows), end="\n\n")


def cutins(f: dict) -> None:
    x = f["post_hoc_h1_like_for_like"]
    for road, title in ROADS.items():
        print(f"### {title}\n\nHuman followers compared with the SDC; every cut-in weighted for the records that end early.\n")
        table(["Human followers", *ESTIMATORS.values()], [[t, *(ratio(x["designs"][road][d]["completed"][e]) for e in ESTIMATORS)] for d, t in DESIGNS.items()])
        table(["Outcome, humans beside it within 15 m", *ESTIMATORS.values()],
              [[t, *(ratio(x["designs"][road]["beside_sdc"][o][e]) for e in ESTIMATORS)] for o, t in OUTCOMES.items()])
        print("Control without the SDC (humans 15 to 40 m ahead of it, those in its lane against those in other lanes):",
              ratio(x["lane_control"][road]["completed"]["conditional_logit"]), "\n")
        table(["Follower, against humans beside the SDC", "Cut-ins", "Attempts"],
              [[p.replace("_", " "), *(ratio(x["by_place"][road][o][p], False) if p != "human_beside_sdc" else "1" for o in ("completed", "attempts"))]
               for p in x["by_place"][road]["completed"]])
    print("### Steps from H1 to the followers beside the SDC (H1's estimator, no weights)\n")
    names = {"all_followers": "all human followers", "with_sdc": "driving with the SDC", "beside_sdc": "beside it, in another lane"}
    table(["Rows", *names.values()], [[f"{'near rows' if r == 'near' else 'rows of H1'}, {ROADS[q].lower()}", *(ratio(x["steps"][r][q][d]) for d in names)]
                                      for r in ("registered", "near") for q in ("all_rows", "outside_junctions")])
    print("### Records\n")
    rec = x["records"]["all_rows"]
    table(["Share of the cutters still on record after", *(f"{s} s" for s in rec["seconds_shown"])],
          [[g.replace("_", " ") + ", near rows", *(f"{v:.0%}" for v in rec["still_on_record"][g]["near"])] for g in rec["rows"]])
    r = f["post_hoc_h1_records"]
    print(f"Cutter lost within 5 s: {r['share_lost_cutter']['sdc']:.0%} (SDC) against {r['share_lost_cutter']['hdv']:.0%} (human). H1 with the changes cut short "
          f"by the end of a record counted as cut-ins: {ratio(r['h1_with_crossed_lost'])}.\n")
    print("### Other checks of H1 as registered (all human followers)\n")
    a, e = f["post_hoc_h1_attempts"], f["post_hoc_h1_estimators"]
    rows = [["same target lane", f["post_hoc_h1_lane_strata"]["lane_b"]], ["same side of the move", f["post_hoc_h1_lane_strata"]["side"]],
            ["ten bands of the lag gap", f["post_hoc_h1_lane_strata"]["fine_gap"]], ["same target lane and ten bands", f["post_hoc_h1_lane_strata"]["lane_b_and_fine_gap"]],
            ["human followers with a box 4 to 6 m long", f["post_hoc_h1_follower_size"]["human_followers_4_to_6_m"]],
            ["outside junctions", f["post_hoc_h1_junction"]["outside_junctions"]], ["in junctions", f["post_hoc_h1_junction"]["in_junctions"]],
            *([t, a[k]] for k, t in (("attempts", "attempts"), ("attempts_reach_0.3_m", "attempts 0.3 m or more over the line"), ("completed", "completed attempts"),
                                     ("attempts_and_sdc_distance", "attempts, bands of the distance"), ("attempts_reach_0.3_m_and_sdc_distance", "0.3 m or more, bands of the distance"))),
            *([f"cutter {w.replace('_', ' ')}: {t}", e[w][k]] for w in ("within_60_m", "within_30_m")
              for k, t in (("within_segment", "H1's estimator"), ("matched_segments", "logistic model, segments with both kinds"), ("matched_strata", "logistic model, strata with both kinds")))]
    table(["Change to H1", "Odds ratio (cut-ins or attempts, SDC / human)"], [[t, ratio(r)] for t, r in rows])
    s = a["share_completed_of_resolved"]
    print(f"Attempts completed, among those whose end is on record: {s['sdc']:.0%} (SDC) and {s['hdv']:.0%} (human), odds ratio {ratio(a['completed_of_resolved'], False)}.\n")


def headway(f: dict) -> None:
    print("### H2 to H5 near the SDC and by completeness of the record\n")
    x = f["post_hoc_near_sdc"]
    table(["Pairs of human-driven vehicles", "H2", "H3", "H4", "H5"], [[k.replace("_", " "), *(slope(v[h]) for h in ("H2", "H3", "H4", "H5"))] for k, v in x.items() if isinstance(v, dict) and "H2" in v])
    c = f["post_hoc_complete_records"]
    table(["Follower on record", "H2", "H3", "H5"], [[k, slope(c[k]["follower_is_sdc"]["regression"]["H2_response"]), slope(c[k]["follower_is_sdc"]["regression"]["H3_f_min_after"]),
                                                      slope(c[k]["cutter_is_sdc"]["regression"]["H5_response"])] for k in ("complete", "other")])


if __name__ == "__main__":
    sample, deviation = sys.argv[1:3]
    end = "" if deviation == "-" else f".{deviation}"
    for name, show in (("cutin_checks", cutins), ("headway_recovery", headway)):
        p = paths.RESULTS / sample / f"{name}{end}.json"
        if p.exists():
            show(json.loads(p.read_text()))
