"""docs/EXTERNAL.md: the two checks outside WOMD as they came out, from the files in results/external.

    python qc/external_report.py            writes docs/EXTERNAL.md
    python qc/external_report.py --check    exit status 1 if docs/EXTERNAL.md is not what the files give

Every number is read from results/external/nuplan_h1.json, tgsim_bench.json, final_starts.jsonl and final_run_record.json (how each start ended, taken
from the logs of the job queue once both results existed). The sentences are for the outcomes obtained on 24 December 2026: the script stops if a
decision in the files is another one, so the words cannot stand beside other numbers. Sentences in quotation marks are the readings that
prereg/EXTERNAL_PLAN.md (tag prereg-v1-external) fixed before the runs. Needs the standard library and scipy.stats only.
"""
from __future__ import annotations

import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results/external", ROOT / "docs/EXTERNAL.md"
PRIMARY = "along_the_road, lanes by place and other days"
EXPECTED = {"N1": ("difference", "also_by_hand"), "attempts": ("inconclusive", "undecided"), "H2": ("equivalent", "none_of_relevant_size"),
            "H3": ("equivalent", "womds_not_left_out"), "H3 by its own track": ("difference", "other_sign"), "H4": ("inconclusive", "undecided")}
SITES = {"6a6e-vfvi": "I-90/I-94 moving (development)", "7zjf-a4zf": "I-294 L1", "tpsq-zrwa": "I-294 L2", "9uas-hf8b": "I-90/I-94 stationary"}


def reach(x: dict) -> float:
    """How many standard errors a 95% interval goes to either side: Student's t where the node has degrees of freedom, as the plan says for nuPlan."""
    return float(student.ppf(0.975, x["df"])) if x.get("df") else 1.96


def num(v: float, d: int = 2, sign: bool = False) -> str:
    """v to d decimals, halves away from zero on the stored decimal digits, as figs/paper_numbers.py rounds for the paper (0.0215 -> 0.022)."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    return ("+" if sign and q >= 0 else "") + f"{q:f}"


def ci(v: list[float], d: int = 2) -> str:
    return f"[{num(v[0], d)}, {num(v[1], d)}]"


def odds(x: dict | None) -> str:
    """An odds ratio with its 95% interval as the file has it."""
    if not x or x.get("log_odds_ratio") is None:
        return "none"
    if x.get("few"):                                                            # the plan: fewer than 15 cut-ins of a kind, numbers of cut-ins only
        return "too few"
    return f"{num(math.exp(x['log_odds_ratio']), 2)} {ci(x['ci95'])}"


def ratio(x: dict | None) -> str:
    return f"{num(x['ratio'], 2)} {ci(x['ci95'])}" if x else ""


def plain(x: dict, d: int = 3) -> str:
    """An estimate on its own scale with its 95% interval by Student's t."""
    b, h = x["estimate"], reach(x) * x["se"]
    return f"{num(b, d, True)} {ci([b - h, b + h], d)}"


def change(x: dict) -> str:
    """The ratio of an estimate with speeds (and room) held to the same estimate without them."""
    c = x["above_the_one_without"]
    return f"{num(math.exp(c['log']), 2)} {ci([math.exp(c['log'] + z * reach(x) * c['se']) for z in (-1, 1)])}"


def counts(x: dict) -> str:
    return " / ".join(f"{v:,}" for v in x["events_in_those_strata"].values())


def bench(q: dict | None) -> str:
    """An odds ratio or a factor B of s63."""
    if not q or q.get("value") is None:
        return "none"
    return f"{num(q['value'], 2)} {ci(q['ci95'])}" if "ci95" in q else f"{num(q['value'], 2)} (no interval)"


def checked(n: dict, t: dict) -> None:
    """Stops unless the decisions are the ones that the sentences below were written for."""
    q, s = n["first_question"], n["second_question"]
    found = {"N1": (q["N1"]["decision"], q["reading"]["row"]), "attempts": (n["attempts_by_the_same_rule"]["N1"]["decision"], n["attempts_by_the_same_rule"]["reading"]["row"]),
             "H2": (s["H2"]["decision"], s["H2"]["row"]), "H3": (s["H3"]["decision"], s["H3"]["row"]),
             "H3 by its own track": (s["H3"]["by_its_own_track"]["decision"], s["H3"]["by_its_own_track"]["row"]), "H4": (s["H4"]["decision"], s["H4"]["row"])}
    if found != EXPECTED:
        raise SystemExit(f"the files give other outcomes than this page was written for: {found}")
    said = t["main"]["statements"]
    if not all(said[v][k]["not_by_the_viewpoint_alone"] for v in ("womd", "published") for k in ("registered", "main")) or not all(said[h]["not_by_the_viewpoint_alone"] for h in ("H2", "H3")):
        raise SystemExit("a statement of the bench is not true in the file: this page was written for four true statements")
    held = n["taken_apart"]["at_equal_speeds_and_room"]["completed"][PRIMARY]
    c = held["above_the_one_without"]
    if c["log"] + reach(held) * c["se"] < 0:
        raise SystemExit("the ratio at equal speeds and room lies below 1: the plan then adds a sentence that this page does not have")
    if q["N1"]["inside"] or "adds" in q["reading"]:
        raise SystemExit("N1's 90% interval lies inside the bounds: the plan then adds a sentence that this page does not have")
    for name in (n, t):
        p = name["provenance"]
        if not (p["external"] == "final" and p["tag"] == "prereg-v1-external" and p["commit"] == p["tag_commit"] and not p["code_modified_since_commit"] and p["argv"] == [] and p["deviation"] is None):
            raise SystemExit("a result file is not one of the final runs from the tag")


def record(starts: list[dict], rec: dict) -> list[str]:
    """One row per start that passed the guard, with how it ended."""
    by = {r["start"]: r for r in rec["starts"]}
    if [s["start"] for s in starts] != [r["start"] for r in rec["starts"]]:
        raise SystemExit("final_run_record.json does not list the starts of final_starts.jsonl")
    out = ["| Start (EST) | Script | Ended | Peak memory, GB |", "|---|---|---|---|"]
    for s in starts:
        r = by[s["start"]]
        if r["exit_status"] == 0:
            how = f"status 0 after {num(r['minutes'], 0)} min; wrote `{s['result']}`"
        else:
            how = f"status {r['exit_status']} after {num(r['minutes'], 0)} min: {r['chunks_left']} of {r['of']} chunks left, started again"
        out.append(f"| {s['start'][:16].replace('T', ' ')} | `{s['script']}` | {how} | {num(r['peak_rss_gb_of_the_main_process'], 2)} |")
    return out


def document(n: dict, t: dict, starts: list[dict], rec: dict) -> str:
    checked(n, t)
    q, tries, second, apart, data = n["first_question"], n["attempts_by_the_same_rule"], n["second_question"], n["taken_apart"], n["data"]
    n1, said, main = q["N1"], t["main"]["statements"], t["main"]
    lv = n["by_city"]["las_vegas"]
    h2, h3, h4, own, h5 = second["H2"], second["H3"], second["H4"], second["H3"]["by_its_own_track"], n["responses"]["H5"]
    held = apart["at_equal_speeds_and_room"]["completed"][PRIMARY]
    low, high = (f(math.exp(x["log_odds_ratio"]) for k, x in n["estimators"]["completed"].items() if k != PRIMARY) for f in (min, max))
    bw, bp = said["womd"], said["published"]
    out = [f"""# The two checks outside WOMD (plan `prereg/EXTERNAL_PLAN.md`, tag `prereg-v1-external`)

Generated by `qc/external_report.py` from the files in `results/external/`. Its sentences are for the outcomes obtained, and the script stops if a
decision in the files is another one. Every estimate is in `docs/EXTERNAL_TABLES.md`.

The analyses of WOMD left two questions that WOMD cannot answer. Does the excess of cut-ins ahead of the SDC need the Waymo vehicle, or does a sensor
vehicle that a professional drives by hand show it too (nuPlan)? And how large an odds ratio does the view from one vehicle create by itself (TGSIM,
filmed from outside the traffic)? The plan for both was frozen and pushed on 24 December 2026 (commit `{n['provenance']['tag_commit'][:7]}`), before any comparison of
cut-ins or of responses between nuPlan's recording vehicle and other vehicles had been computed (on its small split mini the analysis had run with
scrambled labels only), and before the bench had been run on the 22 runs of TGSIM that were not used for development. Section 2 of the plan lists
everything that had been seen. The plan fixes how every outcome is read. Sentences in quotation marks below are its words; whatever goes beyond them
is marked as not fixed in advance.

## In short

| | Result | Outcome by the plan's rule |
|---|---|---|
| nuPlan, first question (N1): cut-ins ahead of the recording vehicle against human followers beside it in like lanes | odds ratio {odds(n1)}, p = {num(n1['p'], 4)} | a difference above 1 |
| nuPlan, H2: giving way during the cut-in | {plain(h2)} m/s² | equivalent; the 95% interval leaves out WOMD's estimate |
| nuPlan, H3: lowest acceleration after the crossing, the recording vehicle's values as if detected | {plain(h3)} m/s² | equivalent; the 95% interval holds WOMD's estimate |
| nuPlan, H4: headway opened after the crossing | {plain(h4)} s | inconclusive |
| TGSIM, T1: the factor B that the view from one vehicle puts on H1's estimator | {num(bw['registered']['B'], 2)} {ci(bw['registered']['B_ci95'])}; WOMD's {num(bw['registered']['womd'], 2)} is {bench(bw['registered']['womd_over_B'])} times it | true |
| TGSIM, T2: the same for the main comparison | {num(bw['main']['B'], 2)} {ci(bw['main']['B_ci95'])}, upper limit below WOMD's {num(bw['main']['womd'], 3)} | true |
| TGSIM, T3 and T4: what measurement alone creates in the measures of H2 and H3 | {num(said['H2']['made_by_measurement'], 3, True)} {ci(said['H2']['ci95'], 3)} and {num(said['H3']['made_by_measurement'], 3, True)} {ci(said['H3']['ci95'], 3)} m/s², against {num(said['H2']['womd'], 3)} and {num(said['H3']['womd'], 3)} in WOMD | true |

1. **The excess of cut-ins is not particular to the Waymo vehicle.** Ahead of nuPlan's recording vehicle, which professionals drive by hand, the odds
   of a cut-in were {odds(n1)} times those ahead of the human followers beside it in like lanes. WOMD's counterpart is {odds(q['over_womd']['womd'])}; the
   ratio of the two is {ratio(q['over_womd'])}, an estimate, not a test. The plan's reading: "{q['reading']['text']}". The five forms of
   the estimator that the plan did not choose give {num(low, 2)} to {num(high, 2)} with intervals that hold 1 (secondary).
2. **The response of H2 did not come out for the hand-driven vehicle.** "{h2['text']}". The plan does not read the difference between the two datasets
   as an effect of automated driving. On H3 these data do not tell, and H4 is undecided.
3. **The view from one vehicle did not by itself produce the results on the filmed highways.** All four statements are true in the view that decides
   (`womd`), and the harsher view (`published`) gives the same answers on T1 and T2. The view does raise both odds ratios, and T2 holds by a small
   margin (section TGSIM).

## How the runs went

Both scripts were run from one checkout of the tag (`{n['provenance']['commit'][:7]}`), without arguments, with the inputs of `prereg/data_manifest_external.json` (compared before
the first start and again after the last; `scripts/s64_external_manifest.py`), through the job queue of the machine. The plan (section 5, step 5) asks
for every start that passed the guard, with how it ended:

""" + "\n".join(record(starts, rec)) + f"""

`s62_nuplan_h1.py` wrote its result at its first start. `s63_tgsim_bench.py` works for a fixed time at each start, keeps the chunks that are done and
ends with status 1 while chunks are left; the plan foresees that it "is started again until no chunk is left". Its {rec['chunks_computed']} chunks were computed once
each{'' if not rec['chunks_computed_twice'] else ' (except ' + ', '.join(rec['chunks_computed_twice']) + ')'}; the starts that ended with status 1 printed the names of their chunks and no estimate. No start was refused, stopped for memory or killed, and none
ended with an error; no log holds a traceback or a warning. No result file and no log was opened before both result files existed: the helper
that made the starts showed return codes and file sizes only. The two result files were committed
as written, in the checkout of the tag, before anything was derived from them (commit 989429a), and `results/external/final_run_record.json` holds the
table above. Software as at the freeze (the files list no change): Python {n['provenance']['software']['python']}, numpy {n['provenance']['software']['numpy']}, pandas {n['provenance']['software']['pandas']}, scipy {n['provenance']['software']['scipy']}, statsmodels {n['provenance']['software']['statsmodels']}.

## nuPlan: a sensor vehicle driven by hand

**Data.** nuPlan v1.1, splits val and test without the {data['logs_left_out']} logs that mini also contains: {data['logs']:,} logs of {data['drives']} drives, cut into {data['segments']:,} segments of 20 s
({num(data['hours'], 1)} h), {data['days_of_a_vehicle']} days of one vehicle, {data['stretches_of_road']} stretches of road. {data['segments_by_city']['las_vegas']:,} of the segments are in Las Vegas, and so are {lv['events_in_those_strata']['sdc']} of the {n1['events_in_those_strata']['sdc']} cut-ins ahead of
the recording vehicle that enter the first question. As the plan says, "the result is one about this fleet in Las Vegas". The train split was not
used and will not be added.

### First question: do drivers cut in more ahead of the recording vehicle than ahead of the human drivers beside it?

The estimator, chosen on mini without the recording vehicle's outcomes, is `{q['estimate']}`: the human followers at all places along the road in one
model, with the number of lanes to the kerb and the cut-ins into the same lane on other days held constant. One two-sided test at the level 0.05;
"equivalent" if not different and the 90% interval lies inside 0.80 to 1.25. Standard errors over the day of one vehicle and the stretch of road,
Student's t with {n1['df']} degrees of freedom. Cut-ins: ahead of the recording vehicle / of the human followers beside it / of human followers elsewhere.

| | Odds ratio [95%] | 90% interval | p | Cut-ins | Outcome | Over WOMD's counterpart | Over the mean of WOMD's two samples |
|---|---|---|---|---|---|---|---|
| **N1**, completed cut-ins | {odds(n1)} | {ci(n1['ci90'])} | {num(n1['p'], 4)} | {counts(n1)} | {n1['decision']} | {ratio(q['over_womd'])} | {ratio(q['over_both_womd_samples'])} |
| attempts (secondary) | {odds(tries['N1'])} | {ci(tries['N1']['ci90'])} | {num(tries['N1']['p'], 3)} | {counts(tries['N1'])} | {tries['N1']['decision']} | {ratio(tries['over_womd'])} | {ratio(tries['over_both_womd_samples'])} |

Reading fixed in advance for a difference above 1: "{q['reading']['text']}".

What belongs to this reading by the plan:

- The 90% interval does not lie inside 0.80 to 1.25, so the sentence on a difference smaller than the smallest relevant one is not added.
- The ratio to WOMD's counterpart ({odds(q['over_womd']['womd'])}, the form `by_place` on the confirmation part) "is an estimate with a 95% interval, not a test, and 'not
  different from WOMD' is not used as a finding".
- For attempts the rule gives another outcome ("{tries['reading']['text']}"). They are secondary: "If the two disagree, N1 decides."
- What else goes into it: nuPlan's web page says that its operators were told to drive "safely, confidently and assertively", its paper "to use a
  natural driving style and drive safely" (arXiv 2403.04133); they drove by hand towards a goal on routes known beforehand. "An assertive driver may
  be cut in on less than the average human follower, and one who slows down near a goal more, so the way they drive may hide an effect of the look or
  the viewpoint or add to it. The cities, roads and label pipelines differ too. WOMD's segments were selected for interactions; no selection for
  interactions is documented for nuPlan".
- What the cut-ins of other days cannot tell: every cut-in that this covariate counts was seen from the recording vehicle, which keeps to its lanes.
  The covariate "cannot tell a lane that drivers like from one into which the ego draws them", and a part of such an effect is taken out of the
  vehicle's own. Without the covariate the estimate has the opposite fault (a liking for its lanes counts as its effect); that estimate is
  {odds(n['estimators']['completed']['along_the_road, lanes by place'])} here (table below).

### Its other versions and its parts (secondary, no correction for multiple tests)

The six estimators of `womdcut/beside.py`; the first is the main comparison of deviation D4 on WOMD. Ratios to WOMD's estimate of the same form
(confirmation part) where one exists.

| Estimator | Completed cut-ins | Cut-ins | Over WOMD's | Attempts | Over WOMD's |
|---|---|---|---|---|---|"""]
    for k, x in n["estimators"]["completed"].items():
        a = n["estimators"]["attempts"][k]
        out.append(f"| {k}{' (**N1**)' if k == PRIMARY else ''} | {odds(x)} | {counts(x)} | {ratio(x.get('over_womd'))} | {odds(a)} | {ratio(a.get('over_womd'))} |")
    out += ["", f"""Only the estimator of the first question has an interval above 1 for completed cut-ins; the five forms that were not chosen lie between
{num(low, 2)} and {num(high, 2)} with intervals that hold 1. The plan chose the form before the run, on mini and in simulated studies, because with lanes
that are liked for themselves "it is centred at the true value and scatters least"; the others are given whatever they show.

**How the vehicle is driven** (plan, secondary 3). At the instants with a cut-in or an attempt ahead of any follower, the recording vehicle drove at
{num(apart['how_the_ego_drives']['speed_m_s']['reference'], 2)} m/s and the vehicles beside it at {num(apart['how_the_ego_drives']['speed_m_s']['beside_it'], 2)} m/s (difference {num(apart['how_the_ego_drives']['speed_m_s']['difference'], 2, True)} {ci(apart['how_the_ego_drives']['speed_m_s']['ci95'])}); the room to the vehicle ahead was {num(apart['how_the_ego_drives']['gap_ahead_m']['reference'], 1)} against {num(apart['how_the_ego_drives']['gap_ahead_m']['beside_it'], 1)} m
(difference {num(apart['how_the_ego_drives']['gap_ahead_m']['difference'], 1, True)} {ci(apart['how_the_ego_drives']['gap_ahead_m']['ci95'], 1)}), the headway {num(apart['how_the_ego_drives']['headway_s']['reference'], 2)} against {num(apart['how_the_ego_drives']['headway_s']['beside_it'], 2)} s. With these held constant:

| Estimator | Held constant | Completed cut-ins | Times the one without them | Attempts | Times the one without them |
|---|---|---|---|---|---|"""]
    for k, words in (("at_equal_speeds", "speeds"), ("at_equal_speeds_and_room", "speeds and room")):
        for est, x in apart[k]["completed"].items():
            a = apart[k]["attempts"][est]
            out.append(f"| {est} | {words} | {odds(x)} | {change(x)} | {odds(a)} | {change(a)} |")
    out += ["", f"""The plan reads the version with the room, and only a fall: "If N1 is a difference above 1 and the ratio of the estimate at equal speeds and room to it
lies below 1 (95% interval), the paper adds that the speed at which the vehicle is driven and the room ahead of it may account for a part of the
excess or for all of it ...; otherwise it gives the numbers without that sentence." The ratio is {change(held)}; its interval does not lie below 1, so the
sentence is not added. Nothing is read from the excess that is left ({odds(held)}), because holding the room can itself make one.

**Parts** (the estimator of N1 in each).

| Part | Odds ratio [95%] | Cut-ins |
|---|---|---|"""]
    names = {"below_8_m_s": "cutter slower than 8 m/s", "8_to_15_m_s": "cutter at 8 to 15 m/s", "above_15_m_s": "cutter faster than 15 m/s", "below_5_m": "lag gap below 5 m",
             "5_to_10_m": "lag gap 5 to 10 m", "10_to_20_m": "lag gap 10 to 20 m", "20_to_40_m": "lag gap 20 to 40 m", "above_40_m": "lag gap above 40 m"}
    for group in ("cutter_speed", "lag_gap"):
        for k, x in apart["by_band"][group].items():
            out.append(f"| {names[k]} | {odds(x)} | {counts(x)} |")
    for k, words in (("followers_of_a_cars_length", "followers 4 to 6 m long alone"), ("boxes_late", "the lateness of the released boxes corrected"),
                     ("without_segments_where_cars_met", "without the segments in which two recording vehicles met"),
                     ("drives_that_met_as_one", "errors over drives, those of vehicles that met taken as one")):
        out.append(f"| {words} | {odds(apart[k])} | {counts(apart[k])} |")
    for city in ("las_vegas", "boston", "singapore", "pittsburgh"):
        x = n["by_city"][city]
        out.append(f"| {city.replace('_', ' ').title()} alone | {odds(x)} | {counts(x)} |")
    day, stretch = apart["without_one_day_of_a_vehicle"], apart["without_one_stretch"]
    lane = n["lane"]["together"]["ahead"]["map"]
    out += ["", f"""Without any one of the {day['units']} days of a vehicle that hold a cut-in the odds ratio lies between {num(math.exp(day['smallest']['log_odds_ratio']), 2)} and {num(math.exp(day['largest']['log_odds_ratio']), 2)}, without any one of the
{stretch['units']} stretches of road between {num(math.exp(stretch['smallest']['log_odds_ratio']), 2)} and {num(math.exp(stretch['largest']['log_odds_ratio']), 2)}. Outside Las Vegas the cut-ins are too few for an estimate of any use, as the plan foresaw.

**The lane model of deviation D5** (plan, secondary 5; a human follower 15 to 60 m ahead of the recording vehicle in its lane against one in the lane
of a vehicle beside it, and the vehicle against a human follower in its lane):

| | Completed cut-ins | Over WOMD's | Attempts | Over WOMD's |
|---|---|---|---|---|"""]
    for k, words in (("lane", "`lane`: a human in its lane against one in a neighbour's"), ("beyond_the_lane", "`beyond_the_lane`: the vehicle against a human in its lane"),
                     ("sdc_vs_beside", "the vehicle against a human beside it")):
        c, a = lane["completed"][k], lane["attempts"][k]
        out.append(f"| {words} | {odds(c)} | {ratio(c.get('over_womd'))} | {odds(a)} | {ratio(a.get('over_womd'))} |")
    reg = n["registered"]
    alike = n["lane"]["main"]["completed"]
    out += ["", f"""Read as in D5: `beyond_the_lane` is not above 1 (95% interval) and `lane` is not either, so "these data do not tell the two apart". By the plan this
"changes nothing in the reading of N1". On WOMD's confirmation part `lane` is 1.52 [1.19, 1.94] and `beyond_the_lane` 0.88 [0.64, 1.21].

The intervals of this model, of H1 as registered below and of the responses near the recording vehicle use errors over the days of each vehicle
alone and the normal distribution (the bootstrap for H1), as on WOMD and as the plan fixes for them (secondary 5, 6 and 8). They are narrower than
those of the first question, which also allow for stretches of road that are passed again and again: the main comparison of deviation D4,
{odds(n['estimators']['completed']['beside']).split(' ')[0]} here, has {ci(n['estimators']['completed']['beside']['ci95'])} by the errors of the first question (table of the six estimators) and {ci(alike['ci95'])} by these.

**H1 as registered for WOMD** (all followers, with junctions; secondary 6): {num(math.exp(reg['log_odds_ratio']), 2)} {ci(reg['ci95'])} from {reg['events_in_those_strata']['sdc']:,} and {reg['events_in_those_strata']['hdv']:,} cut-ins, {ratio(reg['over_womd'])} times WOMD's.
This estimator is raised by uneven recording on WOMD (deviation D4) and in the bench below, so it is no evidence of an excess here either.

### Second question: do the responses of H2 to H4 come out for the recording vehicle as well?

The models of `scripts/s50_confirmatory.py`, the recording vehicle against human followers after a cut-in; Holm's correction over the three two-sided
tests; "equivalent" if not different and the 90% interval lies within 0.10 m/s² (H2, H3) or 0.10 s (H4) of 0. Intervals by Student's t.

| | Estimate [95%] | 90% interval | Corrected p | Outcome | WOMD | Difference from WOMD [95%] | Events (vehicle / human) |
|---|---|---|---|---|---|---|---|"""]
    womd = {"H2": said["H2"]["womd"], "H3": said["H3"]["womd"]}
    for h, x, unit in (("H2", h2, "m/s²"), ("H3, values as if detected", h3, "m/s²"), ("H3 by its own track", own, "m/s²"), ("H4", h4, "s")):
        key = h[:2]
        m, r = x["minus_womd"], n["responses"][key]
        w = x["estimate"] - m["estimate"]
        out.append(f"| {h}, {unit} | {plain(x)} | {ci(x['ci90'], 3)} | {num(x['p_holm'], 3)} | {x['decision']} | {num(w, 3, True)} | {num(m['estimate'], 3, True)} {ci(m['ci95'], 3)} | {r['n_sdc']:,} / {r['n_hdv']:,} |")
    det = h3["detection"]
    out += ["", f"""- H2: "{h2['text']}".
- H3: "{h3['text']}". The plan decides H3 with the recording vehicle's values changed to what they would have been, had it been detected like the
  others, because noise lowers a lowest acceleration and only this vehicle has an exact track (mean change {num(det['mean_change'], 3, True)} m/s², measured on recording
  vehicles that others of them detected). The two versions lead to different rows, so the plan's addition applies: "{h3['adds']}".
- H4: "{h4['text']}".

The differences from WOMD's estimates are given, not tested, and by the plan "not read as an effect of automated driving". Neither difference for H3 is
clean, because detection works in opposite directions in the two datasets.

**H5** (human followers when the recording vehicle changes lanes; secondary 8, outside Holm's correction): {plain(h5)} m/s² ({h5['n_sdc']:,} / {h5['n_hdv']:,} events),
{num(h5['minus_womd']['estimate'], 3, True)} {ci(h5['minus_womd']['ci95'], 3)} from WOMD's estimate. Against the pairs of human-driven vehicles whose follower is within 15, 30 and 45 m of the recording vehicle,
H2 is {', '.join(f"{num(n['responses_near_the_ego'][k]['H2']['estimate'], 3, True)} {ci(n['responses_near_the_ego'][k]['H2']['ci95'], 3)}" for k in ('within_15_m', 'within_30_m', 'within_45_m'))} (errors over the days of each vehicle alone, normal distribution).

## TGSIM: how large an excess can the viewpoint create?

Every vehicle is filmed from outside, and an ordinary human-driven car takes the part of the SDC. The same 20 s are analysed as filmed and as that
car would have recorded them; B is the odds ratio of the second analysis over that of the first. The result comes from the 22 runs of three sites that
were not used for development: {main['windows']:,} windows around {main['cars']:,} cars. The view `womd` decides (vehicles within 78 m, errors that grow with distance,
records that break off or start late as often as WOMD's at the same distance); `published` is a harsher case and decides nothing.

| Statement | View | WOMD's estimate | B [95%] | WOMD's over B [95%] | By the plan's rule |
|---|---|---|---|---|---|"""]
    yes = {True: "true", False: "false (not shown)"}
    for name, k in (("T1, estimator of H1 among vehicles that drive with the SDC", "registered"), ("T2, main comparison", "main")):
        for view in ("womd", "published"):
            x = said[view][k]
            out.append(f"| {name} | `{view}` | {num(x['womd'], 3)} | {num(x['B'], 2)} {ci(x['B_ci95'])} | {bench(x['womd_over_B'])} | {yes[x['not_by_the_viewpoint_alone']]} |")
    for name, h in (("T3, H2", "H2"), ("T4, H3", "H3")):
        x = said[h]
        out.append(f"| {name} | `womd` | {num(x['womd'], 3, True)} m/s² | measurement alone creates {num(x['made_by_measurement'], 3, True)} {ci(x['ci95'], 3)} m/s² | | {yes[x['not_by_the_viewpoint_alone']]} |")
    b2 = bw["main"]
    out += ["", f"""The plan's sentence for four true statements: "losses and errors like those of WOMD's records do not by themselves produce the registered odds ratio
among vehicles that drive with the SDC", "nor that of the main comparison", "nor the differences of H2 and H3". `published` gives the same answer as
`womd` on T1 and T2, so nothing is added for it. What measurement alone creates in the measures of H2 and H3 has the sign opposite to WOMD's
differences.

Two things a reader should know beside the statements; neither is a reading that the plan fixed:

- **The view from one vehicle raises both odds ratios.** B is above 1 for H1's estimator ({num(bw['registered']['B'], 2)} {ci(bw['registered']['B_ci95'])}) and for the main comparison ({num(b2['B'], 2)} {ci(b2['B_ci95'])}):
  on these runs an ordinary car, recorded as WOMD records, appears to be cut in on more often than as filmed.
- **T2 holds by a small margin and treats WOMD's estimate as exact.** The upper limit of B, {num(b2['B_ci95'][1], 3)}, is below WOMD's {num(b2['womd'], 3)} (in `published` {num(bp['main']['B_ci95'][1], 3)}). With the
  error of WOMD's own estimate, {num(b2['womd'], 3)} is {bench(b2['womd_over_B'])} times B, an interval that holds 1: that the main comparison on WOMD exceeds what
  such recording creates is not shown at this level once both errors count. The plan uses no factor B to correct an estimate of WOMD (highways in
  one direction against city streets), so this ratio is no corrected estimate. The plan itself warns that few blocks carry the variance, "so these
  intervals are still somewhat too narrow".

By site, in the view `womd` (odds ratio of the reference as recorded, and B; completed cut-ins ahead of the reference / of the human followers as
filmed):

| Runs | H1's estimator | B | Main comparison | B | Cut-ins of the main comparison as filmed |
|---|---|---|---|---|---|"""]
    sets = [("the 22 unseen runs (the result)", main)] + [(f"{SITES.get(k, k)} (`{k}`)" if k != "all_sites" else "all four sites", v) for k, v in t["other_sets"].items()]
    for name, o in sets:
        r, m = o["odds_ratios"]["womd"]["registered"]["completed_unweighted"], o["odds_ratios"]["womd"]["beside_sdc"]["completed"]
        filmed = o["odds_ratios"]["complete"]["beside_sdc"]["completed"]["events"]
        out.append(f"| {name} | {bench(r['odds_ratio'])} | {bench(r.get('B'))} | {bench(m['odds_ratio'])} | {bench(m.get('B'))} | {filmed[0]:g} / {filmed[1]:g} |")
    big = t["other_sets"]["9uas-hf8b"]["odds_ratios"]["complete"]["beside_sdc"]["completed"]["events"][0]
    allf = main["odds_ratios"]["complete"]["beside_sdc"]["completed"]["events"][0]
    out += ["", f"""{big:g} of the {allf:g} completed cut-ins ahead of the reference in the main comparison come from the one run of the site I-90/I-94 stationary, so the result
rests mostly on that run. As filmed, the reference is an ordinary car: its odds ratios are {bench(main['odds_ratios']['complete']['registered']['completed_unweighted']['odds_ratio'])} (H1's estimator) and {bench(main['odds_ratios']['complete']['beside_sdc']['completed']['odds_ratio'])} (main
comparison).

Limits, from the plan: the losses of `womd` depend on distance only, while WOMD loses cutters ahead of human followers somewhat more often than ahead
of the SDC at equal distance; these are highways in one direction without junctions, and no factor B is used to correct an estimate of WOMD for city
streets; and "the bench shows how large an effect of recording is in simulated views, not that none is left in WOMD".

## What follows for the paper

- The abstract, the results and the conclusion say that drivers also cut in more readily ahead of a sensor vehicle driven by hand in Las Vegas, and
  that the excess on WOMD is therefore no evidence about the Waymo vehicle in particular. The look of a sensor vehicle, what is left of the viewpoint
  or of a liking for its lanes, professional driving and the labels are named as what can produce it; none of them is shown to do so.
- H2 is reported as not produced by being a recording vehicle with a professional driver; H3 as not told apart, with the sentence on its own track;
  H4 without a statement.
- The bench is reported with its four statements, with both factors B and with the limits above.
- The run record above is the public list of the starts.

## Data and terms

nuPlan v1.1 is available under CC BY-NC-SA 4.0 and the Motional Dataset Terms, for non-commercial use. nuPlan was accessed on 2026-12-21 (mini, maps)
and 2026-12-22 (val, test) from https://registry.opendata.aws/motional-nuplan. The Third Generation Simulation Data (TGSIM; U.S. Department of
Transportation, Federal Highway Administration, public domain) were accessed on 2026-12-21: I-294 L1 (https://doi.org/10.21949/1404217), I-294 L2
(https://doi.org/10.21949/1404224) and I-90/I-94 stationary (https://doi.org/10.21949/1404218) for the result, I-90/I-94 moving
(https://doi.org/10.21949/1404212) for development. No raw or derived trajectory data of either dataset is in this repository; what is given are
aggregate results. Neither provider endorses this work."""]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    n, t, rec = (json.loads((RESULTS / f).read_text()) for f in ("nuplan_h1.json", "tgsim_bench.json", "final_run_record.json"))
    starts = [json.loads(x) for x in (RESULTS / "final_starts.jsonl").read_text().splitlines() if x.strip()]
    text = document(n, t, starts, rec)
    if "--check" in argv:
        same = OUT.exists() and OUT.read_text() == text
        print("docs/EXTERNAL.md is what the files give" if same else "docs/EXTERNAL.md is NOT what the files give")
        return 0 if same else 1
    OUT.write_text(text)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
