"""Every number of the manuscript: read once from the committed results, formatted once, with its source.

    python figs/paper_numbers.py              # write figs/numbers.json and, where paper/ exists, paper/numbers.tex
    python figs/paper_numbers.py --check      # recompute; exit 1 if one of the two files differs from the results
    python figs/paper_numbers.py --list H1.c  # print the entries whose key starts with H1.c

figs/numbers.json maps key -> {value, text, source}: `value` as stored in results/, `text` the LaTeX string, `source`
the JSON pointer (results/file.json#/path/to/value; csv: results/file.csv#row/column) or, for arithmetic on stored
values, "derived: ..." with its inputs. paper/numbers.tex defines \\nv{key}, which prints the text (usable in text and
in math mode) or ??key?? for a key that does not exist.

Keys are dotted, <subject>.<sample>.<detail>, sample = conf (confirmation part), val (validation split) or dev
(development subset). sdc / hdv = the group with the SDC / with a human-driven vehicle in its place, diff = SDC - human.
  H1.S.or  H2.S.b ... H5.S.b   the family: estimate, ci, lo, hi, ci90, p, pholm, decision, nsdc, nhdv (H1: nseg, others: abs);
                               the same under H1.S.drive (intervals by drive) and H1.S.indep (independent segments)
  H1.S.<option>                atmostone, pooled, onemined, within30, withpairs: or, ci, nsdc, nhdv
  H1.S.<extra strata>          dist, room, ownthw, distroom, allthree (post hoc): or, ci, nsdc, nhdv
  H1.S.onsets|informative|over20|upto10|rate|hours.sdc  size and composition of H1's rows
  H4.S.front                   H4 with the SDC's front moved back by 0.3 m
  crit.H1                      replication criterion: same, inside, met; null (chance to meet it without any effect),
                               seratio (standard error, validation / confirmation)
  logit.S.<rows>               covariate-adjusted logistic model: near60, near30, near60nolead (neither mined; ...all
                               for every mining status); all, nopair, neither, nocentre, stillf (any distance; .direct)
  ladder.S.all|near|neither|both  within-segment odds ratios of the restrictions
  gap.S.neither|all.<band>     0to5, 5to10, 10to20, 20to40, over40: or, ci, nsdc, nhdv, cutsdc, cuthdv, ratesdc, ratehdv
  det.S.<distance>             0to30, 30to60, 60to100 m from the SDC, human followers: rate, or, ci, n
  mine.S, ident.S              mining shares of cut-ins and events; the follower at the crossing is still F
  bal.S                        covariates of H1's rows by follower (post hoc): mean, sd, smd
  resp.S.b2|b3|b4.<measure>.<mining>   response, before, during, fmin, cmin: sdc, hdv, diff, ci, nsdc, nhdv; reg.b, reg.ci
  dv.S, onset.S                follower's speed change from onset to crossing; medians at the onset
  thw.S.before|0|1|3|5, open.S, regain3.S, regain5.S   headway of F to the cutter, by mining status
  curve.S.b4acc|b4thw|b2acc    event-time curves (post hoc): sdc, hdv, diff at tm4.0 ... t5.0, peak of the difference
  like.S.<road>.<design>       H1 between followers recorded alike (post hoc, deviation D4), the logit within the instant: or, ci, lo,
                               hi, nsdc, nhdv; road = out (outside junctions), all (all rows); design = beside (like.S.out.beside is
                               the main comparison; also p, ci90, reading, and like.both.out.beside, the mean over conf and val),
                               beside10|20|30, notlane (no cutters from the SDC's lane),
                               cutter (the same cutter), along, every, lane (control: the SDC's lane without the SDC; and
                               like.S.out.beside.overlane, the main comparison divided by this control; like.S.out.beside.fromlane, the
                               cut-ins ahead of those beside the SDC by cutters that leave its lane; like.conf.out.beside.excess,
                               the share of cut-ins ahead of the SDC beyond the rate beside it: also .lo, .hi); .plain without
                               weights, .twice weights squared, .try attempts, .reach those 0.3 m or more over the line; then .adj with
                               the covariates of the hazard model, .mh Mantel-Haenszel in H1's strata
  step.S.<road>.registered|near.every|along|beside   H1 on fewer rows and followers, every cut-in counted once
  place.S.<road>.<place>       odds against the human followers beside the SDC: sdc, own (in its lane, within 15 m), back15|30|45,
                               front15|30|45; .try attempts
  lane.S.<ratio>               the lane told from the SDC (post hoc, deviation D5; womdcut/lane_match.py), one model of the followers beside the SDC
                               and 15 to 60 m ahead of it: own (a human follower in the SDC's lane against one in a neighbour's), beyond (the
                               SDC against a human follower in its lane), total (their product): or, ci, ci90, p; .try attempts, .plain without
                               weights, .place lanes told by the distance across the SDC's heading; lane.S.n.sdc|own|next|third, the
                               cut-ins behind them; lane.S.both... the same with the followers 15 to 45 m behind the SDC as well
  lane.S.pair.<range>.next|others   by pairs: the SDC's lane against a neighbour's or all others; range = near (15-40 m ahead), ahead (15-60 m),
                               behind (15-45 m): or, ci; .rest, the main comparison over it
  lane.S.adj|own15|bydist|fresh|calm.<ratio>   variants of it: more covariates; followers in the SDC's lane within 15 m of it as well; the factor of
                               the lane apart for 15-30 m and 30-60 m (.far); without cutters that have been behind the SDC; the neighbours'
                               lanes told without the vehicles that may be about to leave them: or, ci; .try attempts
  lane.S.check.drive|apart|jack|one     the main comparison of D4 with standard errors over drives, on the independent segments (one per drive),
                               by a jackknife that estimates the weights anew, and with one segment left out at a time: or, ci
  kerb.S.beside|along          D4's main comparison, and the same with the human followers at all places along the road, with (.lanes; along:
                               .byplace) and without the number of lanes to the kerb held constant (womdcut/beside.py): or, ci, nsdc,
                               nbeside, nelse; .try attempts; kerb.S.rows.sdc|hdv.none|one|two|more  share of the rows by lanes to the kerb
  street.S.n|others|largest    stretches of street of 250 m (post hoc, deviations D6 and V4; s65): how many, how many other segments of the sample a segment
                               shares its own with, the largest; street.S.grow.<k>, the standard error over them against the one over segments
                               (.least and .most of H1 to H5; street.S.grow<m>.<k> with squares of another size, <m> m),
                               and street.S.<k>.ci, the interval with the larger of the two: k = H1..H5, main (D4's comparison), place (by place), own, beyond,
                               total (D5); .try attempts
  left.S.<rows>.<held>         what is left of the excess ahead of the SDC (womdcut/other_trips.py), with the largest of the errors over segments and over
                               these stretches: rows = main, place, and own, beyond, total (D5's ratios); held = none, lane (main and place: the SDC's
                               lane ahead and behind), habit, speed, room, hspeed (habit and speed), drive (speed and room), all, curves (all, as curves),
                               classes (of the habit): or, ci, and .change.or, .change.ci against `lane` (D5: `none`); .try attempts; left.S.place.<held>.with|
                               without, the SDC with a human beside it, and with none; held = lane, all; left.S.case.main|place|own, the letter of the reading
  shared.S.share|median        segments of the confirmation part on a stretch of 250 m that also holds segments of the development subset, and of how many
  habit.S.sdc|beside|else      the lane on other trips: share (of the trips past the place in the lane), others (median number of trips), none (share of
                               rows without one); habit.S.slope.or, .ci, habit.S.class0..3, how well it tells the lane of the SDC
  manner.S.speed|room|nobody|known   how the SDC drives beside human followers, over all instants with both: m/s; m to the vehicle ahead, none within
                               100 m counted as 100; share with nobody on record there; m where both have somebody: sdc, beside, less (beside it
                               less the SDC), ci; manner.S.total|direct, D4's main comparison with the covariates of the registered models
  yard.sdc|human|beside|cutter   D4's control with others in the place of the SDC (s55, development subset): the SDC itself, every human
                               driver, those beside the SDC, those with a possible cutter of their own: or, ci, nin, nout; .try attempts
  yard.speed|room.sdc|ahead    m/s, and m of recorded room ahead of the cutter, at the instants with both kinds: the SDC (own) and the vehicles
                               beside it (other); the human followers 15 to 60 m ahead in its lane (own) and in a neighbour's (other); less
  lsim.<traffic>.<estimate>    simulated traffic in which nobody knows the SDC (s56): main, control, own, beyond, total, and behind.own, ... with
                               the followers behind it; speed the SDC's against everybody's; lsim.se.least|most the errors of those shown
  hsim.<traffic>.<estimate>.<held>   the same traffic with none, speed, room, or both held constant (s66): main, place, own, beyond, total
  kept.S.<follower>.t1 ... t6  share of the cutters of H1's rows still on record; .near those expected to stay within 60 m; .line after
                               they touched the line, and n; follower = sdc, beside, along, other
  weight.S.<follower>          mean, max of a cut-in's weight outside junctions (.try: an attempt's); need, median length of record it takes
  near.S.<limit>.H2 ... H5     against pairs of human-driven vehicles within 15, 30, 45 m of the SDC, or all: b, ci, nsdc, nhdv
  more.S.<check>               the other checks of D4 on H1 as registered: lane, side, bands, lanebands (further strata), carsize,
                               outside, inside (junctions), try, reach, done, trydist, reachdist (attempts; done: completed ones),
                               completion (attempts that end completed; .sdc, .hdv the shares), lost (a cutter's record ends within
                               5 s; shares), lostcounted (changes cut short by the end of a record count as cut-ins),
                               m30, m60.mh|segments|strata (both estimators within 30 and 60 m on the same rows): or, ci, nsdc, nhdv
  more.S.full|other.H2 ...     H2, H3, H5 for followers on record throughout, and for the others: b, ci, nsdc, nhdv
  n.S, seg.S, overlap, stitch, ooi, data, box    counts
  like.nu, step.nu, place.nu, kept.nu, weight.nu, near.nu, lane.nu, kerb.nu    nuPlan (s62, the frozen external plan): as above, with the hand-driven
                               ego in the place of the SDC (sdc) and human followers (hdv); .over the ratio to WOMD's confirmation part:
                               or, ci. An odds ratio from fewer than 15 cut-ins of a kind is left out, its counts are there
  nu.N1                        the first question of the external plan: or, ci, ci90, p, decision, nsdc, nbeside, nelse; .over its ratio to WOMD's
                               counterpart (.womd; .over.street.ci with D6's larger error of it), .both to the mean of WOMD's two samples; nu.reading the row of the plan's table;
                               nu.N1.try, nu.reading.try the same for attempts
  nu.H1 ... nu.H5              H1 to H5 as registered for WOMD, on nuPlan: or | b, ci, nsdc, nhdv; .over or .minus: beside WOMD's; H2 to H4, the
                               second question: also ci90, pholm, decision, reading; H3 with the ego detected like the others, nu.H3.own by its own
                               track, nu.H3.detect how much lower its values come out as if detected; twice.<distance or direction>.b what detection does to H3's measure (s58), twice.rough.1 ... 9.b by the
                               roughness of the track, twice.response.b to H2's; check.* the correction on followers with a known answer
                               (qc/nuplan_detection_check.py): cases, does (what detection does to them), left (what the correction leaves), place (what
                               one by distance would): min, max; check.rougher the tracks of mini's followers against those of recording cars
  design                       the design of nuPlan's first question on mini (s57): rows.sdc|hdv.<lanes to the kerb>, odds.<lanes> among human
                               followers, alone(.place) D4's comparison if the ego had no effect; single: the first question without the
                               cut-ins of other days, if the ego had no effect and they told the truth; gain(.try) of the log likelihood by the
                               cut-ins of other days, .chance the same by chance; simulated studies with single lanes that are liked for
                               themselves: se, covers (the interval a true 1), equivalent (a true 1), found (a true 1.33); .rare with fewer
                               cut-ins, .best with lanes liked by their place alone, .squares with classes of lane liked by squares; .without the
                               cut-ins of other days;
                               side.rows.sdc|hdv.<lanes>, side.alone(.place) as the first two on WOMD's development subset
                               (qc/external_side_numbers.py)
  nu.apart.<part>              the first question with followers of a car's length (carsize), the boxes put right in time (late), without the
                               segments where recording cars met (nevermet), errors over the drives, theirs as one (metasone), without
                               one day of a vehicle or one stretch of road (oneday., onestretch.smallest, .largest); nu.speed.<band>,
                               nu.gap.<band>, nu.city.<city>: or, ci, nsdc, nbeside, nelse; nu.pace(.without|.beside)(.try) with the speeds of
                               follower and cutter held, nu.manner(...) with these and the room ahead of the follower: also .change.or, .change.ci;
                               nu.se.days|stretches(.refit) N1's standard error over one kind of unit, by the jackknife and by complete refits;
                               nu.met.clusters|largest the clusters of the errors over drives in Las Vegas and the share of the largest
  nu.drives.speed|room|headway how the ego drives against those beside it: sdc, hdv, diff, ci; nu.n.*, nu.rows|hours|onsets|rate|completion.*
  tg.<setting>.<design>        TGSIM (s63): ordinary cars in the place of the SDC, everyone else recorded as such a car would see
                               them; setting = complete, range, womd, published; design = registered, beside, every, notlane,
                               cutter, lane, with .plain without weights and .try attempts: or, ci; .B the factor by which the
                               setting changes the odds ratio: or, ci; .kept the share of a planted effect that is kept;
                               tg.all|dev|one.<setting>.registered|beside.B the same for all sites, for the development site and for the one run that
                               holds most of the cut-ins; tg.n.cutins(.one) the cut-ins ahead of the reference as filmed, main comparison;
                               tg.<setting>.registered|beside.left WOMD's odds ratio over the factor; tg.made.H2|H3 what measurement alone creates
  junc.in|out.sdc|beside       the cut-ins of D4's comparison in junctions and outside them (development subset): n, behind (their
                               follower was already behind the cutter); junc.in|out.n, .behind for both kinds of follower together
  sim                          the estimators on simulated cut-ins (s52, development subset), see simulation()
  b0, accgap                   headways behind the SDC and accepted gaps (development subset)
  itsc                         the conference comparison: pub, centre, dedup, y05, v, closest, family, normal, pass, map
The post hoc blocks of s46 and s48 (deviations D3, D4, V1 and V2) and the results of the external plan are read when they exist;
until then their keys are left out and listed. Any other missing path stops the program.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NUMBERS = ROOT / "figs" / "numbers.json"
TEX = ROOT / "paper" / "numbers.tex"

# Result files of each sample. s45-s47 of the confirmation part were written under deviation D1, the drive block of
# s50 under D2; the post hoc blocks of s46 and s48 come from D3 and D4 (confirmation) and V1 and V2 (validation).
FILES = {
    "conf": {"family": "confirm/confirmatory.json", "drives": "confirm/confirmatory.D2.json",
             "hazard": "confirm/cutin_hazard.D1.json", "checks": "confirm/cutin_checks.D1.json",
             "gap": "confirm/cutin_by_gap.D1.json", "events": "confirm/interactions.json",
             "response": "confirm/response_dynamics.json", "headway": "confirm/headway_recovery.json",
             "post_checks": "confirm/cutin_checks.D3.json", "post_headway": "confirm/headway_recovery.D3.json",
             "alike": "confirm/cutin_checks.D4.json", "near": "confirm/headway_recovery.D4.json", "lane": "confirm/lane_match.D5.json",
             "streets": "confirm/street_errors.D6.json"},
    "val": {"family": "validation/confirmatory.json", "drives": "validation/confirmatory.json",
            "hazard": "validation/cutin_hazard.json", "checks": "validation/cutin_checks.json",
            "gap": "validation/cutin_by_gap.json", "events": "validation/interactions.json",
            "response": "validation/response_dynamics.json", "headway": "validation/headway_recovery.json",
            "post_checks": "validation/cutin_checks.V1.json", "post_headway": "validation/headway_recovery.V1.json",
            "alike": "validation/cutin_checks.V2.json", "near": "validation/headway_recovery.V2.json", "lane": "validation/lane_match.V3.json",
            "streets": "validation/street_errors.V4.json"},
    "dev": {"family": "dev/confirmatory.json", "drives": "dev/confirmatory.json",
            "hazard": "dev/cutin_hazard.json", "checks": "dev/cutin_checks.json",
            "gap": "dev/cutin_by_gap.json", "events": "dev/interactions.json",
            "response": "dev/response_dynamics.json", "headway": "dev/headway_recovery.json",
            "post_checks": "dev/cutin_checks.json", "post_headway": "dev/headway_recovery.json",
            "alike": "dev/cutin_checks.json", "near": "dev/headway_recovery.json", "lane": "dev/lane_match.json", "streets": "dev/street_errors.json"},
}
NUPLAN = "external/nuplan_h1.json"       # s62, run once after the tag prereg-v1-external
BENCH = "external/tgsim_bench.json"      # s63, the same
HYPOTHESES = ("H1", "H2", "H3", "H4", "H5")
MINING = ("all", "pair", "one", "neither")
GROUPS = ("sdc", "hdv")
BANDS = {"0-5 m": "0to5", "5-10 m": "5to10", "10-20 m": "10to20", "20-40 m": "20to40", ">40 m": "over40"}
H1_OPTIONS = {"at_most_one_mined_like_with_like": "atmostone", "at_most_one_mined_pooled": "pooled",
              "one_mined_only": "onemined", "cutter_within_30_m": "within30", "all_rows_with_mined_pairs": "withpairs"}
EXTRA_STRATA = {"sdc_distance": "dist", "room_ahead": "room", "own_headway": "ownthw",
                "sdc_distance_and_room_ahead": "distroom", "all_three": "allthree"}
NEAR_FITS = {"near_60": "near60", "near_30": "near30", "near_60_no_sdc_leader": "near60nolead"}
HAZARD_FITS = {"all": "all", "without_mined_pair": "nopair", "neither_mined": "neither",
               "without_segment_centre": "nocentre", "all_outcome_f_still_behind_at_crossing": "stillf"}
LADDER = {"all": "all", "near_60": "near", "neither_mined": "neither", "near_60_neither_mined": "both"}
DISTANCES = {"0-30 m": "0to30", "30-60 m": "30to60", "60-100 m": "60to100"}
RESPONSES = {"b4": ("B4_sdc_response", {"response": "response", "a_before": "before", "a_during": "during",
                                        "f_min_after": "fmin"}),
             "b2": ("B2_not_letting_the_sdc_in", {"response": "response", "a_before": "before", "a_during": "during"}),
             "b3": ("B3_cutter_brakes_after_cutting_in", {"c_min_after": "cmin"})}
# covariate of the balance block -> (key, decimals; None = a share, in percent)
BALANCE = {"lag_gap": ("laggap", 1), "lead_gap": ("leadgap", 1), "has_lead": ("haslead", None), "v_c": ("vc", 1),
           "v_f": ("vf", 1), "closing_lag": ("closing", 1), "own_thw_f": ("ownthw", 2), "has_own": ("hasown", None),
           "sdc_dist": ("sdcdist", 1), "freeway": ("freeway", None), "junction": ("junction", None),
           "left": ("left", None)}
CURVES = {"b4acc": ("B4_follower_acceleration", "h_acceleration", 3), "b4thw": ("B4_headway", "h_headway", 2),
          "b2acc": ("B2_follower_acceleration", "h_acceleration", 3)}
# deviation D4: the comparison between followers recorded alike (womdcut/like_for_like.py) and its companions
ROADS = {"all_rows": "all", "outside_junctions": "out"}
DESIGNS = {"beside_sdc": "beside", "beside_10_m": "beside10", "beside_20_m": "beside20", "beside_30_m": "beside30",
           "beside_not_from_the_sdcs_lane": "notlane", "same_cutter": "cutter", "with_sdc": "along", "all_followers": "every"}
OUTCOMES = {"completed": "", "completed_unweighted": ".plain", "completed_lost_twice": ".twice", "attempts": ".try", "attempts_reach_0.3_m": ".reach"}
ESTIMATORS = {"conditional_logit": "", "conditional_logit_adjusted": ".adj", "mantel_haenszel": ".mh"}
FOLLOWERS = {"sdc": "sdc", "human_beside_sdc": "beside", "human_with_sdc": "along", "human_other_direction": "other"}
PLACES = {"behind_more_than_45_m": "back45", "behind_30_45_m": "back30", "behind_15_30_m": "back15", "sdc": "sdc",
          "in_the_sdcs_lane_within_15_m": "own", "ahead_15_30_m": "front15", "ahead_30_45_m": "front30", "ahead_more_than_45_m": "front45"}
STREETS = {**{h: h for h in HYPOTHESES}, "added": "main", "by_place": "place", "lane": "own", "beyond_the_lane": "beyond", "sdc_vs_beside": "total"}      # deviation D6 (s65)
HELD = {"nothing": "none", "own_lane": "lane", "habit": "habit", "speeds": "speed", "room": "room", "habit_and_speeds": "hspeed", "speeds_and_room": "drive", "all": "all", "all_in_curves": "curves", "habit_in_classes": "classes"}
SDC_APART = {"apart": "lane", "all_apart": "all"}                      # by_place with the SDC apart by whether somebody is beside it
CHANGED = {k: "by_classes" if k == "habit_in_classes" else f"by_{k}" for k in HELD if k not in ("nothing", "own_lane")}
CASES = {"added": "main", "by_place": "place", "lane": "own"}
MANNER = {"speed_m_s": ("speed", 1), "room_ahead_m": ("room", 0), "nobody_ahead_on_record": ("nobody", None), "room_ahead_where_both_have_somebody_m": ("known", 1)}      # of
#                                                                        `driving` in s65, with the digits; None: a share
LANE_ALONG = {"ahead": "", "ahead_and_behind": "both."}              # deviation D5 (womdcut/lane_match.py)
LANE_WAYS = {"map": "", "place": ".place"}
LANE_RATIOS = {"lane": "own", "beyond_the_lane": "beyond", "sdc_vs_beside": "total"}
LANE_VARIANTS = {"covariates": "adj", "own_lane_within_15_m": "own15", "lane_by_distance": "bydist", "never_behind_the_sdc": "fresh",
                 "neighbours_without_possible_cutters": "calm"}
SEEN_TWICE = "external/nuplan_cars_seen_twice.json"                                                         # s58
DETECTION, SIDE = "external/nuplan_detection_check.json", "external/side_numbers.json"
NUPLAN_DESIGN, PLANNED = "external/nuplan_design.json", "along_the_road, lanes by place and other days"        # s57, the estimator of the plan
WITHOUT_DAYS = "along_the_road, lanes by place"                                                                   # the same without the cut-ins of other days
DESIGN_CASES = {"single lanes": "", "lanes by their place alone": ".best", "single lanes, cut-ins as rare as on WOMD": ".rare",
                "classes of lane by squares": ".squares"}                                                          # with their twins, where the ego's odds ratio is 1.33
DESIGN_RATIOS = ("single lanes", *(f"single lanes, {r}" for r in (1.33, 0.75, 1.1, 1.2, 1.25)))                       # the true odds ratios of the ego
FAR = {"all": "all", "0_15_m": "near", "15_30_m": "m15", "30_45_m": "m30", "45_60_m": "m45", "beyond_60_m": "m60", "same_way": "same", "other_way": "other"}
APART = {"followers_of_a_cars_length": "carsize", "boxes_late": "late", "drives_that_met_as_one": "metasone", "without_segments_where_cars_met": "nevermet"}
LANE_CHECKS = {"by_drive": "drive", "independent_segments": "apart", "jackknife": "jack", "one_by_one": "one"}
KERB = {"beside": "beside", "beside, lanes": "beside.lanes", "along_the_road": "along", "along_the_road, lanes": "along.lanes",
        "along_the_road, lanes by place": "along.byplace", "along_the_road, lanes by place and other days": "along.days"}                       # womdcut/beside.py, ESTIMATORS
KERB_LANES = {"none": "none", "one": "one", "two": "two", "three_or_more": "more"}
KERB_EVENTS = {"sdc": "nsdc", "human_beside_sdc": "nbeside", "human_elsewhere": "nelse"}
YARDSTICK, LANE_SIMULATION, SLOWER = "dev/lane_yardstick.json", "dev/lane_simulation.json", "dev/slower_simulation.json"          # s55, s56, s66
YARD = {"the_sdc": "sdc", "every_human_driver": "human", "beside_the_sdc": "beside", "with_a_cutter": "cutter"}
TRAFFIC = {"ordinary": "ordinary", "sought_after": "sought", "10_percent_slower": "slower10", "20_percent_slower": "slower20", "longer_headway": "headway",
           "never_changes_lanes": "stays", "slower_longer_headway_never_changes_lanes": "allthree", "in_the_lane_most_entered": "busiest"}
TRAFFIC_SHOWN = ("ordinary", "10_percent_slower", "longer_headway", "in_the_lane_most_entered")
LANE_RANGES = {"ahead_15_40_m": "near", "ahead_15_60_m": "ahead", "behind_15_45_m": "behind"}
MAIN = "outside_junctions"       # the rows of the main comparison of D4, with the followers beside the SDC
LIMITS = {"all": "all", "within_15_m": "within15", "within_30_m": "within30", "within_45_m": "within45"}
LANE_STRATA = {"lane_b": "lane", "side": "side", "fine_gap": "bands", "lane_b_and_fine_gap": "lanebands"}
ATTEMPTS = {"attempts": "try", "attempts_reach_0.3_m": "reach", "completed": "done", "attempts_and_sdc_distance": "trydist",
            "attempts_reach_0.3_m_and_sdc_distance": "reachdist"}
COMPLETE = {"complete": "full", "other": "other"}
MEASURES = {"H2": ("follower_is_sdc", "H2_response"), "H3": ("follower_is_sdc", "H3_f_min_after"), "H5": ("cutter_is_sdc", "H5_response")}
# keys that come from the post hoc blocks: extra strata, exposure and balance of H1's rows, event-time curves, D4
POST_HOC = re.compile(rf"H1\.\w+\.({'|'.join(EXTRA_STRATA.values())}|rate|hours|rows)\.|bal\.|curve\.|(like|step|place|kept|weight|near|more|lane|kerb|street|left|habit|manner|shared|nu|tg)\.")
Z95, Z90 = 1.96, 1.645      # as s50 and s51
MIN_EVENTS = 15             # as the contrasts of s43, s44 and s48


class MissingPath(KeyError):
    """A path the manuscript needs is not in the committed results."""

    def __str__(self) -> str:
        return str(self.args[0])


# ------------------------------------------------------------------------------------------------------ formatting
def dec(v: float, nd: int, scale: int = 1) -> str:
    """v * scale to nd decimals, halves away from zero on the stored decimal digits (1.755 -> 1.76). IEEE style: thin spaces
    from five digits on (62 000, but 4000). Only the minus sign is set in math, so that all digits have the text font."""
    q = (Decimal(repr(float(v))) * scale).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP)
    text = f"{abs(q):,f}".replace(",", r"\,") if abs(q) >= 10_000 else f"{abs(q):f}"
    return rf"\ensuremath{{-}}{text}" if q < 0 else text


def fix(nd: int):
    return lambda v: dec(v, nd)


def interval(nd: int, scale: int = 1):
    """[low, high], never broken across lines."""
    return lambda v: f"[{dec(v[0], nd, scale)},~{dec(v[1], nd, scale)}]"


def percent(nd: int = 0):
    return lambda v: dec(v, nd, 100) + r"\%"


def points(nd: int = 0):
    """A difference of shares in percentage points (no sign, no unit)."""
    return lambda v: dec(v, nd, 100)


def count(v: float) -> str:
    if v != int(v):
        raise ValueError(f"not a count: {v}")
    return dec(v, 0)


def row(v: str) -> str:
    """The name of a row of one of the plan's reading tables, in words: a macro cannot hold an underscore. The value keeps the name as the file has it."""
    return str(v).replace("_", " ")


def pval(p: float) -> str:
    """Three decimals, below 0.001 one significant figure as a x 10^b."""
    if p >= 0.001:
        return dec(p, 3)
    a, b = f"{p:.0e}".split("e")
    return rf"\ensuremath{{{a}\times10^{{{int(b)}}}}}"


def yes(v: bool) -> str:
    return "yes" if v else "no"


# ---------------------------------------------------------------------------------------------------------- sources
class Node:
    """A place in a result file. Indexing moves down and fails loudly where the path does not exist."""

    def __init__(self, value: object, file: str, path: tuple = ()):
        self.value, self.file, self.path = value, file, path

    def __getitem__(self, key: str | int) -> Node:
        try:
            return Node(self.value[key], self.file, (*self.path, key))
        except (KeyError, IndexError, TypeError):
            raise MissingPath(f"missing result: {Node(None, self.file, (*self.path, key)).source}") from None

    def __contains__(self, key: str) -> bool:
        return isinstance(self.value, dict) and key in self.value

    @property
    def source(self) -> str:
        return f"results/{self.file}#" + "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in self.path)


class Numbers:
    """The entries, in the order they are added, and the post hoc blocks that do not exist yet."""

    def __init__(self, results: Path = RESULTS):
        self.results, self.entries, self.pending, self._files = results, {}, [], {}

    def file(self, rel: str) -> Node:
        if rel not in self._files:
            p = self.results / rel
            if not p.exists():
                raise MissingPath(f"missing result file: results/{rel}")
            with open(p, newline="") as fh:
                try:
                    self._files[rel] = list(csv.DictReader(fh)) if p.suffix == ".csv" else json.load(fh)
                except json.JSONDecodeError as e:
                    raise MissingPath(f"unreadable result file: results/{rel} ({e})") from None
        return Node(self._files[rel], rel)

    def block(self, sample: str, which: str, name: str) -> Node | None:
        """A post hoc block (s46: post_checks, s48: post_headway), or None and a note if it does not exist yet."""
        rel = FILES[sample][which]
        if (self.results / rel).exists() and name in self.file(rel):
            return self.file(rel)[name]
        note = f"results/{rel}#/{name}"
        if note not in self.pending:
            self.pending.append(note)
        return None

    def add(self, key: str, value: object, text: str, source: str) -> None:
        if key in self.entries:
            raise ValueError(f"key defined twice: {key}")
        self.entries[key] = {"value": value, "text": text, "source": source}

    def put(self, key: str, node: Node, fmt) -> None:
        self.add(key, node.value, fmt(node.value), node.source)

    def derive(self, key: str, value: object, fmt, how: str) -> None:
        self.add(key, value, fmt(value), f"derived: {how}")


# ---------------------------------------------------------------------------------------------------------- entries
def estimate(n: Numbers, key: str, r: Node, h: str) -> None:
    """One hypothesis of s50: estimate (H1: odds ratio), intervals, p-values, decision and counts."""
    nd = 2 if h == "H1" else 3
    n.put(f"{key}.{'or' if h == 'H1' else 'b'}", r["value"], fix(nd))
    n.put(f"{key}.ci", r["ci95"], interval(nd))
    n.put(f"{key}.lo", r["ci95"][0], fix(nd))
    n.put(f"{key}.hi", r["ci95"][1], fix(nd))
    n.put(f"{key}.ci90", r["ci90"], interval(nd))
    n.put(f"{key}.p", r["p"], pval)
    n.put(f"{key}.pholm", r["p_holm"], pval)
    n.put(f"{key}.decision", r["decision"], str)
    n.put(f"{key}.nsdc", r["n_sdc"], count)
    n.put(f"{key}.nhdv", r["n_hdv"], count)
    if h == "H1":
        n.put(f"{key}.nseg", r["segments"], count)
    else:
        n.derive(f"{key}.abs", abs(r["value"].value), fix(nd), f"|{r['value'].source}|")


def odds(n: Numbers, key: str, r: Node, ci: str = "ci", value: str = "odds_ratio") -> None:
    """An odds ratio with its interval; rounded once, from the full log odds ratio where the file has it (the odds ratio
    itself is stored with three decimals)."""
    if "log_odds_ratio" in r:
        n.derive(f"{key}.or", math.exp(r["log_odds_ratio"].value), fix(2), f"exp of {r['log_odds_ratio'].source}")
    else:
        n.put(f"{key}.or", r[value], fix(2))
    n.put(f"{key}.ci", r[ci], interval(2))


def in_strata(n: Numbers, key: str, r: Node) -> None:
    """Cut-ins in the strata that hold both kinds of follower."""
    for g in GROUPS:
        n.put(f"{key}.n{g}", r["cut_ins_in_those_strata"][g], count)


def family(n: Numbers, s: str) -> None:
    fam, drives = n.file(FILES[s]["family"]), n.file(FILES[s]["drives"])
    if fam["hypotheses"].value != drives["hypotheses"].value:
        raise ValueError(f"{fam.source} and {drives.source}: the family H1-H5 differs")
    d2 = drives["post_hoc"]["overlap_D2"]
    for h in HYPOTHESES:
        estimate(n, f"{h}.{s}", fam["hypotheses"][h], h)
        estimate(n, f"{h}.{s}.drive", d2["cluster_by_drive"][h], h)
        estimate(n, f"{h}.{s}.indep", d2["independent_segments"][h], h)
    for name, k in H1_OPTIONS.items():
        r = fam["secondary"]["H1"][name]
        odds(n, f"H1.{s}.{k}", r, "ci95", "value")
        n.put(f"H1.{s}.{k}.nsdc", r["n_sdc"], count)
        n.put(f"H1.{s}.{k}.nhdv", r["n_hdv"], count)
    front = fam["secondary"]["H4_sdc_front_back_0_3_m"]
    b, se = front["estimate"].value, front["se"].value
    n.put(f"H4.{s}.front.b", front["estimate"], fix(3))
    n.put(f"H4.{s}.front.se", front["se"], fix(3))
    n.derive(f"H4.{s}.front.ci", [b - Z95 * se, b + Z95 * se], interval(3), f"estimate +- 1.96 se of {front.source}")
    for name, k in {"segments": "n", "sharing_instants": "sharing", "sharing_with_other_subset": "sharingother",
                    "independent": "indep", "drives": "drives"}.items():
        n.put(f"seg.{s}.{k}", d2["segments"][name], count)


def plan(n: Numbers) -> None:
    fam = n.file(FILES["conf"]["family"])
    n.put("plan.alpha", fam["alpha"], fix(2))
    n.put("plan.boot", fam["boot"], count)
    for h in HYPOTHESES:
        n.put(f"{h}.bounds", fam["hypotheses"][h]["bounds"],
              (lambda v: f"{dec(v[0], 2)} to {dec(v[1], 2)}") if h == "H1" else (lambda v: rf"\ensuremath{{\pm}}{dec(v[1], 2)}"))


def criterion(n: Numbers) -> None:
    """The replication criterion (s51), checked against the files it was computed from; how often it would be met by
    chance if the true validation effect were zero; the ratio of the standard errors."""
    c = n.file("validation/criterion.json")
    for part, s in (("confirmation", "conf"), ("validation", "val")):
        rel = FILES[s]["family"]
        if hashlib.sha256((n.results / rel).read_bytes()).hexdigest() != c["inputs"][part]["sha256"].value:
            raise ValueError(f"results/{rel} is not the file validation/criterion.json was computed from")
    conf, val = (n.file(FILES[s]["family"])["hypotheses"] for s in ("conf", "val"))
    for h in HYPOTHESES:
        r = c["hypotheses"][h]
        n.put(f"crit.{h}.same", r["same_direction"], yes)
        n.put(f"crit.{h}.inside", r["confirmation_inside_validation_ci95"], yes)
        n.put(f"crit.{h}.met", r["replicated"], yes)
        b, se = abs(conf[h]["estimate"].value), val[h]["se"].value
        chance = (math.erf((b + Z95 * se) / se / math.sqrt(2)) - math.erf(max(0.0, b - Z95 * se) / se / math.sqrt(2))) / 2
        n.derive(f"crit.{h}.null", chance, fix(2) if chance >= 0.005 else pval,
                 f"P(same sign and |v - c| <= 1.96 se) for v ~ N(0, se), c = {conf[h]['estimate'].source}, "
                 f"se = {val[h]['se'].source}")
        n.derive(f"crit.{h}.seratio", val[h]["se"].value / conf[h]["se"].value, fix(1),
                 f"{val[h]['se'].source} / {conf[h]['se'].source}")


def checks(n: Numbers, s: str) -> None:
    """s46: adjusted logistic models near the SDC, restrictions, detection by distance, follower identity."""
    c = n.file(FILES[s]["checks"])
    for name, k in NEAR_FITS.items():
        for rows, tag in (("neither_mined", ""), ("total", "all")):
            r = c["near"][name][rows]
            odds(n, f"logit.{s}.{k}{tag}", r)
            n.put(f"logit.{s}.{k}{tag}.n", r["events"], count)
            n.put(f"logit.{s}.{k}{tag}.nsdc", r["events_sdc"], count)
    for name, k in LADDER.items():
        odds(n, f"ladder.{s}.{k}", c["within_segment"][name])
        in_strata(n, f"ladder.{s}.{k}", c["within_segment"][name])
    if c["within_segment"]["near_60_neither_mined"]["log_odds_ratio"].value != n.file(FILES[s]["family"])["hypotheses"]["H1"]["estimate"].value:
        raise ValueError(f"{c.source}: the last restriction is not H1")
    for name, k in DISTANCES.items():
        r = c["gradient"][name]
        n.put(f"det.{s}.{k}.rate", r["per_1000_s"], fix(2))
        n.put(f"det.{s}.{k}.n", r["cut_ins"], count)
        if k != "0to30":
            odds(n, f"det.{s}.{k}", r, value="odds_ratio_vs_0_30")
    for g in GROUPS:
        r = c["identity"][g]
        n.put(f"ident.{s}.{g}.n", r["n"], count)
        n.put(f"ident.{s}.{g}.same", r["share_f_at_crossing"], percent())
        n.derive(f"ident.{s}.{g}.near30", r["by_band"]["0-30 m"][0].value / r["n"].value, percent(),
                 f"{r['by_band']['0-30 m'][0].source} / {r['n'].source}")


def hazard(n: Numbers, s: str) -> None:
    """s45: size of the risk set, mining shares of the cut-ins, logistic models at any distance."""
    z = n.file(FILES[s]["hazard"])
    rows, rows_sdc, cuts, cuts_sdc = (z[k] for k in ("rows", "rows_sdc_follower", "cut_ins", "cut_ins_sdc_follower"))
    n.put(f"n.{s}.rows", rows, count)
    n.put(f"n.{s}.rowssdc", rows_sdc, count)
    n.derive(f"n.{s}.rowshdv", rows.value - rows_sdc.value, count, f"{rows.source} - {rows_sdc.source}")
    n.put(f"n.{s}.cutins", cuts, count)
    n.put(f"n.{s}.cutinssdc", cuts_sdc, count)
    n.derive(f"n.{s}.cutinshdv", cuts.value - cuts_sdc.value, count, f"{cuts.source} - {cuts_sdc.source}")
    for g in GROUPS:
        secs = sum(z["rates_by_lag_gap"][b][g]["opportunity_s"].value for b in z["rates_by_lag_gap"].value)
        n.derive(f"n.{s}.hours{g}", secs / 3600, fix(1),
                 f"sum over the gap bands of results/{z.file}#/rates_by_lag_gap/*/{g}/opportunity_s, / 3600")
        for m in MINING[1:]:
            n.put(f"mine.{s}.cutins.{g}.{m}", z["mining_share_of_cut_ins"][g][m], percent())
    for name, k in HAZARD_FITS.items():
        for model, tag in (("total", ""), ("direct", ".direct")):
            odds(n, f"logit.{s}.{k}{tag}", z["models"][name][model])
        n.put(f"logit.{s}.{k}.n", z["models"][name]["total"]["events"], count)
        n.put(f"logit.{s}.{k}.nsdc", z["models"][name]["total"]["events_sdc"], count)


def gap_bands(n: Numbers, s: str) -> None:
    """s47, cutter within 60 m of the SDC: rates and odds ratios by lag-gap band, and what H1's rows consist of."""
    g60 = n.file(FILES[s]["gap"])
    n.put(f"n.{s}.rows60", g60["rows"], count)
    for rows, tag in (("neither_mined", "neither"), ("all", "all")):
        for band, b in BANDS.items():
            r = g60[rows][band]
            odds(n, f"gap.{s}.{tag}.{b}", r["within_segment"])
            in_strata(n, f"gap.{s}.{tag}.{b}", r["within_segment"])
            for g in GROUPS:
                n.put(f"gap.{s}.{tag}.{b}.cut{g}", r[g][0], count)
                n.put(f"gap.{s}.{tag}.{b}.rate{g}", r[g][1], fix(2))
        heterogeneity(n, f"gap.{s}.{tag}.het", g60[rows])
    fam = n.file(FILES[s]["family"])["hypotheses"]["H1"]
    for g in GROUPS:
        per_band = {b: g60["neither_mined"][band][g][0].value for band, b in BANDS.items()}
        total, where = sum(per_band.values()), f"results/{g60.file}#/neither_mined/*/{g}/0"
        n.derive(f"H1.{s}.onsets.{g}", total, count, f"sum over the gap bands of {where}")
        n.derive(f"H1.{s}.informative.{g}", fam[f"n_{g}"].value / total, percent(),
                 f"{fam[f'n_{g}'].source} / sum over the gap bands of {where}")
        n.derive(f"H1.{s}.over20.{g}", (per_band["20to40"] + per_band["over40"]) / total, percent(),
                 f"share of the bands 20-40 m and >40 m in {where}")
        n.derive(f"H1.{s}.upto10.{g}", (per_band["0to5"] + per_band["5to10"]) / total, percent(),
                 f"share of the bands 0-5 m and 5-10 m in {where}")


def heterogeneity(n: Numbers, key: str, rows: Node) -> None:
    """Approximate test that the odds ratios of the five gap bands are equal: Cochran's Q on the log odds ratios with
    standard errors from their percentile intervals, bands taken as independent (chi-square with 4 df)."""
    cells = [rows[band]["within_segment"] for band in BANDS]
    est = [c["log_odds_ratio"].value for c in cells]
    w = [(2 * Z95 / (math.log(c["ci"][1].value) - math.log(c["ci"][0].value))) ** 2 for c in cells]
    mean = sum(a * b for a, b in zip(w, est, strict=True)) / sum(w)
    q = sum(a * (b - mean) ** 2 for a, b in zip(w, est, strict=True))
    how = f"Cochran's Q over the bands of {rows.source}/*/within_segment (log_odds_ratio, se from ci), 4 df, approximate"
    n.derive(f"{key}.q", q, fix(1), how)
    n.derive(f"{key}.p", math.exp(-q / 2) * (1 + q / 2), lambda p: dec(p, 2) if p >= 0.01 else pval(p), how)


def post_hoc_h1(n: Numbers, s: str) -> None:
    """s46, deviations D3 and V1: H1 within extra strata; exposure, rates and covariates of H1's rows."""
    x = n.block(s, "post_checks", "post_hoc_h1_extra_strata")
    if x is not None:
        for name, k in EXTRA_STRATA.items():
            odds(n, f"H1.{s}.{k}", x[name], "ci95")
            in_strata(n, f"H1.{s}.{k}", x[name])
    b = n.block(s, "post_checks", "post_hoc_h1_balance")
    if b is None:
        return
    for g in GROUPS:
        n.put(f"H1.{s}.rate.{g}", b[g]["per_1000_s"], fix(2))
        n.put(f"H1.{s}.hours.{g}", b[g]["opportunity_hours"], fix(1))
        n.put(f"H1.{s}.rows.{g}", b[g]["rows"], count)
    n.derive(f"H1.{s}.rate.ratio", b["sdc"]["per_1000_s"].value / b["hdv"]["per_1000_s"].value, fix(2),
             f"{b['sdc']['per_1000_s'].source} / {b['hdv']['per_1000_s'].source}")
    for c, (k, nd) in BALANCE.items():
        for g in GROUPS:
            n.put(f"bal.{s}.{g}.{k}.mean", b[g]["mean"][c], percent() if nd is None else fix(nd))
            if nd is not None:
                n.put(f"bal.{s}.{g}.{k}.sd", b[g]["sd"][c], fix(nd))
        n.put(f"bal.{s}.{k}.smd", b["standardized_difference"][c], fix(2))


def contrast(n: Numbers, key: str, r: Node, level, diff, ci, names: tuple[str, str, str] = ("mean", "diff_mean", "diff_ci")) -> None:
    """Group means [SDC, human], their difference with its interval, and the counts (s43, s44, s48). Below MIN_EVENTS
    events in a group the scripts store the counts only."""
    mean, d, c = names
    n.put(f"{key}.nsdc", r["n_sdc"], count)
    n.put(f"{key}.nhdv", r["n_hdv"], count)
    if min(r["n_sdc"].value, r["n_hdv"].value) < MIN_EVENTS:
        return
    n.put(f"{key}.sdc", r[mean][0], level)
    n.put(f"{key}.hdv", r[mean][1], level)
    n.put(f"{key}.diff", r[d], diff)
    n.put(f"{key}.ci", r[c], ci)


def responses(n: Numbers, s: str) -> None:
    """s43 and s44: what followers and cutters did, by mining status (B2, B3, B4)."""
    resp, ev = n.file(FILES[s]["response"]), n.file(FILES[s]["events"])
    n.put(f"n.{s}.events", ev["events"], count)
    n.put(f"n.{s}.withresponse", resp["with_response"], count)
    for b, (name, measures) in RESPONSES.items():
        for col, k in measures.items():
            r = resp[name][col]
            contrast(n, f"resp.{s}.{b}.{k}.all", r["all"], fix(3), fix(3), interval(3))
            n.put(f"resp.{s}.{b}.{k}.reg.b", r["regression"]["coef"], fix(3))
            n.put(f"resp.{s}.{b}.{k}.reg.ci", r["regression"]["ci"], interval(3))
            for m in MINING[1:]:
                contrast(n, f"resp.{s}.{b}.{k}.{m}", r["by_mining"][m], fix(3), fix(3), interval(3))
    for b in ("b4", "b2"):
        r = ev[RESPONSES[b][0]]
        for m in MINING:
            x = r["all"] if m == "all" else r["by_mining"][m]
            contrast(n, f"dv.{s}.{b}.{m}", x, fix(3), fix(3), interval(3), ("dv_f_mean", "diff_mean_dv_f", "diff_ci"))
            for i, g in enumerate(GROUPS):
                n.put(f"dv.{s}.{b}.{m}.slows{g}", x["share_follower_slows_0.5"][i], percent())
                n.put(f"dv.{s}.{b}.{m}.speedsup{g}", x["share_follower_speeds_up_0.5"][i], percent())
                for col, k in {"gap_on_median": "gap", "follower_speed_on_median": "speed",
                               "closing_on_median": "closing", "duration_median": "duration"}.items():
                    n.put(f"onset.{s}.{b}.{m}.{k}{g}", x[col][i], fix(2 if k in ("closing", "duration") else 1))
        for m in MINING[1:]:
            n.put(f"mine.{s}.events.{b}sdc.{m}", r["mining_share"]["sdc"][m], percent())
            if b == "b4":
                n.put(f"mine.{s}.events.hdv.{m}", r["mining_share"]["hdv"][m], percent())


def headway(n: Numbers, s: str) -> None:
    """s48: the follower's headway to the cutter, the headway it opened in 3 s, and the share of the loss regained."""
    h = n.file(FILES[s]["headway"])
    n.put(f"n.{s}.humancutter", h["events"], count)
    for col in ("thw_before", "thw_0", "thw_1", "thw_3", "thw_5", "open_3", "recovery_3", "recovery_5"):
        share = col.startswith("recovery")
        key = f"thw.{s}.{col[4:]}" if col.startswith("thw") else f"open.{s}" if col == "open_3" else f"regain{col[-1]}.{s}"
        fmt = (percent(), points(), interval(0, 100)) if share else (fix(2), fix(3), interval(3))
        for m in MINING:
            contrast(n, f"{key}.{m}", h[col]["all"] if m == "all" else h[col]["by_mining"][m], *fmt)
        n.put(f"{key}.reg.b", h[col]["regression"]["coef"], fmt[1])
        n.put(f"{key}.reg.ci", h[col]["regression"]["ci"], fmt[2])


def time_key(t: float) -> str:
    return f"t{'m' if t < 0 else ''}{abs(t):.1f}"


def curves(n: Numbers, s: str) -> None:
    """s48, deviations D3 and V1: event-time curves around the crossing, neither participant mined, balanced sets."""
    c = n.block(s, "post_headway", "post_hoc_curves")
    if c is None:
        return
    for k, (name, grid, nd) in CURVES.items():
        r, times = c[name], c[grid].value
        for g in GROUPS:
            n.put(f"curve.{s}.{k}.n{g}", r[f"n_{g}"], count)
        n.put(f"curve.{s}.{k}.nseg", r["segments"], count)
        if min(r["n_sdc"].value, r["n_hdv"].value) < MIN_EVENTS:          # counts only
            continue
        for part, tag in (("sdc", "sdc"), ("hdv", "hdv"), ("difference", "diff")):
            for i, t in enumerate(times):
                n.put(f"curve.{s}.{k}.{tag}.{time_key(t)}", r[part]["mean"][i], fix(nd))
                n.put(f"curve.{s}.{k}.{tag}.{time_key(t)}.ci", r[part]["ci"][i], interval(nd))
        i = max(range(len(times)), key=lambda j, d=r["difference"]["mean"].value: abs(d[j]))
        how = f"the point of {r.source}/difference/mean with the largest absolute value"
        n.derive(f"curve.{s}.{k}.peak.t", times[i], fix(1), how + " (time after the crossing, s)")
        n.derive(f"curve.{s}.{k}.peak.diff", r["difference"]["mean"][i].value, fix(nd), how)
        n.derive(f"curve.{s}.{k}.peak.ci", r["difference"]["ci"][i].value, interval(nd), how)


def sizes(n: Numbers) -> None:
    """What the estimates amount to over a typical event with the SDC as follower (medians of neither-mined events)."""
    fam = n.file(FILES["conf"]["family"])["hypotheses"]
    x = n.file(FILES["conf"]["events"])["B4_sdc_response"]["by_mining"]["neither"]
    dur, speed = x["duration_median"][0], x["follower_speed_on_median"][0]
    n.derive("size.H2.speed", abs(fam["H2"]["value"].value) * dur.value, fix(2), f"|{fam['H2']['value'].source}| x {dur.source} (m/s)")
    n.derive("size.H3.g", abs(fam["H3"]["value"].value) / 9.81, fix(3), f"|{fam['H3']['value'].source}| / 9.81 (g)")
    n.derive("size.H4.distance", fam["H4"]["value"].value * speed.value, fix(1), f"{fam['H4']['value'].source} x {speed.source} (m)")


def structure(n: Numbers) -> None:
    """Counts of the dataset, of the overlapping segments, of the mined pairs, of the stitched windows; the SDC's box."""
    a = n.file("dev/first_look.json")["all_data_counts"]
    for name, k, fmt in (("scenarios", "segments", count), ("excluded_misaligned_timestamps", "misaligned", count),
                         ("vehicle_hours", "vehiclehours", count), ("vehicle_km_moving", "vehiclekm", count),
                         ("sdc_km", "sdckm", count), ("share_of_vehicle_time_on_a_lane", "onlane", percent()),
                         ("valid_lane_changes", "lanechanges", count), ("valid_by_the_sdc", "lanechangessdc", count),
                         ("cut_in_view_sdc_follower", "seencutins", count), ("cut_in_view_dev_sdc_follower", "seencutinsdev", count)):
        n.put(f"data.{k}", a[name], fmt)
    n.derive("data.used", a["scenarios"].value - a["excluded_misaligned_timestamps"].value, count,
             f"{a['scenarios'].source} - {a['excluded_misaligned_timestamps'].source}")
    box = n.file("pilot/pilot_report.json")["tracks"]["training_20s"]["sdc_dims_top"][0]["lwh"]
    for i, k in enumerate(("length", "width", "height")):
        n.put(f"box.{k}", box[i], fix(2))

    c = n.file("validation/structure_check.json")
    o = c["training_20s_overlap"]
    n.put("overlap.segments", o["segments"], count)
    n.put("overlap.pairs", o["pairs"], count)
    n.put("overlap.inpair", o["segments_in_a_pair"], count)
    for name, k in (("confirm-confirm", "confconf"), ("confirm-dev", "confdev"), ("dev-dev", "devdev")):
        n.put(f"overlap.{k}", o["pairs_by_subset"][name], count)
    n.derive("overlap.share", o["segments_in_a_pair"].value / o["segments"].value, percent(1),
             f"{o['segments_in_a_pair'].source} / {o['segments'].source}")
    for i, k in ((0, "min"), (2, "median"), (4, "max")):
        q = o["overlap_steps_quantiles_0_25_50_75_100"][i]
        n.put(f"overlap.{k}steps", q, count)
        n.derive(f"overlap.{k}seconds", q.value / 10, fix(1), f"{q.source} / 10 (10 steps per second)")
    i = c["shared_instants"]
    n.put("overlap.valinstants", i["validation_distinct_fp_sdc"], count)
    n.put("overlap.valintrain20", i["validation_values_found_in_training_20s"], count)
    n.put("overlap.valintrain", i["validation_values_found_in_training"], count)
    ooi = c["objects_of_interest"]
    n.put("ooi.train.two", ooi["training_20s_segments"]["by_n_listed"]["2"], count)
    n.put("ooi.train.none", ooi["training_20s_segments"]["by_n_listed"]["0"], count)
    n.put("ooi.val.two", ooi["validation_windows_by_role"]["2"]["by_n_listed"]["2"], count)
    n.put("ooi.val.none", ooi["validation_windows_by_role"]["2"]["by_n_listed"]["0"], count)

    r = n.file("validation/stitch_report.json")
    g, cand = r["groups"], r["groups"]["candidate_groups"]
    n.put("stitch.windows", g["windows"], count)
    n.derive("stitch.groups", sum(cand.value.values()), count, f"sum of {cand.source}/*")
    for name, k in (("0,50,94", "triples"), ("0,44", "pairs44"), ("0,50", "pairs50"), ("0", "singles")):
        n.put(f"stitch.{k}", cand[name], count)
        n.put(f"stitch.kept.{k}", g["kept_groups"][name], count)
    n.put("stitch.rescues", g["rescues"], count)
    n.put("stitch.dropped", g["dropped_groups"]["mining unknown"], count)
    n.put("stitch.droppedwindows", g["dropped_windows"]["mining unknown"], count)
    n.put("stitch.keptwindows", g["kept_windows"], count)
    n.put("stitch.segments", r["pseudo_segments"]["total"], count)
    n.put("stitch.joins", r["qa"]["links_id"], count)
    n.put("stitch.joinsbyposition", r["qa"]["links_position"], count)
    n.put("stitch.unjoined", r["qa"]["unlinked_in_overlap"], count)
    steps = max(int(k) for k in r["steps"].value)
    n.derive("stitch.maxseconds", (steps - 1) / 10, fix(1), f"(largest key of {r['steps'].source} - 1) / 10 (10 steps per second)")
    t = n.file("validation/stitch_check.json")
    for k, x in (("emulated", t["emulation"]["exact"]), ("perturbed", t["emulation"]["perturbed"]), ("real", t["real_windows"]["stitched"])):
        n.put(f"stitch.{k}.segments", x["segments"], count)
        n.put(f"stitch.{k}.changes", x["events"]["paired"], count)
        n.put(f"stitch.{k}.changesref", x["events"]["rows_ref"], count)
        n.put(f"stitch.{k}.rows", x["opportunity"]["paired"], count)
        n.put(f"stitch.{k}.rowsref", x["opportunity"]["rows_ref"], count)
    p = n.file("validation/pretag_check.json")
    n.put("stitch.rechecked", p["n"], count)
    n.put("stitch.recheckeddiffer", p["restitched_differing"], count)


def development_only(n: Numbers) -> None:
    """B0 (s42) and the accepted gaps by mining status (s41): development subset, exploratory."""
    t = n.file("dev/tailgating.json")
    r = t["primary"]
    n.put("b0.sdc", r["thw_median_sdc_led"], fix(2))
    n.put("b0.hdv", r["thw_median_hdv_led"], fix(2))
    n.put("b0.diff", r["diff"], fix(2))
    n.put("b0.ci", r["diff_ci"], interval(2))
    n.put("b0.nsdc", r["n_sdc_led"], count)
    n.put("b0.nhdv", r["n_hdv_led"], count)
    x = t["by_mining"]["neither"]
    n.put("b0.neither.diff", x["diff"], fix(2))
    n.put("b0.neither.ci", x["diff_ci"], interval(2))
    n.put("b0.reg.ratio", t["regression"]["full_with_leader_speed_vs_limit"]["ratio"], fix(2))
    n.put("b0.reg.ci", t["regression"]["full_with_leader_speed_vs_limit"]["ratio_ci"], interval(2))
    n.put("b0.within.ratio", t["within_segment"]["ratio"], fix(2))
    w = t["within_segment"]["ci"]
    n.derive("b0.within.ci", [math.exp(v) for v in w.value], interval(2), f"exp of {w.source}")
    n.put("b0.within.nseg", t["within_segment"]["segments"], count)
    n.put("b0.sdcfollows", t["sdc_as_follower"]["thw_median"], fix(2))
    look = n.file("dev/first_look.json")["development_subset"]
    for name, g in (("sdc_follower", "sdc"), ("other_follower", "hdv")):
        for m, k in (("all", "all"), ("mined_pair", "pair"), ("mined_one", "one"), ("mined_none", "neither")):
            n.put(f"accgap.{g}.{k}.median", look[name][m]["gap_median"], fix(1))
            n.put(f"accgap.{g}.{k}.n", look[name][m]["n"], count)
        n.put(f"accgap.{g}.pairshare", look[name]["share_mined_pair"], percent())


def junctions(n: Numbers) -> None:
    """qc/junction_cut_ins.py: the cut-ins behind deviation D4's comparison, and those of them whose follower was already behind the cutter."""
    f = n.file("dev/junction_cut_ins.json")
    for road, k in (("in_junctions", "in"), ("outside_junctions", "out")):
        for who in ("sdc", "beside"):
            n.put(f"junc.{k}.{who}.n", f[road][who]["cut_ins"], count)
            n.put(f"junc.{k}.{who}.behind", f[road][who]["already_behind"], count)
        for part, name in (("n", "cut_ins"), ("behind", "already_behind")):
            both = [f[road][who][name] for who in ("sdc", "beside")]
            n.derive(f"junc.{k}.{part}", sum(q.value for q in both), count, " + ".join(q.source for q in both))


def simulation(n: Numbers) -> None:
    """s52, the estimators of deviation D4 on simulated cut-ins (development subset). alone: the odds ratio were the records the only
    difference, for H1 (h1, h1out), the followers beside the SDC (beside, logit.beside) and the control of the lane (logit.lane);
    mh: how much too high Mantel-Haenszel comes out, as the rows after a cut-in change in the data and if those of other cutters
    change as well; logit: the largest error of the model within the instant; above, hold: share of the studies of the
    confirmation part's size whose 95% interval lies above, or holds, the odds ratio put in; logit.every, hold.every: the model
    within the instant for all human followers, all rows."""
    file = n.file("dev/estimator_simulation.json")
    f = file["comparisons"]
    for k, (name, road) in {"h1": ("all_followers", "all_rows"), "h1out": ("all_followers", "outside_junctions"), "beside": ("beside_sdc", "outside_junctions")}.items():
        n.put(f"sim.alone.{k}", f[name][road]["records_alone"]["mantel_haenszel"], fix(2))
    n.put("sim.alone.logit.beside", f["beside_sdc"]["outside_junctions"]["records_alone"]["conditional_logit"], fix(2))
    n.put("sim.alone.logit.lane", file["lane_control"]["outside_junctions"]["records_alone"]["conditional_logit"], fix(2))

    def cases(name: str, roads: tuple, after: tuple, estimator: str) -> list[Node]:
        return [f[name][road][a][o][estimator] for road in roads for a in after for o in f[name][road][a].value]

    both, how = ("all_rows", "outside_junctions"), "dev/estimator_simulation.json, over the odds ratios put in"
    for k, (name, roads, after) in {"all": ("beside_sdc", ("all_rows",), ("as_recorded",)), "out": ("beside_sdc", ("outside_junctions",), ("as_recorded",)),
                                    "others": ("beside_sdc", both, ("others_too",)), "h1": ("all_followers", ("all_rows",), ("as_recorded",)),
                                    "h1others": ("all_followers", ("all_rows",), ("others_too",))}.items():
        e = [r["factor"].value - 1 for r in cases(name, roads, after, "mantel_haenszel")]
        n.derive(f"sim.mh.{k}.lo", min(e), percent(), f"smallest factor - 1, {how}")
        n.derive(f"sim.mh.{k}.hi", max(e), percent(), f"largest factor - 1, {how}")
    data = ("as_recorded", "others_too")
    n.derive("sim.logit.max", max(abs(r["factor"].value - 1) for r in cases("beside_sdc", both, data, "conditional_logit")), percent(), f"largest |factor - 1|, {how}")
    hold = [r["studies"]["interval_holds_the_value"].value for r in cases("beside_sdc", both, data, "conditional_logit")]
    above = [f["beside_sdc"][road][a]["odds_ratio_1"]["mantel_haenszel"]["studies"]["interval_above_it"].value for road in both for a in data]
    every = cases("all_followers", ("all_rows",), data, "conditional_logit")
    n.derive("sim.logit.every.max", max(abs(r["factor"].value - 1) for r in every), percent(), f"largest |factor - 1|, all human followers, {how}")
    hold_every = [r["studies"]["interval_holds_the_value"].value for r in every]
    for k, v in (("logit.hold", hold), ("logit.every.hold", hold_every), ("mh.above", above)):
        n.derive(f"sim.{k}.lo", min(v), percent(), f"smallest share, {how}")
        n.derive(f"sim.{k}.hi", max(v), percent(), f"largest share, {how}")


def reading(n: Numbers, key: str, r: Node, names: dict[str, str]) -> None:
    """One reading of the conference detector; `names` maps the short keys to the columns this file has."""
    fmt = {"nsdc": count, "nhdv": count, "gapsdc": fix(2), "gaphdv": fix(2), "diff": fix(2), "ci": interval(2),
           "lt5sdc": percent(1), "lt5hdv": percent(1), "mid510sdc": percent(1), "mid510hdv": percent(1),
           "speedsdc": fix(1), "speedhdv": fix(1), "duration": fix(1), "closingsdc": percent(1), "matcheddiff": fix(2)}
    for k, col in names.items():
        n.put(f"{key}.{k}", r[col], fmt[k])


def conference(n: Numbers) -> None:
    """The comparison of the conference paper: published values, the pre-specified reading of its detector (centre),
    the same without duplicates (dedup), and readings that keep ordinary lane changes (completion within 0.5 m: y05, by
    lateral speed: v; sdc = in the frame of the SDC's heading). On the development segments: the share of the events that
    are map-based cut-ins ahead of the target (real) or the segment's mined pair (pair), and the share of the map-based
    cut-ins that the reading finds (found)."""
    r = n.file("replication/replication.json")
    n.put("itsc.pub.scenarios", r["data"]["scenarios_published"], count)
    n.put("itsc.centre.scenarios", r["data"]["scenarios_kept"], count)
    pub = r["published"]
    names = {"nsdc": "n_av", "nhdv": "n_hdv", "gapsdc": "gap_av", "gaphdv": "gap_hdv", "lt5sdc": "lt5_av", "lt5hdv": "lt5_hdv",
             "speedsdc": "speed_av", "speedhdv": "speed_hdv", "closingsdc": "closing_share_av"}
    reading(n, "itsc.pub", pub, {**names, "duration": "duration"})
    n.derive("itsc.pub.diff", pub["gap_av"].value - pub["gap_hdv"].value, fix(2), f"{pub['gap_av'].source} - {pub['gap_hdv'].source}")
    n.derive("itsc.pub.matcheddiff", pub["matched_gap_av"].value - pub["matched_gap_hdv"].value, fix(2),
             f"{pub['matched_gap_av'].source} - {pub['matched_gap_hdv'].source}")
    for g, a in (("sdc", "av"), ("hdv", "hdv")):
        n.derive(f"itsc.pub.mid510{g}", pub[f"lt10_{a}"].value - pub[f"lt5_{a}"].value, percent(1),
                 f"{pub[f'lt10_{a}'].source} - {pub[f'lt5_{a}'].source}")
    own = {**names, "diff": "gap_diff", "ci": "gap_diff_ci", "mid510sdc": "b5_10_av", "mid510hdv": "b5_10_hdv", "matcheddiff": "matched_diff"}
    for k, x in (("centre", r["centre_outcomes"]), ("dedup", r["centre_dedup"])):
        reading(n, f"itsc.{k}", x, {**own, "duration": "duration_av"})
    n.put("itsc.centre.passed", r["criteria_passed"], count)
    for i, name in enumerate(r["criteria"].value, start=1):
        if not name.startswith(f"R{i} "):
            raise ValueError(f"{r['criteria'].source}: criterion {i} is named {name!r}")
        n.put(f"itsc.centre.R{i}", r["criteria"][name], yes)
    n.derive("itsc.criteria", len(r["criteria"].value), count, f"number of entries of {r['criteria'].source}")
    d = r["centre_dedup"]["duplicates_removed"]
    n.put("itsc.dedup.removed", d, count)
    n.derive("itsc.dedup.share", d.value / (d.value + r["centre_dedup"]["events"].value), percent(),
             f"{d.source} / ({d.source} + {r['centre_dedup']['events'].source})")
    fam = r["family"]
    n.put("itsc.family.readings", fam["settings"], count)
    n.put("itsc.family.negative", fam["share_negative_difference"], percent())
    for i, k in enumerate(("min", "median", "max")):
        n.put(f"itsc.family.diff{k}", fam["gap_diff_min_median_max"][i], fix(2))
    for g, a in (("sdc", "av"), ("hdv", "hdv")):
        n.put(f"itsc.centre.pairshare{g}", r["mining"][f"share_pair_{a}"], percent())
        n.put(f"itsc.centre.pairgap{g}", r["mining"][f"{a}_pair"]["gap_median"], fix(2))

    nl = n.file("replication/normal_lc.json")
    n.put("itsc.normal.readings", nl["readings"], count)
    table = n.file("replication/normal_lc_criteria.csv")
    labels = [row["label"] for row in table.value]
    for label, k in (("thr=1.85,stab=y05", "y05"), ("thr=1.85,stab=v", "v"), ("thr=1.85,stab=y05,axis=sdc", "y05sdc"),
                     ("thr=1.85,stab=v,axis=sdc", "vsdc")):
        reading(n, f"itsc.{k}", nl["windows_representative"][label], {**own, "duration": "duration_av"})
        row = table[labels.index(label)]
        n.put(f"itsc.{k}.passed", Node(int(row["passed_dedup"].value), row.file, (*row.path, "passed_dedup")), count)
        for i in range(1, 8):
            n.put(f"itsc.{k}.R{i}", Node(row[f"R{i}"].value == "True", row.file, (*row.path, f"R{i}")), yes)
        for g, a in (("sdc", "av"), ("hdv", "hdv")):
            for name, col in (("real", "share_A"), ("pair", "share_pair"), ("found", "recall")):
                n.put(f"itsc.{k}.{name}.{g}", nl["dev_representative"][label][f"{a}_{col}" if name != "found" else f"{col}_{a}"], percent())
    crit = nl["windows_criteria"]
    if crit["passing_all_seven_dedup"].value != sum(int(row["passed_dedup"]) == 7 for row in table.value):
        raise ValueError(f"{crit.source} and {table.source} disagree on the readings that pass all criteria")
    n.put("itsc.pass.n", crit["passing_all_seven_dedup"], count)
    n.put("itsc.pass.raw", crit["passing_all_seven_raw"], count)
    for i, k in enumerate(("min", "max")):
        n.put(f"itsc.pass.nsdc{k}", crit["passing_n_av_range"][i], count)
        n.put(f"itsc.pass.nhdv{k}", crit["passing_n_hdv_range"][i], count)
        n.put(f"itsc.pass.duration{k}", crit["passing_duration_range"][i], fix(1))
        for g, col in (("sdc", "passing_n_av_range"), ("hdv", "passing_n_hdv_range")):
            pub_n = pub["n_av" if g == "sdc" else "n_hdv"]
            n.derive(f"itsc.pass.times{g}{k}", crit[col][i].value / pub_n.value, fix(1), f"{crit[col][i].source} / {pub_n.source}")
    p = nl["dev_passing_readings"]
    n.put("itsc.pass.real.sdc", p["av_share_A_median"], percent())
    n.put("itsc.pass.real.hdv", p["hdv_share_A_median"], percent())
    n.put("itsc.pass.pair.sdc", p["av_share_pair_median"], percent())
    n.put("itsc.pass.pair.hdv", p["hdv_share_pair_median"], percent())
    n.put("itsc.pass.found.sdc", p["recall_av_median"], percent())
    n.put("itsc.pass.found.hdv", p["recall_hdv_median"], percent())
    n.put("itsc.pass.diffreal", p["diff_A_median"], fix(2))
    n.put("itsc.pass.diffrealrange", p["diff_A_range"], interval(2))
    for m, k in (("all", "all"), ("pair", "pair"), ("one_mined", "one"), ("neither_mined", "neither")):
        x = nl["dev_map_based_reference"][m]
        n.put(f"itsc.map.{k}.nsdc", x["n_av"], count)
        n.put(f"itsc.map.{k}.nhdv", x["n_hdv"], count)
        n.put(f"itsc.map.{k}.gapsdc", x["gap_av"], fix(2))
        n.put(f"itsc.map.{k}.gaphdv", x["gap_hdv"], fix(2))
        n.put(f"itsc.map.{k}.diff", x["diff"], fix(2))
        n.put(f"itsc.map.{k}.ci", x["diff_ci"], interval(2))
    rec = n.file("replication/reconciliation.json")["readings"]
    for label, k in (("centre: thr=1.85,target_moving=True", "centre"), ("thr=2.25,stab=v,target_moving=True,axis=sdc", "closest")):
        for name, follower, g in (("sdc_target", "sdc_follower", "sdc"), ("other_target", "other_follower", "hdv")):
            n.put(f"itsc.{k}.real.{g}", rec[label]["speed_filter"][name]["share_A"], percent())
            n.put(f"itsc.{k}.found.{g}", rec[label]["recall_of_map_based_cut_ins"][follower]["found"], percent())


def like_for_like(n: Numbers, s: str) -> None:
    """s46, deviations D4 and V2: H1 between followers recorded alike."""
    x = n.block(s, "alike", "post_hoc_h1_like_for_like")
    if x is None:
        return
    recorded_alike(n, s, x)
    q = main_comparison(x)
    n.derive(f"like.{s}.{ROADS[MAIN]}.beside.reading", reads(q["log_odds_ratio"].value, q["se"].value, n.entries["H1.bounds"]["value"]), str,
             f"rule of deviation D4 applied to {q.source}")


def recorded_alike(n: Numbers, s: str, x: Node) -> None:
    """A block of womdcut/like_for_like.py: the SDC (nuPlan: the ego) against human followers recorded alike, the steps from H1 to it, the
    control of its lane, the places along the road, how long records last, and the weights of the cut-ins."""
    for road, r in ROADS.items():
        for rows in ("registered", "near"):
            for name in ("all_followers", "with_sdc", "beside_sdc"):
                events_or_none(n, f"step.{s}.{r}.{rows}.{DESIGNS[name]}", x["steps"][rows][road][name])
        for d, q in (*((d, x["designs"][road][name]) for name, d in DESIGNS.items()), ("lane", x["lane_control"][road])):
            for outcome, o in OUTCOMES.items():
                for how, e in ESTIMATORS.items():
                    events_or_none(n, f"like.{s}.{r}.{d}{o}{e}", q[outcome][how])
        for outcome in ("completed", "attempts"):
            for name, k in PLACES.items():
                q = x["by_place"][road][outcome][name]
                if shown(q):
                    odds(n, f"place.{s}.{r}.{k}{OUTCOMES[outcome]}", q, "ci95")
                    n.put(f"place.{s}.{r}.{k}{OUTCOMES[outcome]}.n", q["events"], count)
    q, key = main_comparison(x), f"like.{s}.{ROADS[MAIN]}.beside"
    if shown(q):
        every, fewer = (x["designs"][MAIN][d]["completed"]["conditional_logit"]["events_in_those_strata"]["hdv"] for d in ("beside_sdc", "beside_not_from_the_sdcs_lane"))
        n.derive(f"{key}.fromlane", every.value - fewer.value, count, f"{every.source} less {fewer.source}")
    c = x["lane_control"][MAIN]["completed"]["conditional_logit"]
    if shown(q):
        main_and_control(n, key, q, c)
    records = x["records"]["all_rows"]
    for name, g in FOLLOWERS.items():
        for i, t in enumerate(records["seconds_shown"].value):
            n.put(f"kept.{s}.{g}.t{t}", records["still_on_record"][name]["all"][i], percent())
            n.put(f"kept.{s}.{g}.near.t{t}", records["still_on_record"][name]["near"][i], percent())
            n.put(f"kept.{s}.{g}.line.t{t}", records["after_touching_the_line"][name]["still_on_record"][i], percent())
        n.put(f"kept.{s}.{g}.line.n", records["after_touching_the_line"][name]["attempts"], count)
        for outcome, o in (("completed", ""), ("attempts", ".try")):
            n.put(f"weight.{s}.{g}{o}.mean", x["weight"][MAIN][outcome][name]["mean"], fix(2))
            n.put(f"weight.{s}.{g}{o}.max", x["weight"][MAIN][outcome][name]["max"], fix(2))
        n.put(f"weight.{s}.{g}.need", x["need_s"][name]["median"], fix(1))


def main_and_control(n: Numbers, key: str, q: Node, c: Node) -> None:
    """The main comparison of D4 with its p-value and 90% interval, and its ratio to the control of the SDC's lane."""
    b, se = q["log_odds_ratio"].value, q["se"].value
    n.derive(f"{key}.p", math.erfc(abs(b / se) / math.sqrt(2)), pval, f"two-sided p of log_odds_ratio / se of {q.source}")
    n.derive(f"{key}.ci90", [math.exp(b - Z90 * se), math.exp(b + Z90 * se)], interval(2), f"90% interval of {q.source}")
    if shown(c):      # not planned: added once the control had come out above 1 in the confirmation part
        rest, sd = b - c["log_odds_ratio"].value, math.hypot(se, c["se"].value)
        how = f"{q.source} divided by {c.source}, the two taken as independent"
        n.derive(f"{key}.overlane.or", math.exp(rest), fix(2), how)
        n.derive(f"{key}.overlane.ci", [math.exp(rest - Z95 * sd), math.exp(rest + Z95 * sd)], interval(2), f"95% interval of {how}")


def lane(n: Numbers, s: str) -> None:
    """s54, deviations D5 and V3: the lane of the SDC told from the SDC."""
    if n.block(s, "lane", "together") is not None:
        lane_ratios(n, s, n.file(FILES[s]["lane"]))


def streets(n: Numbers, s: str) -> None:
    """s65, deviations D6 and V4: the errors over stretches of street, and what is left of the excess at equal habit of the lane and at equal speeds."""
    if n.block(s, "streets", "explained") is None:
        return
    f = n.file(FILES[s]["streets"])
    unit = f["main_unit"].value
    q = f["units"][unit]
    n.put(f"street.{s}.n", q["units"], count)
    n.put(f"street.{s}.others", q["others_on_the_unit_of_a_segment"], fix(0))
    n.put(f"street.{s}.largest", q["largest"], count)
    if (q := f["streets_of_the_development_subset"]).value is not None:
        n.put(f"shared.{s}.share", q[unit]["share"], percent())
        n.put(f"shared.{s}.median", q[unit]["median"], fix(0))
    q = f["over"][unit]
    for name, k in STREETS.items():
        for outcome in ("",) if name in HYPOTHESES else ("completed", "attempts"):
            r, o = (q["alike"][outcome][name], OUTCOMES[outcome]) if outcome else (q["registered"][name], "")
            first = f["over"]["segment"]
            first = first["alike"][outcome][name] if outcome else first["registered"][name]
            b, se = r["log_odds_ratio" if outcome else "estimate"].value, max(r["se"].value, first["se"].value)
            of = f"95% interval of {r.source}, with the larger of its standard errors over segment and {unit}"
            if outcome or name == "H1":
                n.derive(f"street.{s}.{k}{o}.ci", [math.exp(b - Z95 * se), math.exp(b + Z95 * se)], interval(2), of)
            else:
                n.derive(f"street.{s}.{k}.ci", [b - Z95 * se, b + Z95 * se], interval(3), of)
            for of, m in ((unit, ""), *((u, re.sub(r"\D", "", u)) for u in f["growth_of_the_standard_errors"].value if u != unit)):
                n.put(f"street.{s}.grow{m}.{k}{o}", f["growth_of_the_standard_errors"][of][f"{name} ({outcome})" if outcome else name], fix(2))
    grown = f["growth_of_the_standard_errors"][unit]
    for k, best in (("least", min), ("most", max)):
        n.derive(f"street.{s}.grow.{k}", best(grown[h].value for h in HYPOTHESES), fix(2), f"{k} of H1 to H5 in {grown.source}")
    left(n, s, f["explained"], ("segment", unit))
    for name, k in {"sdc": "sdc", "human_beside_sdc": "beside", "human_elsewhere": "else"}.items():
        q = f["explained"]["habits"][name]
        n.put(f"habit.{s}.{k}.share", q["share_in_the_lane"], percent())
        n.put(f"habit.{s}.{k}.others", q["other_trips_median"], fix(0))
        n.put(f"habit.{s}.{k}.none", q["without_another_trip"], percent())
    for name, (k, nd) in MANNER.items():
        fmt, ends = (percent(), interval(0, 100)) if nd is None else (fix(nd), interval(nd))
        q = [f["driving"]["between"][name][u] for u in ("segment", unit)]
        for of, who in (("first", "sdc"), ("second", "beside")):
            n.put(f"manner.{s}.{k}.{who}", q[0][of], fmt)
        less, se = -q[0]["difference"].value, max(r["se"].value for r in q)
        n.derive(f"manner.{s}.{k}.less", less, fmt, f"-{q[0]['difference'].source}")
        n.derive(f"manner.{s}.{k}.ci", [less - Z95 * se, less + Z95 * se], ends, f"95% interval of -{q[0]['difference'].source}, the larger of the errors over segment and {unit}")
    for outcome in ("completed", "attempts"):
        for k in ("total", "direct"):
            q = [f["driving"]["registered"][u][outcome][k] for u in ("segment", unit)]
            b, se = q[0]["log_odds_ratio"].value, max(r[e].value for r in q for e in ("se", "se_jackknife"))
            n.derive(f"manner.{s}.{k}{OUTCOMES[outcome]}.or", math.exp(b), fix(2), f"exp of {q[0].source}")
            n.derive(f"manner.{s}.{k}{OUTCOMES[outcome]}.ci", [math.exp(b - Z95 * se), math.exp(b + Z95 * se)], interval(2), f"95% interval of {q[0].source}, with the largest of its errors")
    q = f["explained"]["habits"]["tells_the_lane_of_the_sdc"]
    odds(n, f"habit.{s}.slope", q["slope"], "ci95")
    for j, v in enumerate(q["share_of_the_sdc_by_class"].value):
        if v is not None:
            n.derive(f"habit.{s}.class{j}", v, percent(), f"{q.source}/share_of_the_sdc_by_class")


def left(n: Numbers, s: str, x: Node, units: tuple[str, str]) -> None:
    """womdcut/other_trips.py: every model with the larger of its errors over the two units: D4's main comparison and by place, and D5's ratios."""
    def put(key: str, over: list[Node], log: str) -> None:
        if any(r.value is None or r[log].value is None for r in over):
            return
        b, se = over[0][log].value, max(r[k].value for r in over for k in ("se", "se_jackknife") if k in r)
        source = f"{over[0].source}, with the largest of its standard errors (sandwich and jackknife) over {' and '.join(units)}"
        n.derive(f"{key}.or", math.exp(b), fix(2), f"exp of {source}")
        n.derive(f"{key}.ci", [math.exp(b - Z95 * se), math.exp(b + Z95 * se)], interval(2), f"95% interval of {source}")

    ratios = [("added", "main", "sdc"), ("by_place", "place", "sdc"), *(("lane", k, name) for name, k in LANE_RATIOS.items())]
    for outcome in ("completed", "attempts"):
        for rows, r, of in ratios:
            models = [x["over"][u][outcome][rows] for u in units]
            for held, h in HELD.items():
                if held in models[0]:
                    key = f"left.{s}.{r}.{h}{OUTCOMES[outcome]}"
                    put(key, [m[held][of] for m in models], "log_odds_ratio")
                    if held in CHANGED:
                        put(f"{key}.change", [m[CHANGED[held]][of] for m in models], "log")
        models = [x["over"][u][outcome]["by_place"] for u in units]
        for held, h in SDC_APART.items():
            for of, k in {"sdc": "with", "sdc_where_nobody_is_beside_it": "without"}.items():
                if of in models[0][held]:
                    put(f"left.{s}.place.{h}.{k}{OUTCOMES[outcome]}", [m[held][of] for m in models], "log_odds_ratio")
    for rows, r in CASES.items() if "case" in x.value else ():                  # not read on the validation split
        n.put(f"left.{s}.case.{r}", x["case"][rows]["case"], str)


def shown(r: Node) -> bool:
    """There is an odds ratio, and it does not rest on too few cut-ins (`few`: the external plan gives their numbers only)."""
    return r["log_odds_ratio"].value is not None and not too_few(r)


def too_few(r: Node) -> bool:
    return "few" in r and bool(r["few"].value)


def lane_ratios(n: Numbers, s: str, f: Node) -> None:
    """womdcut/lane_match.py: estimates(), and main_checks() and the lanes to the kerb where they are."""
    x = f["together"]
    for along, a in LANE_ALONG.items():
        for way, w in LANE_WAYS.items():
            for outcome in ("completed", "completed_unweighted", "attempts"):
                q = x[along][way][outcome]
                for name, k in LANE_RATIOS.items() if not too_few(q) else ():
                    key = f"lane.{s}.{a}{k}{w}{OUTCOMES[outcome]}"
                    if q[name]["log_odds_ratio"].value is None:
                        continue
                    odds(n, key, q[name], "ci95")
                    b, se = q[name]["log_odds_ratio"].value, q[name]["se"].value
                    n.derive(f"{key}.ci90", [math.exp(b - Z90 * se), math.exp(b + Z90 * se)], interval(2), f"90% interval of {q[name].source}")
                    n.derive(f"{key}.p", math.erfc(abs(b / se) / math.sqrt(2)), pval, f"two-sided p of log_odds_ratio / se of {q[name].source}")
                for who, k in {"sdc": "sdc", "own": "own", "neighbour": "next", "other": "third"}.items():
                    n.put(f"lane.{s}.{a}n{w}{OUTCOMES[outcome]}.{k}", q["events_in_those_strata"][who], count)
    for name, v in LANE_VARIANTS.items():
        for outcome in ("completed", "attempts"):
            q = f["variants"][name][outcome]
            for ratio, k in {**LANE_RATIOS, "lane_30_60_m": "own.far"}.items():
                if ratio in q and not too_few(q) and q[ratio]["log_odds_ratio"].value is not None:
                    odds(n, f"lane.{s}.{v}.{k}{OUTCOMES[outcome]}", q[ratio], "ci95")
    for limits, a in LANE_RANGES.items():
        for pair, k in {"sdc_vs_neighbour": "next", "sdc_vs_others": "others"}.items():
            q = f["lane"][limits]["map"][pair]["completed"]
            if shown(q):
                odds(n, f"lane.{s}.pair.{a}.{k}", q, "ci95")
                odds(n, f"lane.{s}.pair.{a}.{k}.rest", q["beyond_the_lane"], "ci95")
    for name, k in LANE_CHECKS.items() if "main_checks" in f else ():
        q = f["main_checks"][name]["completed"]
        if shown(q):
            odds(n, f"lane.{s}.check.{k}", q, "ci95")
    if "lanes_to_the_kerb" in f:
        kerb_lanes(n, f"kerb.{s}", f["lanes_to_the_kerb"], f["lanes_to_the_kerb"]["lanes"])


def kerb_lanes(n: Numbers, key: str, by_outcome: Node, rows: Node) -> None:
    """womdcut/beside.py: the estimators that the file has (WOMD's know nothing of other days) for completed cut-ins and for attempts, and how the rows lie
    over the lanes to the kerb."""
    for outcome in ("completed", "attempts"):
        for name in (e for e in KERB if e in by_outcome[outcome].value):
            k = KERB[name]
            events_by_place(n, f"{key}.{k}{OUTCOMES[outcome]}", by_outcome[outcome][name])
    for g in GROUPS:
        for name, k in KERB_LANES.items():
            n.put(f"{key}.rows.{g}.{k}", rows[g][name], percent())


def events_by_place(n: Numbers, key: str, r: Node) -> None:
    """An odds ratio of womdcut/beside.py with its interval and the cut-ins of the three kinds of follower; only these where they are too few."""
    if shown(r):
        odds(n, key, r, "ci95")
    for name, k in KERB_EVENTS.items():
        n.put(f"{key}.{k}", r["events_in_those_strata"][name], count)


def at_equal_speeds(n: Numbers, key: str, r: Node) -> None:
    """womdcut/beside.py, at_equal_speeds(): the odds ratio with the speeds held, or these and the room ahead, and its ratio to the one without them."""
    events_by_place(n, key, r)
    by = r["above_the_one_without"]
    if shown(r) and by.value is not None and by["se"].value:
        log, side, source = by["log"].value, reach(r) * by["se"].value, f"exp of {by['log'].source}"
        n.derive(f"{key}.change.or", math.exp(log), fix(2), source)
        n.derive(f"{key}.change.ci", [math.exp(log - side), math.exp(log + side)], interval(2), source)


def lane_background(n: Numbers) -> None:
    """What the control of the lane gives around ordinary vehicles (s55) and in simulated traffic in which nobody knows the SDC (s56)."""
    x = n.file(YARDSTICK)["control"]
    for outcome in ("completed", "attempts"):
        for name, k in YARD.items():
            q, key = x[outcome][name], f"yard.{k}{OUTCOMES[outcome]}"
            odds(n, key, q, "ci95")
            for side, e in (("in_its_lane", "nin"), ("in_other_lanes", "nout")):
                n.put(f"{key}.{e}", q["events_in_those_strata"][side], count)
    # the SDC, or a human follower in its lane, against the vehicles beside it or a human follower in a neighbour's lane
    for name, k in {"the_sdc_against_those_beside_it": "sdc", "its_lane_against_a_neighbours_ahead_15_60_m": "ahead"}.items():
        for what, w, nd in (("speed", "speed", 1), ("room", "room", 0)):
            q = n.file(YARDSTICK)["contrasts"][name][what]
            for end, e in (("first", "own"), ("second", "other")):
                n.put(f"yard.{w}.{k}.{e}", q[end], fix(nd))
            n.derive(f"yard.{w}.{k}.less", -q["difference"].value, fix(nd), f"-{q['difference'].source}")
    shown_errors = [n.file(LANE_SIMULATION)["cases"][name][e]["se_of_log"] for name in TRAFFIC_SHOWN for e in ("main", "ahead.lane", "ahead.beyond_the_lane")]
    for end, of in (("least", min), ("most", max)):
        n.derive(f"lsim.se.{end}", of(e.value for e in shown_errors), fix(2), f"{end} se_of_log of the cases that the supplement gives, {LANE_SIMULATION}")
    for name, k in TRAFFIC.items():
        q = n.file(LANE_SIMULATION)["cases"][name]
        n.derive(f"lsim.{k}.speed", q["speed_m_s"]["sdc"].value / q["speed_m_s"]["all"].value - 1, percent(), f"{q['speed_m_s'].source}: sdc / all - 1")
        for e in ("main", "control"):
            n.put(f"lsim.{k}.{e}", q[e]["odds_ratio"], fix(2))
        for along, a in (("ahead", ""), ("ahead_and_behind", "behind.")):
            for ratio, r in LANE_RATIOS.items():
                n.put(f"lsim.{k}.{a}{r}", q[f"{along}.{ratio}"]["odds_ratio"], fix(2))


def slower_vehicle(n: Numbers) -> None:
    """What is left of the odds ratio of a slower SDC in simulated traffic at equal speeds, and with equal room ahead of the followers (s66)."""
    of = {"added": "main", "by_place": "place", "lane": "own", "beyond_the_lane": "beyond", "sdc_vs_beside": "total"}
    for name in n.file(SLOWER)["cases"].value:
        q, k = n.file(SLOWER)["cases"][name], TRAFFIC[name]
        for rows, r in of.items():
            for held, h in {"nothing": "none", "speeds": "speed", "room": "room", "speeds_and_room": "both"}.items():
                n.put(f"hsim.{k}.{r}.{h}", q[rows][held]["odds_ratio"], fix(2))


def main_comparison(x: Node) -> Node:
    """The estimate of D4 that is read, from post_hoc_h1_like_for_like."""
    return x["designs"][MAIN]["beside_sdc"]["completed"]["conditional_logit"]


def both_samples(n: Numbers) -> None:
    """Deviation V2: the mean of the main comparisons on the confirmation part and the validation split, by inverse variance."""
    blocks = [n.block(s, "alike", "post_hoc_h1_like_for_like") for s in ("conf", "val")]
    if None in blocks:
        return
    b, se = zip(*((q["log_odds_ratio"].value, q["se"].value) for q in map(main_comparison, blocks)), strict=True)
    w = [1 / v ** 2 for v in se]
    mean, sd = sum(a * c for a, c in zip(b, w, strict=True)) / sum(w), 1 / math.sqrt(sum(w))
    how = "inverse-variance mean of the main comparisons of D4 on the confirmation part and the validation split"
    n.derive("like.both.out.beside.or", math.exp(mean), fix(2), how)
    n.derive("like.both.out.beside.ci", [math.exp(mean - Z95 * sd), math.exp(mean + Z95 * sd)], interval(2), f"95% interval of the {how}")


def seen_twice(n: Numbers) -> None:
    """What detection does to H3's measure on nuPlan (scripts/s58_nuplan_errors.py)."""
    x = n.file(SEEN_TWICE)
    for name, k in FAR.items():
        n.put(f"twice.{k}.b", x["seen_minus_own_of_moving_cars"][name]["mean"], fix(2))
    n.put("twice.vehicles", x["vehicles"], count)
    n.put("twice.pairs", x["pairs_of_segments"], count)
    n.put("twice.response.b", x["response_seen_minus_own"]["all"]["mean"], fix(3))
    for k, name in enumerate((q for q in x["seen_minus_own_of_moving_cars"].value if q.startswith("rough_")), 1):
        n.put(f"twice.rough.{k}.b", x["seen_minus_own_of_moving_cars"][name]["mean"], fix(2))


def detection_check(n: Numbers) -> None:
    """The correction of nuPlan's H3 on followers whose answer is known (qc/nuplan_detection_check.py)."""
    x = n.file(DETECTION)
    rougher, cases = x["followers_of_mini"]["rougher"], x["left_over"]
    n.put("check.rougher.or", rougher["ratio"], fix(2))
    n.put("check.rougher.ci", rougher["ci95"], interval(2))
    n.derive("check.cases", len(cases.value), count, "number of the cases of left_over")
    for k, name in (("does", "detection_does"), ("left", "by_roughness"), ("place", "by_place")):
        v = [cases[q][name].value for q in cases.value]
        for end, f in (("min", min), ("max", max)):
            n.derive(f"check.{k}.{end}", f(v), fix(2), f"{end} of {name} over the cases of left_over")


def side_numbers(n: Numbers) -> None:
    """The lanes of the SDC and of those beside it on WOMD's development subset (qc/external_side_numbers.py)."""
    x = n.file(SIDE)
    for name, k in KERB_LANES.items():
        for g, who in zip(GROUPS, ("sdc", "beside_it"), strict=True):
            n.put(f"side.rows.{g}.{k}", x["lanes"][name][who], percent())
    for lanes, k in (("alike", "alone"), ("by_place", "alone.place")):
        n.put(f"side.{k}", x["without_an_effect_of_the_sdc"][lanes]["beside"], fix(2))


def nuplan_design(n: Numbers) -> None:
    """The design of nuPlan's first question on the rows of mini (scripts/s57_nuplan_design.py): lanes to the kerb and simulated studies of the size of val + test."""
    x = n.file(NUPLAN_DESIGN)
    for name, k in KERB_LANES.items():
        for g in GROUPS:
            n.put(f"design.rows.{g}.{k}", x["lanes"][g][name], percent())
        if name != "two":
            odds(n, f"design.odds.{k}", x["odds_by_lane"]["alike"]["against_two_lanes_to_the_kerb"][name], "ci95")
    for lanes, k in (("alike", "alone"), ("by_place", "alone.place")):
        n.put(f"design.{k}", x["without_an_effect_of_the_ego"][lanes]["beside"], fix(2))
    for estimator, k in ((WITHOUT_DAYS, ""), (PLANNED, ".planned")):
        n.put(f"design.single{k}", x["without_an_effect_of_the_ego"]["single_lanes"][estimator], fix(2))
    for o, k in {"completed": "", "attempts": ".try"}.items():
        n.put(f"design.gain{k}", x["single_lanes"][o]["mini"]["gain"], fix(1))
        n.put(f"design.gain{k}.chance", x["single_lanes"][o]["sd 0.0"]["gain"], fix(1))
    for case, k in DESIGN_CASES.items():
        more = case.replace("single lanes", "single lanes, 1.33") if "single" in case else f"{case}, 1.33"
        for estimator, e in ((PLANNED, ""), (WITHOUT_DAYS, ".without")):
            none, some = (x["studies"][c][estimator] for c in (case, more))
            n.put(f"design{k}{e}.se", none["mean_se"], fix(3))
            n.put(f"design{k}{e}.equivalent", none["equivalent"], percent())
            n.put(f"design{k}{e}.found", some["difference_above_1"], percent())
            n.put(f"design{k}{e}.covers", none["interval_holds_the_truth"], percent())
    held = [x["studies"][c][PLANNED]["interval_holds_the_truth"].value for c in DESIGN_RATIOS]
    n.derive("design.covers.all", round(sum(held) / len(held), 4), percent(), f"mean of interval_holds_the_truth over {len(held)} cases of results/{NUPLAN_DESIGN}#/studies, {PLANNED}")
    n.derive("design.studies.all", sum(x["studies"][c][PLANNED]["studies"].value for c in DESIGN_RATIOS), count, f"their studies in results/{NUPLAN_DESIGN}")


def nuplan(n: Numbers) -> None:
    """The nuPlan part of the external plan (scripts/s62_nuplan_h1.py): the ego, driven by hand, in the place of the SDC."""
    if not (n.results / NUPLAN).exists():
        n.pending.append(f"results/{NUPLAN} (s62, after the tag prereg-v1-external)")
        return
    x = n.file(NUPLAN)
    for block, o in (("first_question", ""), ("attempts_by_the_same_rule", ".try")):
        q = x[block]
        first(n, f"nu.N1{o}", q)
        n.put(f"nu.reading{o}", q["reading"]["row"], row)
    over_with_street_errors(n, x)
    for h in ("H2", "H3", "H4"):
        q = x["second_question"][h]
        for k, name, fmt in (("ci90", "ci90", interval(3)), ("pholm", "p_holm", pval), ("decision", "decision", str), ("reading", "row", row)):
            n.put(f"nu.{h}.{k}", q[name], fmt)
        plain_interval(n, f"nu.{h}", q)
        for g in GROUPS:
            n.put(f"nu.{h}.n{g}", x["responses"][h][f"n_{g}"], count)
        if "detection" in q:                                            # how much lower the ego's values come out as if detected
            n.derive(f"nu.{h}.detect", -q["detection"]["mean_change"].value, fix(2), f"-{q['detection']['mean_change'].source}")
        if "by_its_own_track" in q:
            plain_interval(n, f"nu.{h}.own", q["by_its_own_track"])
            n.put(f"nu.{h}.own.reading", q["by_its_own_track"]["row"], row)
            n.put(f"nu.{h}.own.minus.b", q["by_its_own_track"]["minus_womd"]["estimate"], fix(3))
            n.put(f"nu.{h}.own.minus.ci", q["by_its_own_track"]["minus_womd"]["ci95"], interval(3))
    difference(n, "nu.H5", x["responses"]["H5"])
    for h in HYPOTHESES[1:]:
        for limit, k in LIMITS.items():
            difference(n, f"near.nu.{k}.{h}", x["responses_near_the_ego"][limit][h])
        q = x["responses" if h == "H5" else "second_question"][h]["minus_womd"]
        n.put(f"nu.{h}.minus.b", q["estimate"], fix(3))
        n.put(f"nu.{h}.minus.ci", q["ci95"], interval(3))
    events_or_none(n, "nu.H1", x["registered"])
    beside_womd(n, "nu.H1.over", x["registered"])
    for outcome in ("completed", "attempts"):
        for name, k in KERB.items():
            beside_womd(n, f"kerb.nu.{k}{OUTCOMES[outcome]}.over", x["estimators"][outcome][name])
    apart = x["taken_apart"]
    kerb_lanes(n, "kerb.nu", x["estimators"], apart["lanes"])
    for name, k in APART.items():
        if apart[name].value is not None:
            events_by_place(n, f"nu.apart.{k}", apart[name])
    for band, k in {"cutter_speed": "speed", "lag_gap": "gap"}.items():
        for name in apart["by_band"][band].value:
            events_by_place(n, f"nu.{k}.{''.join(re.findall('[a-z0-9]+', name))}", apart["by_band"][band][name])
    n.put("nu.n.units", apart["units_with_a_cut_in"], count)
    for outcome, o in (("completed", ""), ("attempts", ".try")):
        q = x["estimators"][outcome][PLANNED]
        if "other_days" in q:                                                       # the covariate of the cut-ins of other days
            n.put(f"nu.days{o}.power", q["other_days"]["power"], fix(2))
            n.put(f"nu.days{o}.gain", q["other_days"]["gain"], fix(1))
        for held, key in {"at_equal_speeds": "pace", "at_equal_speeds_and_room": "manner"}.items():
            for name, k in {PLANNED: "", WITHOUT_DAYS: ".without", "beside": ".beside"}.items() if held in apart else ():
                at_equal_speeds(n, f"nu.{key}{k}{o}", apart[held][outcome][name])
    if apart["drives_that_met_as_one"].value is not None:
        for city in apart["drives_that_met_as_one"]["by_city"].value:
            for name, k, fmt in (("clusters", "clusters", count), ("share_of_the_largest", "largest", percent())):
                n.put(f"nu.apart.metasone.{city.replace('_', '')}.{k}", apart["drives_that_met_as_one"]["by_city"][city][name], fmt)
    for name, k in {"without_one_day_of_a_vehicle": "oneday", "without_one_stretch": "onestretch"}.items():
        if not too_few(x["first_question"]["N1"]) and apart[name].value is not None:
            for end in ("smallest", "largest"):
                odds(n, f"nu.apart.{k}.{end}", apart[name][end], "ci95")
            unit = {"oneday": "days", "onestretch": "stretches"}[k]
            if "se_by_refits" in apart[name] and f"se_over_{unit}" in x["first_question"]["N1"]:          # the check of the standard errors that the plan reports
                n.put(f"nu.se.{unit}", x["first_question"]["N1"][f"se_over_{unit}"], fix(3))
                n.put(f"nu.se.{unit}.refit", apart[name]["se_by_refits"], fix(3))
    if "by_city" in (q := apart["drives_that_met_as_one"]) and "las_vegas" in q["by_city"]:
        n.put("nu.met.clusters", q["by_city"]["las_vegas"]["clusters"], count)
        n.put("nu.met.largest", q["by_city"]["las_vegas"]["share_of_the_largest"], percent())
    for name, (k, nd) in {"speed_m_s": ("speed", 1), "gap_ahead_m": ("room", 0), "headway_s": ("headway", 1)}.items():
        q = apart["how_the_ego_drives"][name]
        for who, g in (("reference", "sdc"), ("beside_it", "hdv"), ("difference", "diff")):
            n.put(f"nu.drives.{k}.{g}", q[who], fix(nd))
        n.put(f"nu.drives.{k}.ci", q["ci95"], interval(nd + 1))         # one digit more, so that a limit does not read 0
    for city in x["by_city"].value or ():
        if x["by_city"][city].value is not None:
            events_by_place(n, f"nu.city.{city.replace('_', '')}", x["by_city"][city])
    recorded_alike(n, "nu", x["like_for_like"])
    for road, r in ROADS.items():
        for name, d in (*DESIGNS.items(), ("lane", "lane")):
            q = (x["like_for_like"]["lane_control"][road] if d == "lane" else x["like_for_like"]["designs"][road][name])["completed"]["conditional_logit"]
            beside_womd(n, f"like.nu.{r}.{d}.over", q)
    if x["lane"].value is not None:
        lane_ratios(n, "nu", x["lane"])
        q = x["lane"]["together"]["ahead"]["map"]["completed"]
        for name, k in LANE_RATIOS.items() if not too_few(q) else ():
            beside_womd(n, f"lane.nu.{k}.over", q[name])
    for name, k, fmt in (("segments",) * 2 + (count,), ("logs",) * 2 + (count,), ("drives",) * 2 + (count,), ("hours",) * 2 + (fix(1),), ("days_of_a_vehicle", "days", count),
                         ("stretches_of_road", "stretches", count)) if "data" in x else ():
        n.put(f"nu.n.{k}", x["data"][name], fmt)
    for g in GROUPS:
        for name, k, fmt in (("rows", "rows", count), ("opportunity_hours", "hours", fix(1)), ("cut_ins", "onsets", count), ("per_1000_s", "rate", fix(2))):
            n.put(f"nu.{k}.{g}", x["rows"][g][name], fmt)
        n.put(f"nu.completion.{g}", x["attempts"]["share_completed_of_resolved"][g], percent())


def first(n: Numbers, key: str, q: Node) -> None:
    """The first question of the external plan, or the same for attempts: the estimate, its rule, and its ratios to WOMD's counterpart. Given also where
    it rests on few cut-ins (the plan leaves out only secondary ones)."""
    r = q["N1"]
    if r["log_odds_ratio"].value is not None:
        odds(n, key, r, "ci95")
        n.put(f"{key}.ci90", r["ci90"], interval(2))
        n.put(f"{key}.p", r["p"], pval)
    n.put(f"{key}.decision", r["decision"], str)
    for name, k in KERB_EVENTS.items():
        n.put(f"{key}.{k}", r["events_in_those_strata"][name], count)
    for name, k in (("over_womd", "over"), ("over_both_womd_samples", "both")):
        if name in q and q[name].value is not None:
            over(n, f"{key}.{k}", q[name])
            odds(n, f"{key}.{k}.womd", q[name]["womd"], "ci95")


def over_with_street_errors(n: Numbers, x: Node) -> None:
    """N1's ratio to WOMD's counterpart with the error over stretches of street that deviation D6 gives this counterpart, if that is the larger one (external
    plan, section 3); degrees of freedom by Welch and Satterthwaite, WOMD's error as normal, as in womdcut/nuplan_h1.py."""
    rel = FILES["conf"]["streets"]
    if not (n.results / rel).exists():
        return
    f = n.file(rel)
    for block, outcome, o in (("first_question", "completed", ""), ("attempts_by_the_same_rule", "attempts", ".try")):
        r, w = x[block]["N1"], x[block]["over_womd"]
        street = f["over"][f["main_unit"].value]["alike"][outcome]["by_place"]["se"]
        if street.value <= w["womd"]["se"].value or r["log_odds_ratio"].value is None:
            continue
        log, se = w["log_ratio"].value, math.hypot(r["se"].value, street.value)
        half = float(student.ppf(0.975, se ** 4 / (r["se"].value ** 4 / r["df"].value))) * se
        n.derive(f"nu.N1{o}.over.street.ci", [math.exp(log - half), math.exp(log + half)], interval(2), f"95% interval of {w['log_ratio'].source} with {street.source}")


def beside_womd(n: Numbers, key: str, r: Node) -> None:
    """The ratio of an estimate on nuPlan to WOMD's, where there is one and both rest on enough cut-ins."""
    if not too_few(r) and "over_womd" in r and r["over_womd"].value is not None:
        over(n, key, r["over_womd"])


def tgsim(n: Numbers) -> None:
    """The TGSIM part of the external plan (scripts/s63_tgsim_bench.py): how large an excess the view from one car creates."""
    if not (n.results / BENCH).exists():
        n.pending.append(f"results/{BENCH} (s63, after the tag prereg-v1-external)")
        return
    main = n.file(BENCH)["main"]
    names = {**DESIGNS, "registered": "registered", "lane_control": "lane"}
    outcomes = {"completed": "", "completed_unweighted": ".plain", "attempts": ".try", "attempts_unweighted": ".try.plain"}
    for setting, designs in main["odds_ratios"].value.items():
        for design, x in designs.items():
            for outcome in x if design in names else ():
                q = main["odds_ratios"][setting][design][outcome]
                key = f"tg.{setting}.{names[design]}{'' if design == 'registered' else outcomes[outcome]}"
                odds(n, key, q["odds_ratio"], "ci95", "value")
                if "B" in q:
                    odds(n, f"{key}.B", q["B"], "ci95", "value")
                if "planted_kept" in q:
                    n.put(f"{key}.kept", q["planted_kept"]["value"], percent())
                    n.put(f"{key}.kept.ci", q["planted_kept"]["ci95"], lambda v: f"{dec(v[0], 0, 100)} to {dec(v[1], 0, 100)}" + r"\%")
    for name in ("windows", "cars"):
        n.put(f"tg.n.{name}", main[name], count)
    others = n.file(BENCH)["other_sets"] if "other_sets" in n.file(BENCH) else Node({}, BENCH)
    # the plan reports the first two of these beside the result; the third holds most of its cut-ins (the dry run has one site and no other sets)
    for name, k in (("all_sites", "all"), ("6a6e-vfvi", "dev"), ("9uas-hf8b", "one")):
        for setting in ("range", "womd", "published") if name in others else ():
            for design, outcome, d in (("registered", "completed_unweighted", "registered"), ("beside_sdc", "completed", "beside")):
                q = others[name]["odds_ratios"][setting][design][outcome]
                if "B" in q and "ci95" in q["B"]:
                    odds(n, f"tg.{k}.{setting}.{d}.B", q["B"], "ci95", "value")
    for x, k in ((main, "cutins"), *(((others["9uas-hf8b"], "cutins.one"),) if "9uas-hf8b" in others else ())):
        n.put(f"tg.n.{k}", x["odds_ratios"]["complete"]["beside_sdc"]["completed"]["events"][0], count)
    said = main["statements"]
    for setting in ("womd", "published"):                               # T1, T2: WOMD's odds ratio over B
        for name, key in (("registered", "registered"), ("main", "beside")):
            if said[setting][name].value is not None:
                odds(n, f"tg.{setting}.{key}.left", said[setting][name]["womd_over_B"], "ci95", "value")
    for h in ("H2", "H3"):                                              # T3, T4: the difference that measurement creates
        if h in said and said[h].value is not None:
            n.put(f"tg.made.{h}.b", said[h]["made_by_measurement"], fix(3))
            n.put(f"tg.made.{h}.ci", said[h]["ci95"], interval(3))


def over(n: Numbers, key: str, r: Node) -> None:
    """A ratio of two odds ratios with its interval; rounded once, from its logarithm."""
    n.derive(f"{key}.or", math.exp(r["log_ratio"].value), fix(2), f"exp of {r['log_ratio'].source}")
    n.put(f"{key}.ci", r["ci95"], interval(2))


def excess(n: Numbers) -> None:
    """The share of the cut-ins ahead of the SDC beyond the rate ahead of the vehicles beside it, 1 - 1/odds ratio (main comparison of D4)."""
    x = n.block("conf", "alike", "post_hoc_h1_like_for_like")
    if x is None:
        return
    q = main_comparison(x)
    for k, z in (("", 0.0), (".lo", -Z95), (".hi", Z95)):
        n.derive(f"like.conf.out.beside.excess{k}", 1 - math.exp(-(q["log_odds_ratio"].value + z * q["se"].value)), percent(),
                 f"1 - 1 / odds ratio of {q.source}{', limit of its 95% interval' if k else ''}")


def reads(log: float, se: float, bounds: list[float]) -> str:
    """The reading that deviation D4 fixes for its main comparison: the decision rule of the plan for one estimate."""
    inside = bounds[0] < math.exp(log - Z90 * se) and math.exp(log + Z90 * se) < bounds[1]
    if abs(log) > Z95 * se:
        return ("more" if log > 0 else "less") + " frequent" + (", by less than matters" if inside else "")
    return "no difference that matters" if inside else "undecided"


def events_or_none(n: Numbers, key: str, r: Node) -> None:
    """An odds ratio with its interval and the events it rests on; only these where it could not be estimated or they are too few."""
    if shown(r):
        odds(n, key, r, "ci95")
        for i, end in enumerate(("lo", "hi")):
            n.put(f"{key}.{end}", r["ci95"][i], fix(2))
    for g in GROUPS:
        n.put(f"{key}.n{g}", r["events_in_those_strata"][g], count)


def near_sdc(n: Numbers, s: str) -> None:
    """s48, deviations D4 and V2: H2 to H5 against pairs of human-driven vehicles whose follower is near the SDC."""
    x = n.block(s, "near", "post_hoc_near_sdc")
    if x is None:
        return
    for limit, k in LIMITS.items():
        for h in HYPOTHESES[1:]:
            difference(n, f"near.{s}.{k}.{h}", x[limit][h])


def reach(r: Node) -> float:
    """How many standard errors a 95% interval goes to either side: by Student's t distribution where the file has the degrees of freedom (both questions on
    nuPlan), else by the normal distribution."""
    return float(student.ppf(0.975, r["df"].value)) if "df" in r and r["df"].value else Z95


def plain_interval(n: Numbers, key: str, r: Node) -> None:
    """A difference from its estimate and standard error."""
    b, side = r["estimate"], reach(r) * r["se"].value
    n.put(f"{key}.b", b, fix(3))
    n.derive(f"{key}.ci", [b.value - side, b.value + side], interval(3), f"95% interval of {b.source}")


def difference(n: Numbers, key: str, r: Node) -> None:
    """An adjusted difference with its interval and the events of both groups; in words where a group has too few for a fit."""
    for g in GROUPS:
        n.put(f"{key}.n{g}", r[f"n_{g}"], count)
    if "estimate" in r:
        n.put(f"{key}.b", r["estimate"], fix(3))
        n.put(f"{key}.ci", r["ci95"], interval(3))
    else:
        for e, words in (("b", "too few"), ("ci", "")):
            n.derive(f"{key}.{e}", words, str, f"no estimate at {r.source}: a group with fewer than {MIN_EVENTS} events")


def more_checks(n: Numbers, s: str) -> None:
    """s46 and s48, deviations D4 and V2: the other checks of H1 as registered, and H2, H3 and H5 by whether the follower's record is complete."""
    x = n.block(s, "alike", "post_hoc_h1_lane_strata")
    if x is None:
        return
    blocks = {name: n.block(s, "alike", f"post_hoc_h1_{name}") for name in ("follower_size", "junction", "attempts", "records", "estimators")}
    odd = {**{k: x[name] for name, k in LANE_STRATA.items()}, "carsize": blocks["follower_size"]["human_followers_4_to_6_m"],
           "outside": blocks["junction"]["outside_junctions"], "inside": blocks["junction"]["in_junctions"],
           **{k: blocks["attempts"][name] for name, k in ATTEMPTS.items()}, "completion": blocks["attempts"]["completed_of_resolved"],
           "lost": blocks["records"]["odds_ratio_lost_cutter"], "lostcounted": blocks["records"]["h1_with_crossed_lost"]}
    for m in (30, 60):
        e = blocks["estimators"][f"within_{m}_m"]
        odd[f"m{m}.mh"] = e["within_segment"]
        for name, k in (("matched_segments", "segments"), ("matched_strata", "strata")):
            odd[f"m{m}.{k}"] = e[name]
    for k, q in odd.items():
        if "odds_ratio" not in q:                 # a logistic model that diverged
            continue
        odds(n, f"more.{s}.{k}", q, "ci95" if "ci95" in q else "ci")
        held = [name for name in q.value if name.endswith("_in_those_strata")]
        for g in GROUPS if held else ():
            n.put(f"more.{s}.{k}.n{g}", q[held[0]][g], count)
        if "events_sdc" in q:
            n.put(f"more.{s}.{k}.nsdc", q["events_sdc"], count)
            n.derive(f"more.{s}.{k}.nhdv", q["events"].value - q["events_sdc"].value, count, f"{q['events'].source} - {q['events_sdc'].source}")
    for g in GROUPS:
        n.put(f"more.{s}.completion.{g}", blocks["attempts"]["share_completed_of_resolved"][g], percent())
        n.put(f"more.{s}.lost.{g}", blocks["records"]["share_lost_cutter"][g], percent())
    c = n.block(s, "near", "post_hoc_complete_records")
    if c is None:
        return
    for name, k in COMPLETE.items():
        for h, (group, measure) in MEASURES.items():
            difference(n, f"more.{s}.{k}.{h}", c[name][group]["regression"][measure])


def is_post_hoc(key: str) -> bool:
    """The key belongs to a post hoc block (deviations D3, D4, V1 and V2), which may not exist yet."""
    return POST_HOC.match(key) is not None


def compare_post_hoc(n: Numbers, s: str) -> None:
    """Deviations D3 and V1 must leave the earlier blocks unchanged, and their new blocks must agree with H1 and with the
    gap bands: a warning for every disagreement."""
    f, out = FILES[s], []
    for new, old in (("post_checks", "checks"), ("post_headway", "headway")):
        if f[new] != f[old] and (n.results / f[new]).exists():
            a, b = n.file(f[new]).value, n.file(f[old]).value
            out += [f"{f[new]}: block {k} differs from {f[old]}" for k in b if k not in ("note", "provenance") and a.get(k) != b[k]]
    x, b = n.block(s, "post_checks", "post_hoc_h1_extra_strata"), n.block(s, "post_checks", "post_hoc_h1_balance")
    if x is not None and x["as_H1"]["log_odds_ratio"].value != n.file(f["family"])["hypotheses"]["H1"]["estimate"].value:
        out.append(f"{f['post_checks']}: as_H1 is not H1 of {f['family']}")
    if b is not None and any(b[g]["cut_ins"].value != n.entries[f"H1.{s}.onsets.{g}"]["value"] for g in GROUPS):
        out.append(f"{f['post_checks']}: the cut-ins of the balance block are not those of {f['gap']}")
    for message in out:
        print("WARNING:", message, file=sys.stderr)


def build(results: Path = RESULTS) -> Numbers:
    n = Numbers(results)
    plan(n)
    for s in FILES:
        for part in (family, gap_bands, hazard, checks, responses, headway):
            part(n, s)
        for part in (post_hoc_h1, curves, like_for_like, lane, streets, near_sdc, more_checks, compare_post_hoc):       # never a reason to stop: what they miss is listed
            try:
                part(n, s)
            except MissingPath as e:
                if str(e) not in n.pending:
                    n.pending.append(str(e))
    both_samples(n)
    nuplan(n)
    seen_twice(n)
    nuplan_design(n)
    detection_check(n)
    side_numbers(n)
    tgsim(n)
    excess(n)
    criterion(n)
    sizes(n)
    structure(n)
    development_only(n)
    junctions(n)
    simulation(n)
    lane_background(n)
    slower_vehicle(n)
    conference(n)
    return n


# ----------------------------------------------------------------------------------------------------------- output
def as_json(n: Numbers) -> str:
    """One entry per line, so that a changed number is one changed line."""
    lines = (f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in n.entries.items())
    return "{\n" + ",\n".join(lines) + "\n}\n"


def as_tex(n: Numbers) -> str:
    head = ["% Generated by figs/paper_numbers.py from the committed results. Do not edit.",
            "% \\nv{key} prints a number in text or math mode; an unknown key prints ??key?? and leaves a warning in the log.",
            *(f"% not available yet: {p}" for p in n.pending),
            "\\DeclareRobustCommand{\\nv}[1]{\\ifcsname nv@#1\\endcsname\\csname nv@#1\\endcsname\\else",
            "  \\GenericWarning{}{LaTeX Warning: Number `#1' undefined}\\textbf{??\\detokenize{#1}??}\\fi}"]
    return "\n".join(head + [f"\\expandafter\\def\\csname nv@{k}\\endcsname{{{v['text']}}}" for k, v in n.entries.items()]) + "\n"


def differences(old: dict, new: dict) -> list[str]:
    out = [f"new key {k}" for k in new if k not in old] + [f"key without a result {k}" for k in old if k not in new]
    return out + [f"{k}: {old[k]} -> {new[k]}" for k in new if k in old and old[k] != new[k]]


def check(n: Numbers) -> int:
    """0 if figs/numbers.json (and paper/numbers.tex, where paper/ exists) say what the results say."""
    problems = []
    if NUMBERS.exists():
        problems += differences(json.loads(NUMBERS.read_text()), json.loads(as_json(n)))
    else:
        problems.append(f"{NUMBERS} does not exist")
    if TEX.parent.is_dir() and (not TEX.exists() or TEX.read_text() != as_tex(n)):
        problems.append(f"{TEX} is not the output for the current results")
    for p in problems[:40]:
        print("STALE:", p)
    print(f"{len(problems)} differences" + (": run python figs/paper_numbers.py" if problems else f", {len(n.entries)} numbers agree"))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the written files with the results, write nothing")
    ap.add_argument("--list", metavar="PREFIX", help="print the entries whose key starts with PREFIX, write nothing")
    a = ap.parse_args(argv)
    n = build()
    if a.list is not None:
        for k, v in n.entries.items():
            if k.startswith(a.list):
                print(f"{k:42s} {v['text']:36s} {v['source']}")
        return 0
    code = 0
    if a.check:
        code = check(n)
    else:
        NUMBERS.write_text(as_json(n))
        print(f"{len(n.entries)} numbers -> {NUMBERS}")
        if TEX.parent.is_dir():
            TEX.write_text(as_tex(n))
            print(f"macros -> {TEX}")
    for p in n.pending:
        print("not available yet:", p)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
