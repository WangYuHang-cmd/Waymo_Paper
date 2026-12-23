# External checks on nuPlan and TGSIM

**Status: DRAFT 4, 2026-12-22. Not frozen. No comparison between a reference vehicle and other vehicles has been computed on
nuPlan, and none on TGSIM outside the development site.** The plan is frozen by the git tag `prereg-v1-external` together with
the code and a manifest of the inputs (`prereg/data_manifest_external.json`, checked by `womdcut/external.py`); each analysis
script is then run once. Later changes need an entry `X<n>` in `prereg/DEVIATIONS.md`.

## 1. Purpose

The pattern confirmed on the Waymo Open Motion Dataset (WOMD) has three groups of explanations that WOMD cannot separate:
(a) **viewpoint**: the data-collection vehicle (SDC) measures itself exactly and everyone else through its sensors, so events
around it may be seen or measured differently from events between other vehicles. Deviation D4 found two ways in which this raises
the odds ratio of H1 (records that end early, and the places of the human followers) and defines a comparison that should be free of
them: the SDC against the human followers beside it;
(b) **appearance**: the SDC is visibly a sensor vehicle, whoever drives it;
(c) **behaviour**: the way the SDC drives, automated or not, invites cut-ins and yields to them.

| Dataset | Reference vehicle | Shares with WOMD | Lacks | Informs |
|---|---|---|---|---|
| nuPlan (Motional) | human-driven car with a visible roof-lidar rig that records the data | (a), (b) | an automated driver | whether (a) and (b), with a professional human driver, go with the excess |
| TGSIM (US DOT) | none: every vehicle is filmed from outside | nothing | (a) for every vehicle | how large an excess (a) can create, by degrading the data the way an SDC would see them |

Neither dataset tests H1-H5 on an automated vehicle, and neither is presented as such.

## 2. What was seen before the freeze

- **nuPlan.** Documentation, sizes, terms (accepted by an author on 2026-12-21, before any download). The mini split (64 logs,
  7.2 h): structure, lane and track checks, and single counts (opportunity rows with the ego as follower, cut-ins ahead of the
  ego, lane changes in total). Nothing was compared between the ego and other followers; the analysis script ran on mini only
  with scrambled labels (the ego's rows dropped, a random other follower of each segment in its place). Of val and test: file
  names and sizes, then the converted segments, whose tables were built but not analysed. TODO-N: say what was counted.
- **TGSIM.** All five sites: loading, row counts, lane geometry. The development site 6a6e-vfvi (I-90/I-94 moving): everything
  in section 4. From published server-side aggregates, a rough count of human lane entries ahead of the ACC cars on I-294
  (16-36 within 40-150 m) and 420 human lane changes there.
- **WOMD.** Everything of the confirmation part and the validation split (docs/CONFIRMATION.md, docs/VALIDATION.md). The
  repeatability of tracks was estimated on 64 pairs of overlapping development segments
  (results/external/womd_repeatability.json). TODO-D4: the results of deviation D4 on the confirmation part and the validation split,
  which were known when this plan was completed.

## 3. nuPlan: a human-driven sensor vehicle

**Data.** v1.1, splits val and test, without the 20 logs that mini also contains (`prereg/nuplan_logs_in_mini.json`): 2,710 logs
of 274 drives, cut into 33,211 segments of 20 s, 183.6 h (Las Vegas 117.5, Singapore 28.9, Pittsburgh 20.9, Boston 16.2). 19 of
these drives gave other logs to mini, on which nothing was compared.

**Adapter.** `womdcut/nuplan.py`, ADAPTER_VERSION 2; its docstring is the definition (20 s segments at 10 Hz, ego box centre from the
rear axle, vehicles from the released boxes, lanes and lane connectors). nuPlan's connectors, the lanes inside junctions, have no
neighbours of their own. As on WOMD's maps, connectors that run side by side are neighbours where they are less than 4.25 m
apart, and only connectors that turn by 30 degrees or more are marked as junction lanes; the rule was checked on WOMD's own maps
(`qc/nuplan_structure.py`, block `m5_on_womd`).

**Estimate.** The main comparison of deviation D4, by the same code (`womdcut/like_for_like.py`, called by
`womdcut/nuplan_h1.py` and `scripts/s62_nuplan_h1.py`) with the ego in the place of the SDC: the rows of H1 (human cutters, follower
fully behind, cutter within 60 m of the ego) whose cutter is expected to be within 60 m of the ego 3.5 s later; F = the ego against F = a
human-driven vehicle beside it (same direction, centre within 15 m along the ego's heading); the Mantel-Haenszel odds ratio within
segment x lag-gap band x cutter-speed band; every cut-in weighted for the records that end early, with curves estimated on nuPlan. It
is computed on all rows and on those outside junctions (nuPlan: connectors that turn by 30 degrees or more). nuPlan segments
are cut from continuous logs without regard to interactions, so no vehicle is mined. The standard error of the log odds ratio comes
from 2,000 bootstrap draws of drives (a drive holds many consecutive segments; WOMD draws segments). On the WOMD development
subset the script reproduces H1 to H5 of `scripts/s50_confirmatory.py` and the blocks of deviation D4 exactly.

**Family** (Holm over the four two-sided tests, level 0.05), for each of the two sets of rows
- **N1**: the odds ratio of nuPlan equals 1. "Difference" if the corrected p < 0.05; "equivalent" if not and the 90% interval lies
  inside 0.80-1.25; "inconclusive" otherwise.
- **N2**: the odds ratio of nuPlan equals that of the same comparison on WOMD's confirmation part (TODO-D4: values): z-test on the
  difference of the log odds ratios, independent samples, with the standard error of the result on file.

**Reading, fixed in advance** (for each set of rows; WOMD = the same comparison on the confirmation part)

| Outcome | Reading in the paper |
|---|---|
| N1 equivalent, N2 different | the look and the viewpoint of a sensor vehicle do not go with an excess when a professional drives it by hand; the difference in WOMD needs something else about the Waymo vehicle, its driving or its setting |
| N1 equivalent, N2 not different | no excess ahead of this sensor vehicle, and none shown ahead of the Waymo vehicle beyond it |
| N1 different and above 1, N2 not different | the excess is not specific to the Waymo vehicle: look, remaining effects of the viewpoint or professional driving are live explanations, and the claims of the paper are limited accordingly, in the abstract too |
| N1 different and above 1, N2 different, nuPlan below WOMD | part of the excess goes with look, viewpoint or professional driving; the ratio of the two odds ratios with its interval is reported as the part that does not |
| N1 different and above 1, N2 different, nuPlan above WOMD | an excess that needs no Waymo vehicle |
| N1 different and below 1 | fewer cut-ins ahead of the ego than ahead of the cars beside it |
| N1 inconclusive | undecided; the estimate, its interval and its ratio to WOMD are reported |

nuPlan's operators were told to drive "safely, confidently and assertively" (nuPlan web page). An assertive driver may be cut in
on less than the average human follower, which would hide an effect of look or viewpoint. The cities, roads and label pipelines
differ too, and WOMD's segments were selected while nuPlan's were not. This is said wherever N1 and N2 are read.

**Power.** TODO-N: with the standard errors of deviation D4 on the development subset (0.220 from 57 and 65 cut-ins in informative
strata on all rows, 0.277 from 36 and 36 outside junctions) and the cut-ins ahead of the ego projected from mini.

**Secondary** (no correction for multiple tests, labelled as such)
1. H1 as registered for WOMD, and its ratio to WOMD's H1; the steps from there to the main comparison.
2. All of `womdcut/like_for_like.py`: other limits, the same instant, the same cutter, all followers, attempts, the conditional logit, and
   the odds by the follower's place along the road; each with its ratio to WOMD's.
3. The main comparison within each city.
4. How attempts end, by kind of follower; exposure, crude rates and the balance of the rows.
5. The responses: H2 to H4 (the ego against human followers) and H5 (human followers when the ego changes lanes), with the models of
   `scripts/s50_confirmatory.py`, clustered by drive, and their differences from WOMD's estimates; the same against the pairs of
   human-driven vehicles whose follower is within 15, 30 and 45 m of the ego. A difference between the ego and human followers here
   would show what measurement and professional driving contribute to H2 to H5.

## 4. TGSIM: how large an excess can the viewpoint create?

TODO-T: text of the bench workflow.

## 5. Procedure

1. Adapters, tests and structure checks (nuPlan mini, the TGSIM development site, WOMD development segments).
2. Download and conversion of val and test, log by log; events and opportunity tables by scripts/s20 and s22. No analysis script runs on
   them before the tag.
3. Analysis scripts `scripts/s62_nuplan_h1.py` and `scripts/s63_tgsim_bench.py`, tested on synthetic data, on the TGSIM development
   site and on the WOMD development subset.
4. Independent review of plan and code; manifest (`scripts/s64_external_manifest.py`); tag `prereg-v1-external`; one run of each
   script; `docs/EXTERNAL.md`.
