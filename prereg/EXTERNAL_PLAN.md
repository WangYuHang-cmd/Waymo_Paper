# External checks on nuPlan and TGSIM

**Status: DRAFT 3, 2026-12-22. Not frozen. No comparison between a reference vehicle and other vehicles has been computed on
nuPlan, and none on TGSIM outside the development site.** The plan is frozen by the git tag `prereg-v1-external` together with
the code and a manifest of the inputs (`prereg/data_manifest_external.json`, checked by `womdcut/external.py`); each analysis
script is then run once. Later changes need an entry `X<n>` in `prereg/DEVIATIONS.md`.

## 1. Purpose

The pattern confirmed on the Waymo Open Motion Dataset (WOMD) has three groups of explanations that WOMD cannot separate:
(a) **viewpoint**: the data-collection vehicle (SDC) measures itself exactly and everyone else through its sensors, so events
around it may be seen or measured differently from events between other vehicles;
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
  (results/external/womd_repeatability.json). On the development subset the odds ratio of H1 was higher for opportunities outside
  junctions (1.70 [1.27, 2.27]) than for all (1.37), which is why the comparisons below are also made outside junctions.

## 3. nuPlan: a human-driven sensor vehicle

**Data.** v1.1, splits val and test, without the 20 logs that mini also contains (`prereg/nuplan_logs_in_mini.json`): 2,710 logs
of 274 drives, about 191 h (19 of these drives gave other logs to mini, on which nothing was compared).

**Adapter.** `womdcut/nuplan.py`, ADAPTER_VERSION as tagged; its docstring is the definition (20 s segments at 10 Hz, ego box
centre from the rear axle, vehicles from the released boxes, lanes and lane connectors). TODO-N: rule for the neighbours of
connectors, with the reason.

**Estimate.** The rows, strata and estimator of H1, by the same code (`womdcut/nuplan_h1.py`, `scripts/s62_nuplan_h1.py`): human
cutters, follower fully behind, cutter within 60 m of the ego, Mantel-Haenszel odds ratio within segment x lag-gap band x
cutter-speed band, F = the ego against F = any other vehicle. nuPlan segments are cut from continuous logs without regard to
interactions, so no vehicle is mined. The standard error of the log odds ratio comes from 2,000 bootstrap draws of drives (a drive
holds many consecutive segments; WOMD draws segments). On the WOMD development subset the script reproduces H1 to H5 of
`scripts/s50_confirmatory.py` exactly.

**Family** (Holm over two two-sided tests, level 0.05)
- **N1**: the odds ratio of nuPlan equals 1. "Difference" if the corrected p < 0.05; "equivalent" if not and the 90% interval lies
  inside 0.80-1.25; "inconclusive" otherwise.
- **N2**: the odds ratio of nuPlan equals that of WOMD's confirmation part (H1, 1.67): z-test on the difference of the log odds
  ratios, independent samples, with the standard error of the frozen result.

**Reading, fixed in advance**

| Outcome | Reading in the paper |
|---|---|
| N1 equivalent and N2 different | the look and the viewpoint of a sensor vehicle do not go with the excess when a professional drives it by hand; the pattern in WOMD needs something else about the Waymo vehicle, its driving or its setting |
| N1 different, above 1, and N2 not different | the excess is not specific to the Waymo vehicle: look, viewpoint or professional driving are live explanations, and the claims of the paper are limited accordingly, in the abstract too |
| N1 different, above 1, and N2 different | part of the excess goes with look, viewpoint or professional driving; the ratio of the two odds ratios with its interval is reported as the part that does not |
| anything else | inconclusive or in the opposite direction, reported as such, with the ratio of the two odds ratios |

nuPlan's operators were told to drive "safely, confidently and assertively" (nuPlan web page). An assertive driver may be cut in
on less than the average human follower, which would hide an effect of look or viewpoint. The cities, roads and label pipelines
differ too, and WOMD's segments were selected while nuPlan's were not. This is said wherever N1 and N2 are read.

**Power.** On WOMD the standard error of the log odds ratio is about 1.37 / sqrt(cut-ins ahead of the SDC in informative strata).
Equivalence at a true odds ratio of 1 has 80% power from about 320 such cut-ins; N2 has 90% power from about 60 if the true odds
ratio of nuPlan is 1. The mini split projects TODO-N cut-ins ahead of the ego.

**Secondary** (no correction for multiple tests, labelled as such)
1. H1 for opportunities outside junctions, and its ratio to the same quantity on WOMD's confirmation part (deviation D4).
2. H1 by lag-gap band, and the ratio to WOMD with WOMD's mix of lag gaps (the log ratios within bands, weighted by WOMD's share of
   cut-ins ahead of the SDC).
3. H1 within the extra strata of deviation D3 (distance from the ego, room ahead, own headway); cutter within 30 m; by city.
4. Exposure, crude rates and the balance of the rows by kind of follower.
5. The responses: H2 to H4 (the ego against human followers) and H5 (human followers when the ego changes lanes), with the models of
   `scripts/s50_confirmatory.py`, clustered by drive, and their differences from WOMD's estimates. A difference between the ego and
   human followers here would show what measurement and professional driving contribute to H2 to H5.
6. TODO-D4: attempts (completed or not), if deviation D4 reports them for WOMD.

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
