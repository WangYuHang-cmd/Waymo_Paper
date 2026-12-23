# External checks on nuPlan and TGSIM

**Status: DRAFT 6, 2026-12-23. Not frozen. No comparison between a reference vehicle and other vehicles has been computed on
nuPlan, and none on TGSIM outside the development site.** The plan is frozen by the git tag `prereg-v1-external` together with
the code and a manifest of the inputs (`prereg/data_manifest_external.json`, checked by `womdcut/external.py`); each analysis
script is then run once. Later changes need an entry `X<n>` in `prereg/DEVIATIONS.md`.

## 1. Purpose

The pattern confirmed on the Waymo Open Motion Dataset (WOMD) has three groups of explanations that WOMD cannot separate:
(a) **viewpoint**: the data-collection vehicle (SDC) measures itself exactly and everyone else through its sensors, so events
around it may be seen or measured differently from events between other vehicles. Deviation D4 found two ways in which this raises
the odds ratio of H1 (records that end early, and the places of the human followers) and defines a comparison that holds both as
equal as these data allow: the SDC against the human followers beside it, at the same instant and outside junctions, with weights for
the records that end;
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
  with scrambled labels: the ego's rows dropped, and in its place in each segment a human follower drawn at random among those that
  were beside it, with the rows in which they were. Comparisons among human followers (by their place along the road, and in the ego's
  lane against other lanes) were computed on mini as they are. The logs of mini are not among those analysed below. Of val and
  test: file names and sizes, then the converted segments, whose tables were built but not analysed. The logs of these jobs give the
  numbers of segments, lane changes and opportunity rows of each part, never by kind of vehicle.
- **TGSIM.** All five sites: loading, row counts, lane geometry, sizes of the vehicle boxes by run. The development site 6a6e-vfvi
  (I-90/I-94 moving): everything in section 4; its results (`results/external/dev/tgsim_bench.json`) were known when the statements
  below were chosen. From published server-side aggregates, a rough count of human lane entries ahead of the ACC cars on I-294
  (16-36 within 40-150 m) and 420 human lane changes there.
- **WOMD.** Everything of the confirmation part and the validation split (docs/CONFIRMATION.md, docs/VALIDATION.md). The
  repeatability of tracks was estimated on 64 pairs of overlapping development segments
  (results/external/womd_repeatability.json). The results of deviations D4 and V2 (docs/LIKE_FOR_LIKE.md) were known when this plan
  was completed: main comparison 1.33 [1.04, 1.69] on the confirmation part (log odds ratio 0.2816, standard error 0.1236; 154
  cut-ins ahead of the SDC and 159 ahead of a human beside it) and 1.04 [0.63, 1.72] on the validation split; with junctions 1.02
  [0.84, 1.23]; the control without the SDC, its lane against other lanes, 1.74 [1.27, 2.39] on the confirmation part, so that part
  of the main estimate, or all of it, may belong to the lane in which the SDC drives.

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
`womdcut/nuplan_h1.py` and `scripts/s62_nuplan_h1.py`) with the ego in the place of the SDC. Rows: those of H1 (human cutters,
follower fully behind, cutter within 60 m of the ego) outside junctions (nuPlan: connectors that turn by 30 degrees or more) whose
cutter is expected to be within 60 m of the ego 3.5 s later. Followers: the ego against the human-driven vehicles beside it, that
is, in the same direction, in another lane (centre 1.5 m or more to the side) and with the centre within 15 m along the ego's
heading. Estimator: the conditional logit within segment and instant, with the bands of the lag gap and of the cutter's speed as
covariates. Every cut-in is weighted for the records that end early, with curves estimated on nuPlan. nuPlan segments are cut from
continuous logs without regard to interactions, so no vehicle is mined. The standard error of the log odds ratio is clustered by
drive (a drive holds many consecutive segments; WOMD clusters by segment). On the WOMD development subset the script reproduces H1
to H5 of `scripts/s50_confirmatory.py` and the blocks of deviation D4 exactly.

**Family** (Holm over the two two-sided tests, level 0.05)
- **N1**: the odds ratio of nuPlan equals 1. "Difference" if the corrected p < 0.05; "equivalent" if not and the 90% interval lies
  inside 0.80-1.25; "inconclusive" otherwise.
- **N2**: the odds ratio of nuPlan equals that of the same comparison on WOMD's confirmation part (1.33, see section 2): z-test on the
  difference of the log odds ratios, independent samples, with the standard error of the result on file.

**Reading, fixed in advance** (WOMD = the same comparison on the confirmation part)

| Outcome | Reading in the paper |
|---|---|
| N1 equivalent, N2 different | the look and the viewpoint of a sensor vehicle do not go with an excess when a professional drives it by hand; the difference in WOMD needs something else about the Waymo vehicle, its driving or its setting |
| N1 equivalent, N2 not different | no excess ahead of this sensor vehicle, and none shown ahead of the Waymo vehicle beyond it |
| N1 different and above 1, N2 not different | the excess is not specific to the Waymo vehicle: look, remaining effects of the viewpoint or professional driving are live explanations, and the claims of the paper are limited accordingly, in the abstract too |
| N1 different and above 1, N2 different, nuPlan below WOMD | part of the excess goes with look, viewpoint or professional driving; the ratio of the two odds ratios with its interval is reported as the part that does not |
| N1 different and above 1, N2 different, nuPlan above WOMD | an excess that needs no Waymo vehicle |
| N1 different and below 1 | fewer cut-ins ahead of the ego than ahead of the cars beside it |
| N1 inconclusive | undecided; the estimate, its interval and its ratio to WOMD are reported |

**The lane.** On WOMD the control without the SDC came out above 1: among human followers 15 to 40 m ahead of the SDC, those in its
lane had more cut-ins ahead of them than those in all other lanes. This control may correct too much: any vehicle is more likely to be
found in a lane that many drivers enter, so it can lie above 1 around ordinary vehicles, while of two neighbours neither is more likely
to be in the busier lane. Deviation D5 therefore sets the lane of the SDC against the lanes of the vehicles beside it, in one model of the
SDC, the lane and the place along the road (`womdcut/lane_match.py`, `together.ahead.map.completed`). The same model on nuPlan is a
secondary analysis, reported beside N1 whatever it gives. It has two ratios: `lane`, a human follower 15 to 60 m ahead of the ego in
the ego's lane against one in the lane of a vehicle beside the ego; and `beyond_the_lane`, the ego against a human follower in its lane.
Reading, by the 95% intervals: `lane` above 1: the lane that a recording vehicle drives in is entered more often whoever drives there.
Then N1 "different and above 1" is read as an excess of the vehicle only if `beyond_the_lane` lies above 1 too, and as one that may belong
to the lane if not. `lane` not above 1: nuPlan does not show such an effect of the lane, which leaves WOMD's result as it is. D4's control
and the main estimate divided by it, the two taken as independent, are given as well. What the control gives around ordinary cars with
complete records is part of the bench (section 4).

nuPlan's operators were told to drive "safely, confidently and assertively" (nuPlan web page). An assertive driver may be cut in
on less than the average human follower, which would hide an effect of look or viewpoint. The cities, roads and label pipelines
differ too, and WOMD's segments were selected while nuPlan's were not. This is said wherever N1 and N2 are read.

**Power.** On the WOMD development subset the main comparison has a standard error of 0.31. It rests on 25 and 33 cut-ins in informative
instants, the 25 being 16% of the 160 cut-ins ahead of the SDC on the rows of H1. In proportion to the hours, the count on mini
projects to about 940 cut-ins ahead of the ego in val and test. At the same share, some 150 of them would be informative and the
standard error about 0.13, more if the cut-ins of one drive go together. N1 at the smaller of Holm's two levels (0.025) then has 80%
power for a factor of 1.48 or 0.68; for a true factor of 1 it would end as "equivalent" in one case of ten only. "Inconclusive" is
therefore a likely outcome unless the difference is large, and it is not evidence of no difference.

**Secondary** (no correction for multiple tests, labelled as such)
1. H1 as registered for WOMD, and its ratio to WOMD's H1; the steps from there to the main comparison.
2. All of `womdcut/like_for_like.py`: with junctions, other limits, all followers, the same cutter, attempts, more covariates, H1's own
   estimator, the odds by the follower's place along the road, and among human followers those in the ego's lane against those in
   other lanes; each with its ratio to WOMD's.
3. All of `womdcut/lane_match.py`: the model of the lane above, also with the followers 15 to 45 m behind the ego, with attempts, without
   weights, and with lanes told by the distance across the ego's heading; the same question by pairs of lanes; each with its ratio to
   WOMD's (deviation D5).
4. The main comparison within each city.
5. How attempts end, by kind of follower; exposure, crude rates and the balance of the rows.
6. The responses: H2 to H4 (the ego against human followers) and H5 (human followers when the ego changes lanes), with the models of
   `scripts/s50_confirmatory.py`, clustered by drive, and their differences from WOMD's estimates; the same against the pairs of
   human-driven vehicles whose follower is within 15, 30 and 45 m of the ego. A difference between the ego and human followers here
   would show what measurement and professional driving contribute to H2 to H5.

## 4. TGSIM: how large an excess can the viewpoint create?

**Idea.** TGSIM films a road from the air or from an overpass. Every vehicle is measured by one method, and nothing sets one car
apart from the others. In the bench a human-driven car, the reference, takes the part of the SDC. The same 20 s are analysed twice
by the code of the WOMD analyses: as filmed, and as the reference would have recorded them. **B** is the odds ratio of the second
analysis over that of the first: the factor that the viewpoint alone puts on an odds ratio. The bench says nothing about look or
driving, because the reference is an ordinary car.

**Data.** Five highway sites; a run is used if `tgsim.usable()` accepts it, from the road files alone: positions within 0.6 m
(spread) of the centrelines of their lanes, and a lane spacing within 10% of 12 ft, so that the images hold still and are to scale.

| Site | Runs used | Not used |
|---|---|---|
| 6a6e-vfvi, I-90/I-94 moving (development) | 1-4 | |
| 7zjf-a4zf, I-294 L1 | 1, 3, 7, 8, 9, 11, 18, 19, 20, 21 | |
| tpsq-zrwa, I-294 L2 | 5, 23, 28, 29, 30, 31, 33, 36, 38, 41, 42 | 35 (spacing 4.03 m) |
| 9uas-hf8b, I-90/I-94 stationary | 4 | 1, 2, 6 (spread), 3 and 5 (spacing 4.03 and 3.02 m) |
| 97n2-kuqi, I-395 | none | 1 (spacing 4.23 m) |

Runs that are out of scale are not rescaled. The size of the cars cannot confirm a factor: the released boxes end at 6.0 m, or have
one length for all cars (I-395). The main result comes from the 22 unseen runs, which hold 1.17 times the rows of the development
site. The development site alone and all sites together are reported beside it.

**Scenes** (`womdcut/window_design.py`, `womdcut/tgsim.py`). For each human-driven car, at most 2,500 per site, one window of 20 s
drawn at random, and one more around every lane change into the gap directly ahead of it (up to 60 m), with weights that make the
sample as good as one drawn at random. Rows with one of the project's automated cars or with interpolated, displaced or stray positions
are left out in all views alike. Seed 20261221.

**Views** (`womdcut/vantage.py`; the constants are in its docstring, the rates in `results/external/dev/vantage_calibration.json`
and `results/external/womd_repeatability.json`, both in the manifest)

| View | What the reference records | Draws |
|---|---|---|
| `complete` | everything that was filmed | 1 |
| `range` | vehicles within 78 m | 1 |
| **`womd`** | the same with errors of position and length that grow with distance, and with records that break off, come back or start late as often as those of WOMD's development segments, by distance | 5 |
| `published` | the same errors, boxes missed at the highest published rate, vehicles hidden behind others | 5 |

**`womd` decides**, because its losses are those of WOMD's own records. `published` is a harsher case. It is reported beside `womd` in
every table and sentence, and decides nothing. What the length of the records alone would do to an odds ratio of 1 is 1.06 in `womd`,
1.07 to 1.09 on the development subset of WOMD (followers that drive with the SDC, outside junctions) and 1.19 in `published`.

**Estimates.** Per view, the comparisons of deviation D4 by the same code: H1's estimator without weights ("registered"), and the main
comparison, the reference against the human-driven vehicles beside it at the same instant, weighted for records that end early.
Intervals: jackknife influences over blocks of 60, 120 and 180 s, the length with the widest interval, t distribution with blocks - 1
degrees of freedom. The sites are taken as they are, so no interval covers other roads.

**Statements**, one-sided, each against the WOMD estimate that it protects (confirmation part). False means "not shown".

| | True if | Sentence if true (view `womd`) |
|---|---|---|
| T1 | H1's estimator among the followers that drive with the SDC outside junctions, 1.755 [1.526, 2.018], divided by B(registered), has its lower 95% limit above 1 | losses and errors like those of WOMD's records do not by themselves produce the registered odds ratio among vehicles that drive with the SDC |
| T2 | the upper 95% limit of B(main comparison) is below the odds ratio of the main comparison, 1.325 | nor that of the main comparison |
| T3, T4 | the 95% interval of the difference "reference - human" that measurement alone creates in `response` (H2) and in `f_min_after` (H3) ends before the estimate, -0.106 and -0.090 m/s², seen from 0 | nor the differences of H2 and H3 |

If a statement is false in `womd`, the paper says that the viewpoint may account for the result in question; for T2 the abstract says
so too. If `published` gives another answer than `womd`, the same sentence says so. TGSIM has one direction of travel and no junctions,
so T1 uses the followers that TGSIM has; the inflation of H1 over all followers and roads is larger (docs/LIKE_FOR_LIKE.md).

**Known from the development site.** B(registered) is 1.12 [0.97, 1.30] in `womd` and 1.48 [1.15, 1.90] in `published`; B(main
comparison) 0.93 [0.78, 1.11] and 1.00 [0.79, 1.27]; measurement creates -0.008 [-0.021, 0.005] m/s² in H2 and +0.032 [0.016, 0.048] m/s² in H3.
There all statements are true in `womd`, and T1 is false in `published`. With errors of the same size on the unseen runs, T1 comes out true if B(registered)
is below about 1.4, and T2 if B(main comparison) is below about 1.14.

**Descriptive, without statements.** The other comparisons of D4 (all followers, the same cutter, attempts, places ahead and behind, the
reference's lane against other lanes); all of it for windows that are filmed far enough ahead and behind, and for the random windows
alone; whether cut-ins are credited to the right follower. For completed cut-ins the lane control rests on some 20 events a side
and decides nothing.

**Limits.** (1) The losses of `womd` depend on distance only. WOMD loses cutters ahead of human followers somewhat more often than
ahead of the SDC at equal distance; on the development subset the length of the records alone gives 1.02 for the SDC against the
followers beside it. `womd` lacks this, `published` overstates it. (2) Highway traffic in one direction. No factor B is used to correct
a WOMD estimate for city streets. (3) No wording such as "free of bias" or "removed": the bench shows how large an effect of recording
is in simulated views, not that none is left in WOMD.

## 5. Procedure

1. Adapters, tests and structure checks (nuPlan mini, the TGSIM development site, WOMD development segments).
2. Download and conversion of val and test, log by log; tables of events, opportunities, attempts and records by scripts/s20, s22 and
   s25. No analysis script runs on them before the tag. The manifest holds the hash of every file that the scripts read.
3. Analysis scripts `scripts/s62_nuplan_h1.py` and `scripts/s63_tgsim_bench.py`, tested on synthetic data, on the TGSIM development
   site and on the WOMD development subset.
4. Independent review of plan and code; manifest (`scripts/s64_external_manifest.py`); tag `prereg-v1-external`; one run of each
   script; `docs/EXTERNAL.md`.
