# External checks on nuPlan and TGSIM

**Status: DRAFT, 2026-12-21. Not frozen. No comparison between reference vehicles and other vehicles has been computed
on either dataset.** Before any such comparison is run, this plan is completed, tested on development data only, and
frozen by the git tag `prereg-v1-external`, with the inputs pinned by a manifest, as for the Waymo analyses
(`prereg/ANALYSIS_PLAN.md`, `prereg/VALIDATION_PLAN.md`).

## 1. Purpose

The confirmed pattern on the Waymo Open Motion Dataset (WOMD) has three groups of explanations that WOMD cannot
separate:
(a) **measurement**: the data-collection vehicle (SDC) measures itself exactly and everyone else through its sensors,
so events around it may be seen or measured differently from events between other vehicles;
(b) **appearance**: the SDC is visibly a sensor vehicle, whoever drives it;
(c) **behaviour**: the way the SDC drives, automated or not, invites cut-ins and yields to them.

| Dataset | Reference vehicle | Shares with WOMD | Lacks | Decides |
|---|---|---|---|---|
| nuPlan (Motional) | human-driven car with a visible roof-lidar rig, recording ego-centrically | (a), (b) | an automated or cautious driver | whether (a) and (b) alone produce the pattern |
| TGSIM (US DOT) | none: all vehicles filmed from outside | nothing | (a) for every vehicle | how large a spurious pattern (a) can create, by degrading the data the way an SDC sees them |

Neither dataset tests hypotheses H1-H5 on an automated vehicle, and neither is presented as such.

## 2. What has been seen before the freeze

- nuPlan: documentation, sizes and the terms; no database file opened.
- TGSIM (downloaded 2026-12-21): column names, row counts, site metadata, the counts of rows flagged as automated
  vehicles, their share of traffic by lane, value ranges of the acceleration column; and, from published server-side
  aggregates, a rough count of human lane entries ahead of the ACC cars on I-294 (16-36 within 40-150 m) and 420 human
  lane changes there. No rate for human followers was computed.

## 3. nuPlan: a human-driven sensor vehicle (negative control)

- **Data.** v1.1 maps, the mini split (development: format checks, adapter tests, counts of ego opportunities and
  cut-ins without the comparison with other followers), and the val and test splits (confirmatory; 274 drives,
  193.7 h). Optional development set: Boston train. Mini logs that also sit in val or test are left out of the
  confirmatory sample. The dataset terms (CC BY-NC-SA 4.0 and Motional's Dataset Terms, non-commercial) were accepted by
  an author on 2026-12-21, before any download.
- **Adapter.** Logs become 20 s segments at 10 Hz in the format of the Waymo store (`ScenarioArrays`), so that the
  event and opportunity builders run unchanged: vehicle boxes with their track tokens; the ego as a track from its
  poses (rear axle shifted 1.461 m forward to the box centre; 5.176 x 2.297 m), kinematics recomputed with our filter;
  the map from the GeoPackage: lanes and lane connectors with their baseline paths, successors from the connector
  links, lateral neighbours from adjacent lanes of a lane group, connectors marked as junction lanes. nuPlan is not
  mined, so every unit counts as "neither participant mined".
- **Estimand.** H1's Mantel-Haenszel odds ratio (within segment x lag-gap band x cutter-speed band; cutter within 60 m
  of the ego; F = ego vs human followers), bootstrap by drive (a drive holds many segments).
- **Family** (Holm over two tests, α = 0.05):
  - N1: is the nuPlan odds ratio different from 1? Equivalence if its 90% interval lies in 0.80-1.25.
  - N2: is it smaller than the WOMD odds ratio of the confirmation part? Two-sided test of the difference of the log
    odds ratios (independent samples).
- **Interpretation, fixed in advance.**

| Outcome | Reading in the paper |
|---|---|
| N1 equivalent, N2 different | the measurement and the appearance of a sensor vehicle do not by themselves produce the excess; the pattern in WOMD is specific to the Waymo vehicle or its setting |
| nuPlan clearly above 1 and N2 not different | the excess is not specific to the Waymo vehicle; measurement, appearance or professional driving remain live explanations, and the paper's claim is softened accordingly |
| anything else | partial evidence, reported with the ratio of the two odds ratios and its interval |

- **Secondary:** the follower responses of H2-H4 for the ego vs human followers; H1 with the extra strata of deviation
  D3 (distance, room ahead); by city; Las Vegas only; without Singapore (left-hand traffic); 60 s segments.

## 4. TGSIM: how large a spurious pattern can the SDC's vantage create?

- **Data.** The five highway sets (I-294 L1 and L2, I-90/I-94 stationary and moving, I-395), human-driven vehicles
  only for the bench.
- **Scenes.** 20 s windows around randomly drawn human cars ("pseudo-SDCs"), vehicles within the range at which WOMD
  records other vehicles, lanes from the site geometry; positions re-filtered with our own kinematics (the released
  accelerations are not usable); events touching interpolated stretches and lane-label flicker dropped.
- **Clean run.** H1's estimator and the response measures of H2-H4 on the pseudo-SDCs: expected value 1 and 0. Many
  draws of pseudo-SDCs give the null distribution of the estimators on this kind of traffic.
- **Degraded run.** The same scenes with every other vehicle seen as an SDC would see it: position and speed errors
  that grow with the distance from the pseudo-SDC, taken from the repeatability of WOMD's own tracks (the same vehicle
  tracked independently in two overlapping WOMD segments, development pairs only), and missed lane changes with the
  distance profile of WOMD's detection rate (an upper bound, because that profile may partly be behaviour). The
  pseudo-SDC keeps its exact pose.
- **Read-out.** The distribution of the spurious H1 odds ratio (and H2-H4 differences) over the draws; the share of
  draws reaching the lower end of the WOMD intervals (H1: 1.52). Pre-set statement: measurement alone does not explain
  H1 if fewer than 1% of the draws reach 1.52 under the degradation.
- **Positive control.** A known effect injected by drawing pseudo-SDCs with weights that favour followers that were cut
  in on: the estimator must recover it under the degradation.
- **Descriptive only:** cut-ins ahead of the ACC and Level 2 cars, their responses, with intervals; no decision (too
  few vehicles).

## 5. Procedure

1. The authors accept the nuPlan terms; download maps and mini.
2. Adapters, tests on synthetic and development data, structure checks; the WOMD track-repeatability estimate from
   development pairs of overlapping segments.
3. Counts of ego opportunities and cut-ins on mini; decision whether val + test suffice (target about 370 ego cut-ins
   for an 80% chance of showing equivalence); download val + test log by log.
4. Independent review; completion of this plan (exact settings, seeds, software); tag `prereg-v1-external`; one run.
