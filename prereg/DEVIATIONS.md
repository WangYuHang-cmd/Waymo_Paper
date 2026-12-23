# Deviations from the frozen analysis plan

Each change to `scripts/` or `womdcut/` after the tag `prereg-v1` gets an entry `## <id>` with the date, what
changed, why, and which results it affects. Runs of the confirmation part with the changed code set
`WOMD_ALLOW_DEVIATION=<id>`; the frozen result is reported next to the changed one.

Deviations of the confirmation part have ids `D<k>`. The changes made after the confirmation run to prepare the
replication on the validation split (plan section 9) are listed in `prereg/VALIDATION_PLAN.md`, section 3, and
frozen by the tag `prereg-v1-validation`; they are not deviations of the confirmation part, which cannot be read
from a checkout holding them. Changes after that tag get entries `## V<k>`.

## D1

2026-12-14. Memory only: no estimand, sample, statistic or setting changed.

**What changed** (`scripts/s45_dev_cutin_hazard.py`, `scripts/s46_dev_cutin_checks.py`, `scripts/s47_dev_cutin_by_gap.py`):
- The opportunity rows are processed one stored part at a time (`s45.parts()`: the same rows in the same order as
  `s45.load()`). Counts and rates are accumulated as sums. The Mantel-Haenszel odds ratios are combined from
  per-segment sums (`s46.mh_segments`, `s46.mh_combine`); a segment never crosses a part, so the per-segment arrays,
  and therefore the estimates and the bootstrap draws, are those of all rows at once. Only the thinned rows the
  logistic fits need are kept, and one stratum is formed at a time.
- The weighted logistic fits with cluster-robust standard errors are computed by `s45.logit_cluster`: statsmodels'
  own IRLS (same start, step, convergence rule and elementwise functions) and its cluster sandwich (same Hessian,
  score sums and small-sample factor), with the least squares, the Hessian and the score sums computed in blocks of
  200,000 rows. The frozen code called `statsmodels.formula.api.glm(...).fit(cov_type="cluster")`, which needs about
  ten times the design matrix.

**Why.** On the confirmation part the frozen `s45` grew to about 22 GB and was stopped by the kernel's
out-of-memory killer at 20:04 on 2026-12-14, before it wrote any result; `s46` and `s47` would need about 25 and
13 GB. The machine is shared with a higher-priority project, whose session agreed to a hard cap of 10 GB per job
(`MemoryMax`) and a stop when the available memory falls below 6 GB.

**Results affected.** None in value. On the development subset the changed scripts give results identical to the
frozen ones (`cutin_hazard.json`, `cutin_checks.json` and `cutin_by_gap.json` equal apart from their provenance), at
peak memory 1.16, 1.17 and 0.44 GB instead of 4.9, 4.6 and 2.5 GB. On synthetic data `logit_cluster` matches
statsmodels to 1e-14 relative (`tests/test_d1_equivalence.py`). On the confirmation part these three scripts are run
with `WOMD_ALLOW_DEVIATION=D1` and write `results/confirm/cutin_hazard.D1.json`, `cutin_checks.D1.json` and
`cutin_by_gap.D1.json`. The confirmatory family (`s50`) and `s43`, `s44`, `s48` ran with the frozen code.


## D2

2026-12-17. Post hoc analysis added; the frozen family is computed unchanged and stays the primary result.

**What changed** (`womdcut/drives.py` new, `scripts/s50_confirmatory.py`): `s50` writes a block
`post_hoc.overlap_D2` next to the frozen output. It repeats H1-H5 (a) with every interval clustered by drive
instead of by segment (H1: the segment bootstrap draws drives, the strata stay within segment, so the estimate is
unchanged; H2-H5: the cluster sandwich groups by drive) and (b) on the independent segments only: segments whose
drive holds no segment of the other subset, one segment (the smallest uid) per drive. A drive is a connected
component of segments that share at least 2 s of instants, found by the SDC-position fingerprint
(`womdcut.segments.link_by_fingerprint`, 20 steps). The computation of the frozen family is not touched; the
functions it calls are unchanged.

**Why.** While preparing the validation replication (plan section 9) we found that WOMD's 20 s segments are cut
from longer drives and that some segments of one drive overlap in time: the SDC's pose is bit-identical at the
shared steps, while object ids, boxes and maps differ. In `training_20s`, 4,992 of 70,541 segments share at least
2 s with another segment (2,620 pairs, median overlap 158 steps); 672 of the pairs join a development segment to a
confirmation segment (`qc/validation_structure.py`, `results/validation/structure_check.json`). A lane change in the shared time is measured twice, the two segments are not independent
clusters, and part of what the development subset showed reappears in the confirmation part. None of this was known
when the plan was frozen.

**Results affected.** None of the frozen results. The block is written to `results/dev/confirmatory.json` (the
development dry run) and, by the run with `WOMD_ALLOW_DEVIATION=D2`, to `results/confirm/confirmatory.D2.json`,
whose family H1-H5 must equal `results/confirm/confirmatory.json` apart from the provenance. The code of D1
(`s45`-`s47`) is part of the checkout of this run; `s50` reaches it only through `s46.mantel_haenszel` and
`s45.load`, which give the frozen values (D1).

## D3

2026-12-21. Post hoc and descriptive; decided after the confirmation and validation results were known. The
confirmatory family and every block written before are computed unchanged.

**What changed** (`scripts/s46_dev_cutin_checks.py`, `scripts/s48_dev_headway_recovery.py`):
- `s46` adds, on the rows of H1 (cutter within 60 m of the SDC, neither participant mined):
  `post_hoc_h1_extra_strata`, H1's Mantel-Haenszel odds ratio with extra strata inside its own (bands of the
  cutter's distance from the SDC: 0-15, 15-30, 30-45, 45-60 m; of the room ahead of the cutter in the target lane: no
  leader within 100 m, under 10, 10-20, 20-40, 40 m or more; of the cutter's headway to the leader in its own lane:
  none within 100 m, under 1, 1-2, 2-4, 4 s or more; distance with room ahead; all three), with the bootstrap of `s50`
  (2,000 segment draws, normal interval; `as_H1` repeats H1); and `post_hoc_h1_balance`, the exposure, the crude onset
  rate and the covariates of those rows by follower kind with standardized differences.
- `s48` adds `post_hoc_curves`: event-time means with segment-bootstrap intervals for the events with neither
  participant mined and every point of the curve: the follower's longitudinal acceleration (rate of change of its
  smoothed speed) from 4 s before to 5 s after the crossing, SDC vs human follower of a human cutter and human
  follower of an SDC vs a human cutter; and the follower's headway to the cutter from 0 to 3 s after the crossing.

**Why.** Questions reviewers of the manuscript will ask. (1) H1 compares followers at the same lag gap and cutter
speed, not at the same room ahead of the follower, and a published explanation of automated vehicles being cut in on
more often is the larger space they leave (Chu et al., 2026). Within 30 m of the SDC the covariate-adjusted logistic
model gives a smaller odds ratio (1.26) than the within-segment estimate (1.68); distance and room ahead are therefore
checked inside H1's own design. (2) The figures of the response need its time course.

**Results affected.** None of the earlier results. Confirmation part: run from the branch `confirm-deviations` (the D2
commit plus these changes, so that the guard files equal `prereg-v1`) with `WOMD_ALLOW_DEVIATION=D3`, writing
`results/confirm/cutin_checks.D3.json` and `headway_recovery.D3.json`. The blocks that existed before must equal the
earlier files.

## V1

2026-12-21. The changes of D3, applied to the validation split: the same two scripts at the main branch, run with
`WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V1`, writing `results/validation/cutin_checks.V1.json` and
`headway_recovery.V1.json`. Post hoc and descriptive, decided after the validation results were known; the frozen
validation results are unchanged and stay the reported results.

## D4

2026-12-22. Post hoc; decided after the confirmation and validation results were known, and written before any of it was
run on the confirmation part. The confirmatory family and every block written before are computed unchanged.

**Why.** H1 compares the cut-ins in front of the SDC with those in front of every human follower whose cutter is within
60 m of the SDC. While preparing the external datasets we found that these are not recorded alike, in two ways, both of
which raise H1's odds ratio. (Numbers of this section: development subset.)
1. Records end early. A cut-in counts when its cutter stays on record until 1 s after the crossing, some 3.5 s after the row.
   After 4 s, 89% of the cutters in front of the SDC are still on record, 80% of those in front of a human beside it,
   and 48% of those in front of a human who drives in another direction. Once a cutter has touched the line it is lost
   more often in front of a human than in front of the SDC (2 s later 91% and 99% on record), probably because the
   follower hides it.
2. Place. The human followers are elsewhere. In front of humans who drive with the SDC, 15 m or more behind it, lane changes
   are recorded at 0.5 to 0.7 of the rate in front of humans beside it (`by_place`). Every cutter of the SDC is ahead of the
   SDC; most cutters of the other followers that drive with it are not.
H1's strata hold neither. The comparison below does.

**What changed** (new `womdcut/attempts.py`, `attempt_rows.py`, `record_loss.py`, `like_for_like.py`, `clogit.py`,
`scripts/s25_attempts.py`; new blocks in `scripts/s46_dev_cutin_checks.py` and `s48_dev_headway_recovery.py`; one more column
read by `s43_dev_interactions.py`). `s25` writes two tables beside the opportunity rows: lane-change attempts (every
move up to or over the line to a neighbour lane, completed or not) and vehicle records (when a vehicle is on record, its
direction, place and expected distance relative to the SDC). `s46 --d4-only` then writes, on the rows of H1:
- `post_hoc_h1_like_for_like`: the comparison below and its companions;
- `post_hoc_h1_attempts` (attempts instead of completed lane changes, how they end), `post_hoc_h1_records` (how often the record
  ends within 5 s), `post_hoc_h1_junction`, `post_hoc_h1_lane_strata` (the same target lane, the side, finer gap bands),
  `post_hoc_h1_follower_size` (human followers of a car's length), `post_hoc_h1_estimators` (Mantel-Haenszel and logistic
  model on the same rows within 30 and 60 m).
`s48` adds `post_hoc_complete_records` (H2, H3 and H5 for the events whose follower is on record throughout, and for the
others) and `post_hoc_near_sdc` (H2 to H5 against those pairs of human-driven vehicles whose follower is within 15, 30 or
45 m of the SDC).

**Main comparison.** H1 as it is, with three changes, none of which looks at who cuts in where:
- the human followers are those beside the SDC: driving with it (headings less than 30 degrees apart), centre within 15 m of
  the SDC's centre along the SDC's heading;
- the rows are those whose cutter is expected to be within 60 m of the SDC 3.5 s later at the present velocities;
- a recorded cut-in counts 1/P, P being the probability that such a cutter stays on record as long as the cut-in needed
  (`womdcut/record_loss.py`): Kaplan-Meier curves by kind of follower and expected distance up to the line, by kind of
  follower from the line on.
Outcome, strata (segment x lag gap x cutter speed), Mantel-Haenszel estimator and segment bootstrap are those of H1. It is
computed for two sets of rows, both main: all of H1's rows (`all_rows`), and those outside junctions (`outside_junctions`), the
restriction H2 to H5 already have, because in a junction the lanes are turning paths drawn on the map and crossing from
one to the next is not crossing a lane line.

**Reading, fixed now.** For each of the two estimates, from its 95% interval (and Holm's correction over the two for the word
"significant"):
- the interval lies above 1: cut-ins are more frequent in front of the SDC than in front of human cars beside it, by the
  factor estimated; below 1: less frequent;
- it holds 1 and lies within 0.80 to 1.25 (the bounds of H1 in the plan): no difference that matters;
- otherwise: these data do not tell.
The registered H1 stays as it was reported. Wherever the paper uses H1 as evidence that drivers cut in more often in front of
the SDC, it gives these two estimates with it, whatever they are; the abstract gives them too.

**Companions**, descriptive, all reported: the human followers within 10, 20 and 30 m; rows of the same instant; rows of the same
cutter (it can move in front of the SDC or of a human follower); all followers that drive with the SDC; all followers; for
each, completed cut-ins without weights, attempts, and attempts that come 0.3 m or more over the line; for each, a conditional
logit within the segment (instant, cutter) with the gap and speed bands as covariates, which also uses segments in which
the SDC and the humans are never in the same bands; and the steps from H1 to the main comparison.

**What was seen on the development subset before this was fixed.** The main comparison gives 0.95 [0.62, 1.47] on all rows
and 1.18 [0.69, 2.03] outside junctions, against 1.37 [1.09, 1.72] and 1.70 [1.25, 2.31] for H1 as registered; all others are in
`results/dev/cutin_checks.json`. It was chosen for its logic, and is among the designs least favourable to H1. Other designs
looked at there and not used as the main one: near rows and one-stage weights with all followers (1.04) or those that drive with
the SDC (1.09); only cutters ahead of the SDC (0.92, 0.97); the same cutter (1.33 [0.99, 1.79]; outside junctions 1.66 [1.15,
2.40]), for which human cars beside the SDC, put in its place, give 0.80 [0.56, 1.15]; the conditional logit for the main
comparison (1.16 [0.81, 1.65]; outside junctions 1.77 [1.11, 2.84]); with vehicles of a mined pair included (1.23 [1.02, 1.49]);
bands of the room ahead, the closing speed, the lane's place across the road and its end as covariates (no change).
H2 and H3 against human pairs near the SDC: within 15 m 0.00 [-0.20, 0.20] and -0.23 [-0.43, -0.04], against -0.09 and -0.18
over all human pairs.

**Results affected.** None of the earlier results. Confirmation part: run once from the branch `confirm-deviations` with
`WOMD_ALLOW_DEVIATION=D4`, writing `results/confirm/cutin_checks.D4.json` and `headway_recovery.D4.json`. In the first,
`steps.registered.all_rows.all_followers` must equal the registered H1.

## V2

2026-12-22. The changes of D4 applied to the validation split: `s25 --split validation_seg`, then the same two scripts at the
main branch with `WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V2`, writing `results/validation/cutin_checks.V2.json` and
`headway_recovery.V2.json`. The same main comparison and reading; with about a fifth of the events its intervals are
twice as wide, so it serves as a check of direction.
