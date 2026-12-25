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

2026-12-23 (first written on 2026-12-22 and changed before any run, see "How the design was arrived at"). Post hoc;
decided after the confirmation and validation results were known, and written before any of it was run on the
confirmation part or on the validation split. The confirmatory family and every block written before are computed
unchanged.

**Why.** H1 compares the cut-ins in front of the SDC with those in front of every human follower whose cutter is
within 60 m of the SDC. While preparing the external datasets we found three things that its strata do not hold.
(Numbers of this section: development subset. Those that `results/dev/` holds neither now nor in its history are side
calculations made while the design was checked.)
1. Records end early. A cut-in counts when its cutter stays on record until 1 s after the crossing, some 3.5 s after
   the row. After 4 s, 89% of the cutters in front of the SDC are still on record, 80% of those in front of a human
   beside it, and 48% of those in front of a human who drives in another direction (97, 94 and 85% where the cutter is
   expected to stay within 60 m of the SDC). Once a cutter has touched the line it is lost more often in front of a
   human than in front of the SDC (2 s later 90% and 99% on record), probably because the follower hides it. This
   raises H1's odds ratio: were the true one 1, the loss of records alone would give 1.25 (outside junctions 1.32;
   `scripts/s52_estimator_simulation.py`).
2. Place. The human followers are elsewhere. In front of humans who drive with the SDC, 15 m or more behind it, lane
   changes are recorded at 0.66 to 0.80 of the rate in front of humans beside it (outside junctions 0.61 to 0.94; at
   15 to 30 m the interval leaves out 1, 0.66 [0.46, 0.95]); ahead of the SDC no such deficit is clear (1.20 and 0.81
   at 15 to 30 and 30 to 45 m, both intervals hold 1). This may raise H1's odds ratio; how much is not known (in the
   first version of the comparison the step to the followers beside the SDC was a factor of 0.93 [0.65, 1.33]).
3. Junctions. In a junction the lanes are turning paths drawn on the map. In about 85% of the cut-ins counted there
   (41 of 48 in front of the SDC, 67 of 80 in front of humans beside it) the follower was already behind the cutter:
   their lane parts into two paths, and the car ahead takes the other one. Nothing is cut in.

**What changed** (new `womdcut/attempts.py`, `attempt_rows.py`, `record_loss.py`, `like_for_like.py`, `clogit.py`,
`scripts/s25_attempts.py`; new blocks in `scripts/s46_dev_cutin_checks.py` and `s48_dev_headway_recovery.py`; one more
column read by `s43_dev_interactions.py`). `s25` writes two tables beside the opportunity rows: lane-change attempts
(every move up to or over the line to a neighbour lane, completed or not) and vehicle records (when a vehicle is on
record, its direction, place and expected distance relative to the SDC). The data manifests, frozen before, do not hold
them: `scripts/s53_attempt_tables.py` pins every part by its hash in `prereg/attempt_tables.json`, and on a frozen sample
`s46` refuses any other. `s46` writes, on the rows of H1:
- `post_hoc_h1_like_for_like`: the comparison below and its companions;
- `post_hoc_h1_attempts` (attempts instead of completed lane changes, how they end), `post_hoc_h1_records` (how often
  the record ends within 5 s), `post_hoc_h1_junction`, `post_hoc_h1_lane_strata` (the same target lane, the side,
  finer gap bands), `post_hoc_h1_follower_size` (human followers of a car's length), `post_hoc_h1_estimators`
  (Mantel-Haenszel and logistic model on the same rows within 30 and 60 m).
On the confirmation part and the validation split `s46` leaves out the blocks written before D4, whose results are on
file. `s48` adds `post_hoc_complete_records` (H2, H3 and H5 for the events whose follower is on record throughout, and
for the others) and `post_hoc_near_sdc` (H2 to H5 against those pairs of human-driven vehicles whose follower is
within 15, 30 or 45 m of the SDC); it gives counts only where either group has fewer than 15 events.

**Main comparison** (`designs.outside_junctions.beside_sdc.completed.conditional_logit`). H1's question, between
followers recorded alike. One estimate:
- rows: those of H1 outside junctions, the restriction H2 to H5 already have, whose cutter is expected to be within 60
  m of the SDC 3.5 s later at the present velocities;
- followers: the SDC, and the human followers beside it: driving with it (headings less than 30 degrees apart), in
  another lane (centre 1.5 m or more to the side of the SDC's), centre within 15 m of the SDC's along the SDC's
  heading;
- outcome: that of H1. A recorded cut-in counts 1/P, P being the probability that such a cutter stays on record as
  long as the cut-in needed (`womdcut/record_loss.py`): Kaplan-Meier curves by kind of follower and expected distance
  up to the line, by kind of follower from the line on, both from the rows with the same kind of road and the same
  limit of 60 m. The needed time is that of the cutter's next lane change, on whichever side it is recorded;
- estimator: conditional logistic regression within the instant (segment x time step) with H1's bands of lag gap and
  cutter speed as covariates; standard error clustered by segment.
The estimator is not H1's because Mantel-Haenszel pools the rows of a whole segment, and a cut-in changes the rows
that follow it: its cutter leaves the rows for some seconds and often comes back with another kind of follower. In
simulations on the development rows with a known odds ratio (`scripts/s52_estimator_simulation.py`), Mantel-Haenszel is
6 to 8% too high for followers beside the SDC (outside junctions 5 to 10%), and 11 to 16% if the rows of the cutters
farther ahead change as well, whatever the size of the sample; were the true odds ratio 1, it would read "more
frequent" in 9 to 27% of the studies of the confirmation part's size. Within an instant the past is the same for all
rows, as in a partial likelihood; there the same simulations give an error of 0 to 4%, towards the smaller ratio. H1
itself, with all human followers, comes out 0 to 3% too high for this reason, and 4 to 7% in the second case.

**Reading, fixed now**, by the decision rule of the plan:
(a) p < 0.05 (the 95% interval leaves out 1): cut-ins are more frequent (less frequent) in front of the SDC than in
    front of human cars beside it at the same instant, by the factor estimated. If the 90% interval lies inside 0.80
    to 1.25 (the bounds of H1 in the plan), the paper adds: by less than the smallest difference the plan calls
    relevant.
(b) Otherwise, the 90% interval lies inside 0.80 to 1.25: no difference that matters.
(c) Otherwise: these data do not tell, which is no evidence that there is no difference.
The registered H1 stays as it was reported. The paper uses it as evidence that drivers cut in more often in front of
the SDC only in case (a) with a factor above 1, and the size of the effect is then the factor estimated here, not
H1's. In all other cases it says that H1 describes the cut-ins on record in front of all human followers, and gives
(a), (b) or (c) beside it. The abstract and the conclusions follow the same rule.

**Companions**, descriptive, all reported (`designs`, both kinds of rows, `all_rows` and `outside_junctions`):
- Mantel-Haenszel in H1's strata for the same rows, and the logistic model with the covariates of the registered
  hazard model added (lag gap, room ahead, the cutter's speed, its headway to its own leader, the end of its lane, the
  side);
- all rows of H1, junctions included;
- the human followers within 10, 20 and 30 m; all that drive with the SDC; all;
- the same cutter at the same instant, with the SDC behind it on one side and a human follower on the other;
- without the cutters that leave the SDC's own lane for the lane next to it, behind most of which the SDC drives;
- for each of these: cut-ins without weights, with the weights squared (records lost twice as often), attempts, and
  attempts that come 0.3 m or more over the line. An attempt belongs to the nearest follower among all stored rows of
  its cutter, chosen before the rows of H1 are;
- `lane_control`: human followers 15 to 40 m ahead of the SDC, those in its lane against those in other lanes. Do
  drivers cut in more often in the lane the SDC drives in, whoever is there? If this control lies above 1, the paper
  says that part of the main estimate may belong to the lane;
- `by_place`: the SDC and the human followers at other places against those beside the SDC, by the same estimator with
  the junction as one more covariate, over all segments, also those without a cutter in front of the SDC;
- `steps` (from H1 to the followers beside the SDC, by Mantel-Haenszel without weights), and how long records last.

**What the estimate speaks of.** It rests on the instants at which the SDC and a human car beside it both had a
possible cutter. It says nothing of the SDC without a car beside it. It includes the effect of how the SDC is driven,
and it is a relative rate: a driver may cut in in front of the one instead of the other.

**What the data can tell.** At the size of the confirmation part the standard error of the log odds ratio will be about
0.12 (simulation with the cut-ins of the development subset). If the true factor were 1.25, 1.40 or 1.67, the run would
end in case (a) with probability 0.38, 0.75 and 0.98; if it were 1, in case (b) with probability 0.14 only. Case (c) is
therefore a likely outcome unless the difference is large.

**H2 to H5** stay as registered. Where the estimate for human pairs within 15 m of the SDC has the other sign, or its
95% interval leaves out the registered estimate, the paper says so beside the registered one.

**How the design was arrived at.** The first version (2026-12-22) had two main estimates, for all rows of H1 and for
those outside junctions, both by Mantel-Haenszel in H1's strata, against the human followers beside the SDC in any
lane. On the development subset it gave 0.95 [0.62, 1.47] and 1.18 [0.69, 2.03], against 1.37 [1.09, 1.72] and 1.70
[1.25, 2.31] for H1 as registered. Before any run, it was checked there in three independent ways (recomputation,
statistics, sensing), and four things were changed, for the reasons given above and not for what they do to the
estimate, which they move in different directions:
- in another lane: 11% of the rows of the followers "beside" the SDC were of vehicles in its own lane, ahead of it or
  behind it. In front of those behind it, a cutter cuts in behind the SDC;
- one main estimate, outside junctions;
- weights from rows of the same kind of road;
- the estimator.
For the followers of the first version the new estimator gives 1.21 [0.77, 1.89] on all rows and 1.25 [0.69, 2.26]
outside junctions. The value of the main comparison as it now stands was not known when the design was committed
(f6967a6); it is at the end of this section. Other designs looked at on the development subset and not used as the main
one: near rows and weights with all followers (1.04) or those that drive with the SDC (1.09); only cutters ahead of the
SDC (0.92, 0.97); the same cutter (Mantel-Haenszel over all its rows, too high for the same reason: 1.33 [0.99, 1.79],
outside junctions 1.66 [1.15, 2.40]); the conditional logit within the segment, too high as well (1.15 [0.81, 1.65];
outside junctions 1.77 [1.11, 2.84]); with vehicles of a mined pair included (1.23 [1.02, 1.49]). Bands of the room
ahead, the closing speed, the lane's place across the road and its end as covariates change little on all rows;
outside junctions the logit within the segment falls from 1.74 to about 1.55. H2 and H3 against human pairs within 15
m of the SDC: 0.00 [-0.20, 0.20] and -0.23 [-0.43, -0.04], against -0.09 and -0.18 over all human pairs.

**On the development subset** the main comparison gives 1.28 [0.70, 2.34] (25 cut-ins in front of the SDC and 33 in
front of a human beside it at the instants with both; p = 0.42), which is case (c). Its companions outside junctions:
Mantel-Haenszel 1.01 [0.57, 1.80]; more covariates 1.30 [0.67, 2.49]; no weights 1.40 [0.77, 2.56], weights squared
1.17 [0.64, 2.14]; attempts 1.40 [0.91, 2.16]; the same cutter 1.31 [0.55, 3.09]; without cutters from the SDC's lane
1.31 [0.63, 2.71]; all human followers 1.45 [1.08, 1.95]; the control, the SDC's lane without the SDC, 0.80 [0.31,
2.03]. With junctions: 1.15 [0.73, 1.82]. After these numbers were seen, neither the main comparison nor its reading
was changed. A second recomputation by independent code then reproduced the main estimate and led to these repairs,
which leave it as it was to the last digit: the optimiser of the conditional logit lost its way in small tables (one
companion had no estimate, the control on all rows with the weights squared and more covariates); `by_place` had left
out the segments without a cutter in front of the SDC; the bootstrap of Mantel-Haenszel had left out the segments whose
weighted sums are below zero (two companions move in the fourth digit); and this text did not state four definitions of
the code (the limit of 60 m for the curves from the line on, the side of the lane change, the follower an attempt
belongs to, the junction as a covariate of `by_place`).

**Results affected.** None of the earlier results. Confirmation part: run once from the branch `confirm-d4` (that of
D3 with these changes) with `WOMD_ALLOW_DEVIATION=D4`, writing `results/confirm/cutin_checks.D4.json` and
`headway_recovery.D4.json`. In the first, the log odds ratio and the cut-ins of `steps.registered.all_rows.all_followers`
must equal those of the registered H1 (0.5110416199437591, 841 and 2,231); the interval differs by the bootstrap's draws.

**Note, 2026-12-23, after the runs.** The counts under "Why", point 3, came from a side calculation whose rows are not on
file. `qc/junction_cut_ins.py` now makes them from the rows of the main comparison: in junctions the follower was already
behind the cutter in 41 of 48 cut-ins in front of the SDC and in 62 of 74 in front of humans beside it, outside junctions
in none of 100 and in 1 of 76 (`results/dev/junction_cut_ins.json`, development subset). The paper uses these. The text
above is left as it was; no design or result rests on the difference.

## V2

2026-12-23. The changes of D4 applied to the validation split: `s25 --split validation_seg`, then the same two scripts
at the main branch with `WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V2`, writing
`results/validation/cutin_checks.V2.json` and `headway_recovery.V2.json`. The same main comparison and reading; with
about a quarter of the events its intervals are twice as wide, so it serves as a check of direction. The mean of the
two main estimates weighted by their inverse variances is given beside them as a summary of both samples; it has no
reading of its own.

## D5

2026-12-23. Post hoc; decided when the results of D4 and V2 were known, and written before any of it was run on the confirmation part or on
the validation split. The confirmation part is not unseen for this question: D4's main comparison and its control are known there, and this
analysis was designed because of the control. Only its code and its reading were fixed before the run. No result on file changes, and D4's
main comparison keeps its reading.

**Why.** D4's control compares human followers 15 to 40 m ahead of the SDC, those in its lane against those in other lanes. On the confirmation
part it gave 1.74 [1.27, 2.39], more than the main comparison (1.33 [1.04, 1.69]). The paper therefore says that the lane of the SDC may account
for some or all of the excess in front of it. As a yardstick for the main comparison the control has four faults:
1. It is not its counterpart. The main comparison sets the SDC against vehicles beside it: two lanes that both hold a vehicle at this place. The
   control sets the SDC's lane against all other lanes, also those that hold none, and a vehicle is more likely to be found in a lane that many
   drivers enter. This is real but small: with every human-driven vehicle that drives with the SDC in its place, the control gives 1.10 [0.89,
   1.36] on the development subset, with attempts 1.00 [0.85, 1.18] (`results/dev/lane_yardstick.json`, without weights; the SDC itself 0.89 [0.35,
   2.25] there). It does not explain a control of 1.74. (An earlier version of this text quoted 1.43 [0.99, 2.06]; that calculation had taken only
   vehicles that had a possible cutter themselves, which the control does not ask of the SDC.)
2. It tells lanes by the distance across the SDC's heading (less than 1.5 m). In a curve of 300 m radius a follower 40 m ahead in the SDC's own
   lane is 2.7 m aside and counts as one in another lane, which pulls the control towards 1.
3. The ratio of the main comparison to the control (0.76 [0.51, 1.13]) takes the two as independent, although they come from the same segments.
   On the development subset their correlation is 0.05, so this hardly matters.
4. It learns from few instants, so that this ratio is imprecise.

**What is added** (`womdcut/lane_match.py`, `womdcut/beside.py`, `womdcut/kerb.py`, `scripts/s54_lane_match.py`, writing files `lane_match` of their
own). Rows, outcomes, weights, bands and the estimator are D4's, outside junctions. `s43` to `s50` are as they were, except that `s46` hands over
to `s54` when a run names D5 or V3.

*The lane of a follower.* A human follower that drives with the SDC, farther ahead or behind, is in the SDC's lane if its lane on the map is the
SDC's or one that follows it (up to 4 links on, beginning at most 100 m beyond its end; behind the SDC, if the SDC's lane follows the
follower's). It is in a neighbour's lane if the same holds for the lane of a vehicle beside the SDC: one that drives with it (headings less than 30
degrees apart; vehicles at rest count too), in another lane at any distance to the side, with the centre within 15 m along the road, as in the
main comparison, whether or not a cut-in in front of it is possible. Otherwise it is in a third lane. A follower whose lane goes on from both is
left out. The lanes are the causal estimates behind the opportunity rows. Where a lane forks they name one of the branches that still lie on top of
each other, and a vehicle that is changing lanes is given one of its two lanes: on the development subset 3 of 816 followers ahead and 7 of 1,262
behind change their group if the branches of a fork count as one lane. The followers beside the SDC count as followers in a neighbour's lane, as
in D4, also the few that the map puts in the SDC's (8 of 979 rows).

*Main estimates* (`together.ahead.map.completed`). One conditional logistic regression within the instant holds the rows of D4's main comparison
(the SDC and the human followers beside it) and those of the human followers 15 to 60 m ahead of the SDC. Each follower is described by its lane
(the SDC's, a neighbour's, a third one) and its place along the road (beside the SDC, 15 to 30 m ahead, 30 to 60 m ahead), and the SDC by an
indicator of its own as well. H1's bands are covariates as before, and the standard errors are clustered by segment. The weights of the followers
farther ahead come from curves by lane (told by place) and expected distance, as in D4's control, from the rows 15 to 60 m ahead. Two ratios:
- `lane`: a human follower in the SDC's lane against one in a neighbour's lane, at the same place along the road;
- `beyond_the_lane`: the SDC against a human follower in its lane and at its place, on the assumption that the lane multiplies the odds by the
  same factor at the SDC as ahead of it.
Their product, `sdc_vs_beside`, estimates what D4's main comparison estimates, from more instants.

*The assumption* cannot be checked, and it fails if the SDC changes what happens in its own lane. On the development subset the SDC was 0.9 m/s
slower than the vehicles beside it, the human followers 15 to 45 m behind it in its lane were 0.5 m/s slower than those in a neighbour's, and its
lane had more recorded room for a cutter than a neighbour's 15 to 60 m ahead (35 against 19 m) but less at the SDC itself (19 against 25 m). Most of
the human followers in its lane ahead are its own leader (174 of 256 at the instants with an event). Drivers who pass a slower SDC and move in
well ahead of it count for the lane, not for the SDC. The error is then in favour of the lane. In simulated traffic in which no driver knows the
SDC and no lane is preferred (`scripts/s56_lane_simulation.py`, `results/dev/lane_simulation.json`; directions, not sizes) an SDC that wants to drive
10% slower gives `lane` 1.40 and `beyond_the_lane` 1.29, one that never changes lanes 2.01 and 0.45, one that leaves more room 1.89 and 0.41.

**Reading, fixed now** (95% intervals; no correction for the two estimates: if neither factor existed, (a) or (b) would come out in about 5% of
such runs). The cut-ins in front of the SDC include those of D4's main comparison, so this analysis divides the excess found there and is no second
test of it. In every case the paper gives `lane`, `beyond_the_lane` and `sdc_vs_beside`, and says that what is left for the SDC lies between the
last two if the lane counts at its place between not at all and as much as farther ahead.
(a) `beyond_the_lane` above 1: more cut-ins in front of the SDC than its lane explains, even if the lane counts as much there as farther ahead.
    The paper says that the lane may account for a part of the excess, and no longer for all of it.
(b) Otherwise, `lane` above 1: drivers enter the SDC's lane more often in front of human drivers too, and nothing is shown for the SDC beyond that.
    The paper keeps its sentence that the lane may account for some or all of the excess. It does not say that the excess is due to the lane, nor
    that the lane has more cut-ins whoever drives in it: the SDC may have caused the difference ahead of it.
(c) Otherwise: undecided. The paper says that these data do not tell the SDC from its lane, and keeps its sentence.
If `beyond_the_lane` lies below 1, the factor of the lane farther ahead is larger than the whole excess in front of the SDC. The paper says so, and
that the assumption is then in doubt; it does not say that drivers cut in less often in front of the SDC, and the sentence in the abstract stays. If
`lane` lies below 1, the paper says that drivers entered the SDC's lane less often farther ahead, which speaks against the lane as the reason for
the excess. If `sdc_vs_beside` and D4's main comparison differ in sign, the paper says that too. The article itself, not only its supplement, gives
D4's control and says that this analysis was designed after it was known.

**Companions**, descriptive, all reported:
- `ahead_and_behind`: the same with the human followers 15 to 45 m behind the SDC as well. It is more precise but not the main one: a cutter that
  moves in front of a follower behind the SDC moves in behind the SDC, which may itself be a reason to do so or not to, and around an ordinary
  vehicle in the simulated traffic it is not centred at 1 (0.71 and 1.31; `ahead` 0.88 and 1.06). The ratio of the lanes behind the SDC
  (`behind_15_45_m`) is shown beside the one ahead, and (b) is called a difference on both sides of the SDC only if both lie above 1;
- attempts in place of completed cut-ins, cut-ins without weights, lanes told by the distance across the SDC's heading;
- `lane`: by pairs of lanes and for each range (15 to 40 m and 15 to 60 m ahead, 15 to 45 m behind), the SDC's lane against a neighbour's and
  against all others as in D4;
- `variants` of the main estimates: with the covariates of the registered hazard model, as D4 has them; with the human followers in the SDC's lane
  up to 15 m ahead of it as well, at its own place; the factor of the lane apart for 15 to 30 m and 30 to 60 m; without cutters ahead that have been
  behind the SDC before; and with the neighbours' lanes told without the vehicles that are a possible cutter themselves at the instant (the vehicle
  beside the SDC was the cutter of a cut-in or attempt at 286 of 1,025 instants of the development subset, and so about to leave its lane);
- `main_checks`, on D4's main comparison itself: standard errors over drives in place of segments; the segments that share no time with another one
  alone; one segment left out at a time, with the weights kept; a jackknife over 50 parts of the segments that estimates the weights anew each time;
- `lanes_to_the_kerb` (`womdcut/beside.py`): D4's main comparison, and the same with the human followers at all places along the road (D4's
  `by_place`), with the number of lanes between the follower's lane and the kerb held constant. The external plan needs this on nuPlan, whose
  recording vehicle keeps near the kerb, and this is its counterpart. The paper gives the main comparison with the lanes beside the one without; it
  has no reading of its own.

**What the data can tell.** Standard errors of about 0.12 (`lane`) and 0.16 (`beyond_the_lane`) are to be expected on the confirmation part (0.30 and
0.39 on the development subset, where the main comparison has 0.31; it had 0.12 on the confirmation part). If nothing were known of that part, (a)
would come out with probability 0.44 or 0.73 for a factor of 1.33 or 1.50 left for the SDC. But D4's main comparison and control are known for the
same rows, and they fix most of the outcome. `beyond_the_lane` lies above 1 only if it is estimated at about 1.35 or more, that is, above the whole
excess of 1.33; with `sdc_vs_beside` near 1.33 this needs an estimate of `lane` below 0.98, and the control, 1.74, shares rows with `lane` (the two
estimates correlate at 0.57 to 0.67 on the development subset). From these numbers (a) has a probability of 0.00 to 0.05, (b) of 0.65 to 0.98 and
(c) of 0.02 to 0.29, by what is assumed about the difference between the control and `lane`; `beyond_the_lane` lies below 1 with a probability of
0.09 to 0.47. The run is made for a matched number for the lane, not because it might clear the SDC.

**How the design was arrived at.** The first version had the pairs only (commit ee98c6d). Its ratio of the main comparison to the pair 15 to 40 m
ahead, 1.41 [0.49, 4.03], had a standard error of 0.54; the one model was added because it uses the instants at which one of the four kinds of follower
is missing. Earlier side calculations, without weights and with lanes told by place, gave between 0.87 and 1.54 for the SDC's lane against a
neighbour's, by range and outcome. An independent recomputation from the stored tables reproduced 111 numbers; it and a second review brought the
reading, the variants, the checks before writing and the start through `s46`.

**On the development subset** (`results/dev/lane_match.json`): `lane` 1.09 [0.61, 1.95], `beyond_the_lane` 1.23 [0.57, 2.67], `sdc_vs_beside` 1.34 [0.83,
2.16], which is case (c), from 45 cut-ins in front of the SDC, 26 in front of human followers in its lane, 89 in neighbours' lanes and 6 in third
lanes; attempts 1.27 [0.79, 2.05], 1.30 [0.71, 2.36] and 1.65 [1.15, 2.37]. With the followers behind the SDC 1.21 [0.80, 1.81] and 1.09 [0.61, 1.96],
with attempts 1.40 [1.02, 1.92] and 1.06 [0.69, 1.63]. The variants, `lane` and `beyond_the_lane`: covariates 1.02 and 1.31; own lane within 15 m 1.27 and
1.01; by distance 0.97 and 1.39 (30 to 60 m: 1.36); never behind the SDC 1.01 and 1.33; neighbours' lanes without possible cutters 0.96 and 1.43. The
standard error of the main comparison is 0.307 over segments and over drives alike, because no two segments with a counted cut-in share a drive
there, so that this check says nothing on this subset; one segment left out at a time gives 0.323; the jackknife 0.309, but it depends on the
division (30 others gave 0.27 to 0.43 with the weights kept). On the independent segments alone the estimate is 1.12 [0.55, 2.27]. With the lanes to the
kerb the main comparison is 1.29 [0.71, 2.34] in place of 1.28 [0.70, 2.34], and with the followers at all places 1.30 [0.85, 1.98] in place of 1.32
[0.88, 1.99]: the lanes of the SDC and of the vehicles beside it differ, but the effects nearly cancel. Because the recorded time steps vary by
fractions of a millisecond, a lane change that begins exactly at a step can be credited at two instants (1 of 856 cut-ins outside junctions; the main
comparison does not change without it).

**Results affected.** None on file. Confirmation part: one run of `scripts/s46_dev_cutin_checks.py` from the branch `confirm-d5` (that of D4 with the
files named above and this text) with `WOMD_SAMPLE=confirm WOMD_ALLOW_DEVIATION=D5`, writing `results/confirm/lane_match.D5.json`. The guard reads a frozen
sample only from a script that is in the tag, and `s54` is not, so `s46` hands over to it. `s54` prints and writes nothing unless its main comparison and
its control 15 to 40 m ahead equal those of `cutin_checks.D4.json`. A run that ends without its file has shown nothing and may be repeated.

**Note, 2026-12-23, after the first start.** The first start (commit b882c06, 23:05 to 23:23) ended at this check, without a file. It showed one line:
the main comparison was as on file, the control was not, for none of the three outcomes. The fault is in the check, which compared two different
things. This analysis leaves out a follower whose lane goes on from both, here one that is less than 1.5 m aside of the SDC's heading and less than 1.5 m
aside of a vehicle beside it. D4's control has no such rule and counts it in the SDC's lane. On the development subset there is no such row 15 to 40 m
ahead at an instant with an event (0 of 322), so the rehearsal could not show the difference; 15 to 45 m behind the SDC there are 4 of 657, and there D4's
function and D4's rule applied to the rows of this analysis agree to 1e-7, while leaving the 4 rows out gives other values. `s54` now repeats D4's
control by D4's own rule for the check, and writes it with the number of such rows (`d4s_control`). A test holds this case. No estimate, variant or
reading of this analysis is changed. The run is made again with the check corrected; V3 had not been started.

## V3

2026-12-23. The analysis of D5 on the validation split, run once from the main branch by `scripts/s46_dev_cutin_checks.py` with `WOMD_SAMPLE=validation
WOMD_ALLOW_DEVIATION=V3`, writing `results/validation/lane_match.V3.json`. The standard errors will be about 0.25 and 0.33, so it serves as a check of
direction and has no reading of its own.

**Correction, 2026-12-24.** The note at the end of D5 says that V3 had not been started. It had been, for 11 seconds: the job was waiting in the
queue behind the first start of D5 and began when that ended (2026-12-23, 23:23:20); it was stopped by hand at once, because the check that had ended
D5 was still at fault. It had shown nothing and written nothing. The result comes from the next start, 2026-12-24, 00:22 to 00:30, from commit
21eacc6.

**Second correction, 2026-12-24 (after both runs).** "No lane is preferred" in the text of D5 on the simulated traffic is inexact. In `scripts/s56_lane_simulation.py` the rate of
lane changes for a route differs between the three lanes at random (standard deviation 0.3 of its logarithm). What the text needs holds: no driver there knows the SDC. The
text itself stays as it was at the run.

## D6

2026-12-24. Post hoc; decided when the results of D4, D5, V2 and V3 were known, and written before any of it was run on the confirmation part or on
the validation split. It is the fifth analysis added after the results of the confirmation part were known (D2 to D6; D1 changed the use of memory
alone), tests no new hypothesis, and is not corrected for the number of such analyses. It asks how certain the results are if segments of one street
go together, and how much of the excess of D4 is left at equal habit of the lane, equal speeds and equal room ahead. It can narrow a caveat of the
paper or confirm it. It cannot add evidence that drivers treat the SDC differently. The registered decisions and the 1.33 of D4 stay whatever comes
out.

The confirmation part is not unseen for these questions. Known there is every estimate that gets a new error, and the excess that is set against the
lanes, the speeds and the room. Known are also some odds ratios with related things held:
- the speeds: in the registered hazard model, over all followers and across segments, the odds ratio is not lower when the closing speed and both
  accelerations are held (1.69 against 1.66). On the rows of H1 the SDC is on average as fast as human followers (9.2 m/s both), but slower against
  its possible cutters (by 2.3 against 1.7 m/s);
- the room, as the cutter has it ahead in the target lane: H1 within bands of it is 1.57 [1.40, 1.75] against 1.67 (D3), and D4's main comparison with
  the covariates of the total model, this room among them, is 1.46 [1.13, 1.90] against 1.33;
- the lane: with the number of lanes to the kerb held, `added` is 1.32 [1.04, 1.68] and `by_place` 1.35 [1.14, 1.60], about as on file (D5).

None of these compares the SDC with the vehicles beside it at equal speeds or at equal habit of the lane. Not known there are the errors over streets
and by how much the odds ratios move with what is held here.

**Why.** Reviews of the manuscript left three questions that the results on file do not answer.
1. *The same streets.* The errors so far take the segments as independent, or the drives they come from. But WOMD's vehicles pass the same streets on
   many trips. If drivers cut in more readily at some places, or the SDC is driven in its own way there, the segments of one street go together, and
   the errors are too small.
2. *The lane or the vehicle.* By D5 drivers enter the SDC's lane more often than a neighbour's, ahead of human drivers too (1.52 [1.19, 1.94]), and
   nothing is shown for the SDC beyond that (0.88 [0.64, 1.21]). Drivers may like the lane that the SDC keeps to, whoever drives in it. Or the SDC
   makes them enter its lane, also ahead of the vehicles in front of it. If it is the lane, it is so on every trip.
3. *The SDC is slower.* On the development subset it drove 0.9 m/s slower than the human-driven vehicles beside it (9.8 against 10.7 m/s). H1's bands
   hold the gap and the cutter's speed constant, not the speed of the follower. A driver who passes a slower vehicle and moves in ahead of it does so
   whoever drives it.

The paper says since these reviews that the lane or the lower speed may account for some or all of the excess that D4 leaves.

**What is added.** `womdcut/streets.py`, `womdcut/other_trips.py`, `scripts/s65_street_errors.py`, `scripts/s55_lane_yardstick.py` (its mean over
instants), `womdcut/beside.py` and `womdcut/clogit.py` as they are for the external plan (used here are the columns HELD and `moves`; the lanes on
other days are not), and in `womdcut/lane_match.py` that the model of D5 can hold further columns constant. The results go to files `street_errors` of
their own. `s43` to `s54` are as they were, except that `s46` hands over to `s65` when a run names D6 or V4.

*Common coordinates.* WOMD names no street and gives no date, and every segment has coordinates of its own, but a lane of the map has the same shape
in every segment that shows it. Two segments are linked if at least 5 lanes of different shapes lie at one and the same shift, and linked segments
come into common coordinates. The 70,541 segments of `training_20s` lie in 1,615 pieces of map, the four largest with 87% of them; the 14,600 of the
validation split in 1,045, the four largest with 54%. Read for this, and for the habit below, are the maps and the SDC's own path in all segments of a
split, those of the confirmation part among them, nothing of any other vehicle. It was done for both splits before this text was written; the tables
are pinned (`prereg/street_tables.json`). A reviewer laid 5,971 random pairs of linked development segments over each other and found no wrong link;
at least 0.4% of the segments lie in another piece of map than most of their street.

*Errors over streets* (`over`). A stretch of street is a square of 250 m in these coordinates, apart for the quarter of the compass towards which the
SDC drives in the middle of its segment; 100, 500 and 1,000 m are shown too. In `training_20s` there are 9,039, and a segment of the confirmation part
shares its own with 58 others of that part on average. About three in ten of the other trips past the place of a cut-in belong to another stretch; the
larger squares show whether that matters. With errors over stretches come H1 to H5 as registered (H1: the bootstrap draws stretches in place of
segments), D4's main comparison, `by_place` (below), and the three ratios of D5's main model, for completed cut-ins and attempts. The estimates stay
as they are. The same tables show that 82% of the segments of the confirmation part lie on a stretch that also holds segments of the development
subset, 5 of them in the median: the confirmation part is new segments, not new streets, and the paper says so whatever becomes of D6.

*What is held constant* (`explained`), for each row, a follower at one instant:
- `habit`, how often the SDC takes the follower's lane on its other trips. T counts the segments of other drives whose SDC path passes the follower's
  place in the direction of the SDC at most 15 m aside, or begins or ends within 3 m of it, and S those at most 1.75 m aside, in the lane; the
  covariate is log((S + 1) / (T + 3)). Of two lanes at one place its difference is the log odds that the SDC takes the one rather than the other on
  other trips, a propensity score: at equal habit the SDC is in the one lane and a human in the other for reasons of this trip, not for what the lanes
  have on every trip. (Segments of one trip that share less than 2 s cannot be linked, D2, so this trip itself, a little later, may be among the
  "other" ones.)
- `speeds`: the cutter's, and the follower's less the cutter's with one slope where the follower is faster and one where it is slower (differences
  beyond 10 m/s count as 10; steps of 0.5 m/s, and of 1 m/s for the cutter's).
- `room`, from the follower to the vehicle ahead of it: the distance, its log, and whether nobody is on record within 100 m.

The speeds do not suffice, because a vehicle that wants to drive slower also has more room ahead of it, and drivers move into room. In the simulated
traffic of `s56`, in which nobody knows the SDC, one that wants to drive 10% slower than the others has an odds ratio of 1.86 in `added` and 1.50 in
`by_place`; at equal speeds 1.46 and 1.26 are left, at equal speeds and room 0.99 and 0.96 (`scripts/s66_slower_simulation.py`,
`results/dev/slower_simulation.json`). But holding the room can also make an excess. An SDC that keeps to the lane that drivers enter most has 1.03
and 0.98 as it is, 0.92 and 0.88 at equal speeds, and 1.28 and 1.24 with the room held as well, although nobody knows it. So an excess counts as left
only if it is left in both models: with habit and speeds, and with the room as well. In the simulated traffic in which nobody knows the SDC next to
none is: the lower of the two is at most 1.07, for one that drives 20% slower. If drivers do seek the gap ahead of the SDC, 1.33 times as often as
others, both lie above those of the ordinary case (1.01 and 1.20 against 0.91 and 0.96 in `added`). A fall can be made too: around an SDC that keeps a
headway of 2.0 s, against 1.2 s on average, `added` and `by_place` go from 0.81 and 0.65 to 0.53 and 0.56 with speeds and room held, although its
driving makes no excess. So a fall is read as what these things may account for, not as what they do.

*The models.* A conditional logit within the instant with H1's bands and D4's weights, on three sets of rows.
- `added`: D4's main comparison, the SDC against the human followers beside it.
- `by_place`: all human followers that drive with the SDC, with their place along the road held constant (on file with D5). Its odds ratio for the SDC
  is still that against the vehicles beside it, but it also counts the instants at which none of these has a possible cutter: 247 of its 401 cut-ins
  ahead of the SDC on the confirmation part. There the SDC is set against followers elsewhere, and the place along the road is taken to make the same
  difference at every instant. `apart` gives the SDC at both kinds of instant by itself. Two indicators, for human followers in the SDC's lane more
  than 15 m ahead of it and behind it (told by the distance across its heading), keep what the SDC does to its own lane from being taken for the
  habit.
- `lane`: D5's model with its three ratios, lanes told by the map.

Each is fitted without these covariates, with each kind, with habit and speeds, with speeds and room, and with all three (`all`), on the same rows.
The change that they make is taken, in `added` and `by_place`, from the model with the two indicators alone (`own_lane`, on no earlier file), in
`lane` from D5's model. The change has an error of its own, by a jackknife that leaves out one unit at a time in one Newton step (tests set it against
full refits). The odds ratios have the sandwich error of the results on file and beside it the same jackknife; with few cut-ins either can be off by
some percent, and the larger one is taken. Companions, descriptive: attempts; the habit in four classes in place of one slope; the speeds and the room
as curves (restricted cubic splines with five knots) in place of straight lines; `added` with the covariates of the registered hazard model, those of
its total model, as on file in D4, and those of its direct model, which holds the closing speed and both accelerations as well; and `driving.between`,
the speed of the SDC and the room ahead of it against those of the human followers beside it, over all instants with both.

*How the design was arrived at.* The first version held only the speeds and was to be read by `added`, with `by_place` beside it. On the development
subset `added` at equal speeds then gave 0.95 [0.51, 1.78] and `by_place` 1.21 [0.80, 1.84]. After that the habit was added, and the second version
was to be read by `by_place` alone, because it holds the followers in other lanes that tell what the habit is worth and has the smaller error (0.087
against 0.124 on file). D4 and D5 had listed it as descriptive. Five independent reviews of the second version, before the authors were asked,
objected to this change of the deciding comparison after a result was seen, to a lane told by distance and not by D5's model, and to holding the
speeds without the room. So here `added` and `by_place` are read by one and the same rule, and the wording follows from both; the lane is read in D5's
model. The version made after these reviews (2f3e62c, development run in 163bd8d) read the model with all three held alone and had letters for the
curves and for `beyond_the_lane` too; when the simulated traffic had shown that holding the room can itself make an excess, the rule with two models
took its place (410ff92). By either rule every letter on the development subset is (c). The two indicators and the enlarged fall in case (a) came
after the first results on the development subset; `apart`, the habit in D5's model, the room, the curves, the simulated traffic and the rule that (a)
needs both models after the reviews. No model is added after this.

**Reading, fixed now.** All intervals are 95%, each with the largest of its errors over segments and over stretches of 250 m (sandwich and jackknife).
Completed cut-ins decide. The errors of the estimates on file are shown for all four sizes of the squares; if another size would change a statement
the paper says so.

*Streets.* The paper says by how much the errors over stretches of 250 m differ from those over segments, and gives the interval of D4's main
comparison with the larger of the two. Smaller errors over stretches change nothing; a difference of some 8% either way is chance. The registered
decisions stay as they are. If one of H1 to H5 is no longer significant after Holm's correction with these errors, or the interval of the main
comparison then includes 1, the paper says so wherever it gives that result, the abstract included. The main comparison is the one that is near its
limit: its interval includes 1 once its error is 1.16 times the one on file. If one error grows alone, H5 is lost at 1.32 times, H3 at 1.54, the
others at 1.9 or more; if all five grow alike, H5 at 1.32, H3 at 1.34, H2 at 1.54, H4 at 1.68 and H1 at 4.17.

*What is left of the excess.* `added` and `by_place` are each read by two models, with habit and speeds (`habit_and_speeds`) and with the room as well
(`all`); the letters are in `explained.case`:
(a) In both models the odds ratio is above 1: more cut-ins ahead of the SDC than the lanes that it usually takes, its speed at that instant and the
    room ahead of it explain. The habit is known with an error and leaves a part of a liking for these lanes, a fifth or less (below). So, if the odds
    ratio falls with the habit alone, (a) must also hold with that fall enlarged by one half, which is more than enough for that.
(b) Otherwise, the change that one of the two models makes lies below 0: what it holds may account for a part of the excess, and none is shown beyond
    it that is there with the room held as well as without.
(c) Otherwise, or without an estimate: undecided.

The paper gives the changes with their intervals first, then the odds ratios of both comparisons as they are and by both models, then, in the results,
the discussion, the conclusion and the abstract alike:
1. (a) in both comparisons: the lanes that the SDC usually takes, its speed and the room ahead of it do not account for all of the excess. The clause
   that its lower speed may do so goes.
2. (a) in one of the two: the odds ratios of both in one sentence, that an excess is left in the one comparison and that in the other none is shown
   that is there with the room held as well as without. The clause stays.
3. (a) in neither, (b) in one or both: these things may account for a part of the excess, and none is shown beyond them that is there with the room
   held as well as without.
4. (c) in both: the text stays as it is.

If a comparison has no (a) but the odds ratio of one of its two models is above 1, the paper says so with its number wherever it says that none is
shown. If the odds ratio is above 1 in both models and (a) fails by the enlarged fall alone, the paper adds that the error of the habit could account
for an excess of this size. If the estimate by the curves, of `apart` or for attempts lies on the other side of 1, it says so. As a part of the
explanation it names only what lowers the odds ratio by itself, with an interval below 0.

What this cannot show. If these things have little to do with cut-ins, the estimate on file ends in (a) for `by_place` by itself; so (a) is no new
evidence for the excess, it only says that they are not its explanation. The habit holds the lanes that the SDC usually takes, not the lane in which
it is at that moment, its traffic and what brought the SDC there. The sentence that the SDC's lane, which drivers enter more often ahead of human
drivers too, may account for some or all of the excess therefore stays in every one of the four. The 1.33 stays the answer to D4's question: how fast
a vehicle drives and how much room it leaves is a part of how it is driven, and drivers who move in ahead of a slower vehicle do take advantage of it.
The speeds are those of the row, at most 0.5 s before the onset. If the SDC had slowed down for the cutter before that, holding them would hide a part
of the effect; reviewers found no clear sign of it on the development subset. In `by_place` it does not slow down before onsets. In `added` the
followers that are cut in on, the SDC and human drivers alike, had gained 0.57 m/s (standard error 0.21) less over the last 2 s than the others at the
same instant; these are 48 cut-ins, this is one of several contrasts, and for attempts it is 0.16 (0.17). With the speeds of one second earlier the
changes are nearly the same (−0.09 against −0.09 in `by_place`, −0.32 against −0.37 in `added`).

*The lane of D5.* Its ratio `lane` is read by the same two models and the same rule, in the results and in Section S2 of the paper:
(a) Ahead of human drivers too, drivers enter the lane in which the SDC is now more often than lanes that it takes as often on its other trips and in
    which the vehicles are as fast and have as much room. The paper says that these do not account for all of this factor, and that the SDC, how
    seldom it changes lanes, or what brought it into this lane on this trip, may be behind the rest. (In the simulated traffic `lane` stays above 1
    with speeds and room held if the SDC never changes lanes: 1.25, or 1.79 in the lane that drivers enter most.)
(b) They may account for a part of this factor, and the paper says so. (A fall is no proof: around the simulated SDC
    that differs from the others only in that it never changes lanes, `lane` falls from 2.01 to 1.25 with speeds and room held.)
(c) Undecided, as D5 left it. The other two ratios of D5 get no letter: with 0.88 on file for `beyond_the_lane` there is no excess to explain, and
`sdc_vs_beside` is the excess of `added` once more.

**What the data can tell.** The errors to expect follow from those on file and from the development subset, which has 70 cut-ins ahead of the SDC in
`by_place` against 401, and 25 in `added` against 154. The standard error of the log odds ratio should be near 0.09 in `by_place` with habit and
speeds held and 0.09 with the room as well, and near 0.14 and 0.16 in `added`; those of the changes near 0.02 and 0.03, and 0.08 and 0.12. If they
changed nothing, (a) would come out in `by_place` nearly always and in `added` in a third of the cases. If they change what they change on the
development subset, with its errors, the four outcomes have probabilities of about 0.07, 0.6, 0.33 and 0, and where only one comparison gives (a) it
is `by_place` nearly always. In about 0.3 of all cases a comparison without (a) has an odds ratio above 1 in one of its two models. So the likeliest
result is that an excess is left against all followers along the road and that none is shown against the vehicles beside the SDC; the abstract then
keeps its clauses on the lane and on the lower speed. For `lane` (a) has a probability of about 0.7.

**On the development subset** (`results/dev/street_errors.json`), 9,327 segments with rows of H1 on 2,755 stretches, each sharing its own with 11
others.

*Streets.* The errors of the estimates on file over stretches of 250 m are 0.92 to 1.04 times those over segments (H1 to H5: 0.98, 1.04, 0.97, 0.98,
1.00; D4's main comparison 0.99; `by_place` 0.98), and 0.92 to 1.08 times with squares of any of the four sizes. Only segments that tell of an
estimate can raise its error. In the main comparison there are 57 such segments on 52 stretches, each with 0.2 others on its own; on the confirmation
part there are 302, and it should be about 1. In `by_place` these numbers are 357, 254, 1.0 and about 6, so the subset can say little about the growth
there. The errors of the changes that the habit makes do grow, because the habit belongs to the place: 1.13 times in `by_place` for completed cut-ins
and 1.23 times for attempts.

*Speeds and room.* The SDC is slower than the vehicles beside it, but does not have more room ahead: 31 against 38 m. Part of that is what is on
record: a leader that is hidden from the SDC counts as none, and ahead of the SDC nobody is on record within 100 m at 11% of these instants, ahead of
those beside it at 19%. Where both have somebody it is 22.5 against 23.3 m. So the SDC does not look like a vehicle that is slower only because it
wants to be.

*Habit.* Another trip passes the place of 95% of the rows of the SDC and of 93% of those of the vehicles beside it, 30 and 31 trips in the median. On
these the SDC takes the lane in which it is now in 44% of the cases, that of a vehicle beside it in 22%. From the lowest class of the habit to its
highest, 17, 32, 48 and 83% of these rows are the SDC's. No liking for the lanes that it usually takes is shown: the odds of a cut-in rise by a factor
of 1.00 [0.82, 1.23] per unit of the habit in `by_place`; in proportion to how often the SDC takes the lane it would be 2.72.

| Odds ratio of the SDC, completed cut-ins | as on file | habit | speeds | room | habit and speeds | all three |
|---|---|---|---|---|---|---|
| `added` (25 and 33 cut-ins ahead of the SDC and beside it) | 1.28 [0.68, 2.41] | 1.31 [0.66, 2.61] | 0.95 [0.49, 1.84] | 1.46 [0.75, 2.85] | 0.97 [0.48, 1.97] | 1.09 [0.48, 2.44] |
| `by_place` (70 and 66, 279 elsewhere) | 1.32 [0.88, 2.00] | 1.31 [0.86, 2.00] | 1.21 [0.80, 1.83] | 1.36 [0.89, 2.08] | 1.23 [0.81, 1.87] | 1.26 [0.81, 1.94] |
| `by_place`, with the two indicators alone | (1.31 [0.87, 1.99]) | | | | | |
| `by_place`, somebody beside the SDC | (1.22 [0.74, 2.01]) | | | | | 1.12 [0.68, 1.86] |
| `by_place`, nobody beside it | (1.44 [0.81, 2.57]) | | | | | 1.45 [0.78, 2.69] |
| D5's `lane` | 1.09 [0.59, 2.00] | 1.04 [0.56, 1.94] | 1.17 [0.63, 2.18] | 1.04 [0.56, 1.91] | 1.13 [0.60, 2.11] | 1.03 [0.54, 1.95] |
| D5's `beyond_the_lane` | 1.23 [0.56, 2.72] | 1.20 [0.55, 2.65] | 1.02 [0.47, 2.25] | 1.42 [0.64, 3.14] | 1.00 [0.46, 2.21] | 1.12 [0.50, 2.50] |
| D5's `sdc_vs_beside` | 1.34 [0.83, 2.18] | 1.25 [0.75, 2.08] | 1.20 [0.74, 1.95] | 1.47 [0.89, 2.43] | 1.13 [0.68, 1.88] | 1.15 [0.68, 1.96] |

In parentheses: from this analysis, on no earlier file. The changes of the log with the habit, the speeds, the room, habit and speeds, and all three
are −0.00 (0.05), −0.08 (0.04), +0.04 (0.03), −0.07 (0.06) and −0.04 (0.07) in `by_place`, +0.02 (0.11), −0.30 (0.17), +0.13 (0.12), −0.28 (0.19) and
−0.17 (0.29) in `added` and −0.05 (0.05), +0.07 (0.07), −0.05 (0.06), +0.04 (0.09) and −0.05 (0.12) in `lane` (standard errors in parentheses). With
curves in place of straight lines all three leave 0.98 [0.41, 2.34], 1.22 [0.79, 1.90] and 0.95 [0.50, 1.80] in `added`, `by_place` and `lane`. For
attempts the odds ratios with all three held are 1.75 [1.03, 2.97], 1.33 [0.98, 1.81] and 1.19 [0.71, 2.00]. `added` with the covariates of the
registered total model is 1.30 [0.59, 2.83], with those of the direct one 0.83 [0.34, 2.02]. By the reading above the subset gives (c) for both
comparisons and for `lane`.

*How much of a liking the habit leaves.* Cut-ins were drawn on the rows of attempts, on which the SDC has no effect but the log odds rise one for one
with the habit as some of the other trips show it, and the habit was held constant as the rest of them show it (50 divisions of the drives, 20 draws
each). With nine tenths of the trips for the habit 0.20 (0.03) of the liking stays in `by_place`, 0.18 (0.04) in `added` and −0.02 (0.08) in `lane`
(standard errors in parentheses); with a fifth of them 0.46 (0.01), 0.52 (0.02) and 0.45 (0.03). The analysis uses all other trips. One half more of
the fall than the habit shows would stand for a third that stays.

**Results affected.** None on file. Confirmation part: one run of `scripts/s46_dev_cutin_checks.py` from the branch `confirm-d6` (that of D5 with the
files named above, the pinned tables and this text; the simulated traffic is not needed there) with `WOMD_SAMPLE=confirm WOMD_ALLOW_DEVIATION=D6`,
writing `results/confirm/street_errors.D6.json`. `s65` shows and writes nothing unless every estimate and error over segments equals the one on file
(to 1e-6). A run that ends without its file has shown nothing and may be repeated.

## V4

2026-12-24. The analysis of D6 on the validation split, run once from the main branch by `scripts/s46_dev_cutin_checks.py` with
`WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V4`, writing `results/validation/street_errors.V4.json`. The other trips are those of the validation
split. It serves as a check of direction and has no reading of its own (the file has no cases): the paper gives its odds ratios with and without what
is held for both comparisons, whatever they are. There the two differ already on file, 1.04 [0.63, 1.72] in `added` and 1.44 [1.02, 2.03] in
`by_place`. The habit is known much worse there: at places of the SDC's own path 4 other trips pass in the median, against 19 in `training_20s`, and
none at a quarter of the places. About half of a liking for its lanes would stay (the last of the shares above), so an odds ratio that does not move
with the habit there does not speak against such a liking.

*Starts.* The first start (from `eac9966`, 25 December 2026, 01:05 EST) ended after ten minutes with `FileNotFoundError`: the external disk that holds
`derived/streets` had dropped out of the system while the script ran, and `validation_seg_path.parquet` was no longer there when it was to be read a second
time. Nothing was shown or written. The run is started again from the same code; the script checks the sha256 of the tables (`prereg/street_tables.json`)
before it works. The second start (from `56a4dc7`, 01:20) wrote the result.
