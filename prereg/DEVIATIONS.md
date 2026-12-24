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

2026-12-24. Post hoc; decided when the results of D4, D5, V2 and V3 were known, and written before any of it was run on the confirmation part or on the
validation split. The confirmation part is not unseen for these questions: every estimate that gets a new error is known there, and so is the excess
that is set against the lanes and the speeds. Not known there are the errors over streets and by how much the odds ratios move. No result on file changes.

**Why.** Reviews of the manuscript left three questions that the results on file do not answer.
1. *The same streets.* The errors so far take the segments as independent, or the drives they come from. But WOMD's vehicles pass the same streets on
   many trips. If drivers cut in more readily at some places, or the SDC is driven in its own way there, the segments of one street go together, and
   the errors are too small.
2. *The lane or the vehicle.* By D5 drivers enter the SDC's lane more often than a neighbour's, ahead of human drivers too (1.52 [1.19, 1.94]), and nothing
   is shown for the SDC beyond that (0.88 [0.64, 1.21]). That can mean two things. Drivers like the lane that the SDC keeps to, whoever drives in it.
   Or the SDC makes them enter its lane, also ahead of the vehicles in front of it. If it is the lane, it is so on every trip.
3. *The SDC is slower.* On the development subset it drove 0.9 m/s slower than the human-driven vehicles beside it (9.8 against 10.7 m/s,
   `results/dev/lane_yardstick.json`). H1's bands hold the gap and the cutter's speed constant, not the speed of the follower. A driver who passes a
   slower vehicle and moves in ahead of it does so whoever drives it: in the simulated traffic of `s56`, in which nobody knows the SDC, one that wants to
   drive 10% slower gives a main comparison of 1.86.
The paper says since these reviews that the lane or the lower speed may account for some or all of the excess that D4 leaves.

**What is added** (`womdcut/streets.py`, `womdcut/other_trips.py`, `scripts/s65_street_errors.py`, the part SPEEDS HELD of `womdcut/beside.py`, `moves` in
`womdcut/clogit.py`, writing files `street_errors` of their own). `s43` to `s54` are as they were, except that `s46` hands over to `s65` when a run
names D6 or V4.

*Common coordinates.* WOMD names no street and gives no date, and every segment has coordinates of its own. But a lane of the map has the same shape in
every segment that shows it. Two segments are linked if at least 5 lanes of different shapes lie at one and the same shift, and linked segments come into
common coordinates. The 70,541 segments of `training_20s` lie in 1,615 pieces of map, the four largest with 87% of them; the 14,600 of the validation
split in 1,045, the four largest with 54%. Read for this, and for the habit below, are the maps and the SDC's own path in all segments of a split, those
of the confirmation part among them, nothing of any other vehicle. It was done for both splits before this text was written.

*Errors over streets* (`over`). A stretch of street is a square of 250 m in these coordinates, apart for the quarter of the compass towards which the SDC
drives in the middle of its segment; 100, 500 and 1,000 m are shown too. In `training_20s` there are 9,039; a segment of the confirmation part shares its
own with 58 others of that part on average. With errors over stretches come H1 to H5 as registered (H1: the bootstrap draws stretches in place of
segments), D4's main comparison and `by_place`, and the three ratios of D5's main model, for completed cut-ins and attempts. The estimates stay as they are.

*The habit of the lane* (`explained`). For each row, a follower at one instant, it is counted how many segments of other drives have an SDC path that passes
the follower's place in the direction of the SDC: T, those at most 15 m aside of it, and S, those at most 1.75 m aside, in its lane. The covariate
`habit` is log((S + 1) / (T + 3)). Of two lanes at one place its difference is the log odds that the SDC takes the one rather than the other on its other
trips, a propensity score. At equal habit the SDC is in the one lane and a human in the other for reasons of this trip, not for what the lanes have on
every trip. (Segments of one trip that share less than 2 s cannot be linked, D2, so this trip itself, a little later, may be among the "other" ones. With
some 30 trips past a place that moves the habit little.)

*Speeds held* (`explained`). The speed of the cutter, and the speed of the follower less that of the cutter, with one slope where the follower is faster and
one where it is slower (differences beyond 10 m/s count as 10; steps of 0.5 m/s, and of 1 m/s for the cutter's speed).

*The models.* A conditional logit within the instant with H1's bands and D4's weights, on two sets of rows: `by_place`, all human followers that drive with
the SDC, with their place along the road held constant (on file with D5), and `added`, D4's main comparison. (i) As on file. (ii) `own_lane`, with two
indicators, for human followers in the SDC's lane more than 15 m ahead of it (`own_ahead`) and behind it, so that what the SDC does to its own lane is
not taken for the habit. (iii) With the habit as well, with the speeds, and with both. Each of (iii) comes with its change against (ii) on the same rows; the
change has an error of its own, by a jackknife that leaves out one unit at a time in one Newton step (tests set it against full refits). Companions,
descriptive: attempts; the habit in four classes in place of one slope; and D4's main comparison with the covariates of the hazard model that was
registered before any of these results was known, those of its total model, as on file in D4, and those of its direct model, which holds the closing speed
and both accelerations as well. `speeds.between` gives the speed of the SDC and of the human followers beside it, over all instants with both.

**Reading, fixed now.**

*Streets.* The paper says by how much the errors over stretches of 250 m differ from those over segments, and gives the interval of D4's main comparison
over them. The registered decisions stay as they are. If one of H1 to H5 is no longer significant after Holm's correction with these errors, or the
interval of the main comparison then includes 1, the paper says so wherever it gives that result, the abstract included.

*What is left of the excess.* By `by_place`, completed cut-ins: its odds ratio on file, 1.33 [1.13, 1.58], is that of the main comparison, 1.33 [1.04, 1.69],
from 401 instead of 154 cut-ins ahead of the SDC, and it has the followers in other lanes that tell what the habit is worth. All intervals are 95%, each
with the larger of its errors over segments and over stretches of 250 m. The model with the habit and the speeds decides; the two with one of them say
which of them matters.
(a) The odds ratio is above 1: more cut-ins ahead of the SDC than the lanes that it usually takes and its lower speed explain. The paper says so, and no
    longer that they may account for all of the excess. The habit is known with an error and leaves about a third of such a liking (below). So, if the
    odds ratio falls with the habit, this case must also hold with that fall enlarged by one half. If the change lies below 0 as well, the lanes and the
    speed account for a part, and the paper says that too.
(b) Otherwise, the change lies below 0: they account for a part of the excess, and none is shown beyond them. The paper says so in the article itself
    and in the abstract.
(c) Otherwise: undecided. The paper keeps its sentence that the lane or the lower speed may account for some or all of the excess.
In every case the article gives the odds ratio with and without them, and `added` beside it. The 1.33 stays the answer to D4's question: how fast a vehicle
drives is a part of how it is driven, and drivers who move in ahead of a slower vehicle do take advantage of it. (a) does not show that drivers know the
SDC: what the SDC and other drivers see in a lane at that moment, its traffic and its room, is not held constant. If an odds ratio lies below 1, or attempts, `added` or a companion say something else, the paper says that too.

*The lane of D5.* By `own_ahead` at equal habit, in the same way.
(a) It is above 1: ahead of human drivers too, drivers enter the lane of the SDC more often than other lanes that it takes as often on its other trips. The
    factor of the lane in D5 then does not only belong to the lane, and the paper says that the SDC, or what brought it into this lane on this trip, may
    be behind it.
(b) Otherwise, its change lies below 0: the factor goes with the lanes as such, at least in part, and the paper says so.
(c) Otherwise: undecided, as D5 left it.

**What the data can tell.** The errors to expect follow from the one on file and from the development subset, which has 70 cut-ins ahead of the SDC in
`by_place` against 401. The standard error of the log odds ratio is 0.087 on file; with the habit and the speeds held it should be near 0.088, that of
their change near 0.024 (0.020 for the habit alone). Case (a) then comes out if they lower the log by less than 0.11 (a factor above 0.90), case (b)
nearly always if by more. If the change is that of the development subset, −0.07 with an error of 0.06, the probabilities are about 0.7 and 0.3; were
the errors over stretches a tenth larger than over segments, 0.6 and 0.4. If a liking for the lanes that the SDC usually takes made all of the 1.33,
the habit would lower the log by about 0.19 (from the simulated cut-ins below), some nine times the error of this change, and (b) would come out. For
`own_ahead` the error should be near 0.11, and (a) comes out if its odds ratio is above about 1.25, at D5's 1.52 in more than nine of ten cases.

**On the development subset** (`results/dev/street_errors.json`): 9,327 segments with rows of H1 on 2,755 stretches, each sharing its own with 11
others. The errors over stretches of 250 m are 0.92 to 1.04 times those over segments (H1 to H5: 0.97, 1.04, 0.97, 0.98, 1.00; D4's main comparison
0.99; `by_place` 0.98), and 0.92 to 1.08 times with squares of any of the four sizes. This says little about the confirmation part, where a segment
shares its stretch with 58.

Another trip passes the place of 95% of the rows of the SDC and of 93% of those of the vehicles beside it, 30 and 31 trips in the median. On its other
trips the SDC takes the lane in which it is now in 44% of the cases, that of a vehicle beside it in 22%. So the habit does tell the lane of the SDC:
from its lowest class to its highest, 17, 32, 48 and 83% of these rows are the SDC's, and their log odds rise by 0.67 [0.38, 0.97] per unit, where a
propensity known without error has 1.

`by_place`, completed cut-ins (70 ahead of the SDC, 66 ahead of those beside it, 279 elsewhere): 1.32 [0.88, 1.99] as on file, 1.31 with the two
indicators, with the habit 1.31, with the speeds 1.21, with both 1.23 [0.81, 1.86]; the changes in the log are 0.00, −0.08 and −0.07 (errors 0.05,
0.04, 0.06). Drivers do not enter the lanes that the SDC usually takes more often than others: the odds ratio per unit of the habit is 1.00 [0.83,
1.22], and 2.72 would be a liking in proportion to how often the SDC takes the lane. Attempts (128, 150, 492), in the same order: 1.39, 1.39, 1.36,
1.35 and 1.34 [0.99, 1.80]. `added`, from 25 and 33 cut-ins, as on file, with the habit, the speeds and both: 1.28, 1.31, 0.95 and 0.97 [0.50, 1.88];
attempts 1.40, 1.54, 1.41 and 1.56 [0.98, 2.48]. With the covariates of the registered total model `added` is 1.30 [0.67, 2.51], with those of the
direct one 0.83 [0.40, 1.73] (attempts 1.41 [0.92, 2.16] and 1.28 [0.82, 2.00]). Human followers ahead in the SDC's lane: 1.43 [0.84, 2.41], with the
habit 1.42 [0.84, 2.42], with both 1.46 [0.86, 2.46]. By the readings above the subset gives (c) for the excess and (c) for the lane.

Simulated cut-ins on these rows, on which the SDC has no effect but whose log odds rise one for one with the habit as other trips show it than those
of the covariate: `by_place` 1.40 without the habit and 1.12 with it, `added` 1.49 and 1.13. 33% and 30% of such a liking stay (a little less if the
habit comes from all trips and not from half of them), which is why case (a) asks for more where the habit matters.

**Results affected.** None on file. Confirmation part: one run of `scripts/s46_dev_cutin_checks.py` from the branch `confirm-d6` (that of D5 with the
files named above and this text) with `WOMD_SAMPLE=confirm WOMD_ALLOW_DEVIATION=D6`, writing `results/confirm/street_errors.D6.json`. `s65` prints and writes
nothing unless every estimate and error over segments equals the one on file (to 1e-6). A run that ends without its file has shown nothing and may be
repeated.

## V4

2026-12-24. The analysis of D6 on the validation split, run once from the main branch by `scripts/s46_dev_cutin_checks.py` with `WOMD_SAMPLE=validation
WOMD_ALLOW_DEVIATION=V4`, writing `results/validation/street_errors.V4.json`. The other trips are those of the validation split. It serves as a check of
direction and has no reading of its own.
