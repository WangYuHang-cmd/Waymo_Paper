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
