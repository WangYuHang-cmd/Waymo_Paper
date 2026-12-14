# Analysis plan: do human drivers bully the Waymo vehicle?

**Status: DRAFT for the authors' review, not frozen.** The approved version is frozen by the git tag `prereg-v1`
on the commit that contains it. `womdcut/sample.py` refuses to read the confirmation part before that tag exists,
or from code (`scripts/`, `womdcut/`) that differs from it.

## 1. Question and terms

Do human drivers treat the Waymo data-collection vehicle (SDC) in ways that would count as bullying, and what does
it cost the SDC? WOMD does not label whether the SDC drove itself; every statement is about the vehicle as other
road users met it. Roles: C, the vehicle changing lanes (cutter); F, the vehicle behind it in the target lane
(follower). Behaviours B0-B5 are listed in `docs/BULLYING.md`.

## 2. Data and samples

- WOMD v1.3.1 `training_20s` (70,541 segments of 20 s), compact store with the exclusions of `docs/PARSE_LAYER.md`
  (misaligned scenarios dropped).
- Development subset: 15% of the shards (`womdcut.splits.dev_shards`, seed 20261208). All exploration, all choices
  below, and the dry run of section 5 used only these shards (`results/dev/`).
- Confirmation part: the other 85% of the shards, read once with `WOMD_SAMPLE=confirm` (`results/confirm/`).
- `validation` (9.1 s windows): secondary replication, section 8.

## 3. What the development subset showed

| | Behaviour | Development result | In the confirmatory family |
|---|---|---|---|
| B0 | Tailgating the SDC | longer headways behind the SDC (`docs/TAILGATING.md`) | no |
| B1 | Cutting in front of the SDC more readily | odds ratio 2.36 overall; the excess shrinks with fair detection (cutter within 60 m of the SDC), outside mined interactions and within segment: 1.10 [0.86, 1.40] | H1 |
| B2 | Resisting the SDC's lane changes | +0.12 m/s² [-0.02, 0.29] relative to the before-trend; mined pairs only | H5 |
| B3 | Cutting in and braking | signs differ by mining status | no (secondary) |
| B4 | The SDC paying for the cut-in | gives way more, brakes harder, drops back further; braking holds outside mined interactions | H2, H3, H4 |

Scripts `s42`-`s48`; results in `results/dev/`. Several checks of B1 (`s46`, `s47`) were written after its first
result and are labelled post hoc.

## 4. Units and measures

- **Events** (H2-H5): lane changes of `scripts/s43_dev_interactions.py` (valid, outside junctions, onset observed,
  the follower present at onset and the same at the crossing, bumper gap at onset in (0, 40] m, finite speeds).
  `response` = F's mean acceleration over [t_on, t_x] minus that over [t_on - D, t_on], D = t_x - t_on;
  `f_min_after` = F's lowest longitudinal acceleration over [t_x, t_x + 3 s] (`s44`); `open_3` = F's time headway
  to C at t_x + 3 s minus that at t_x (`s48`).
- **Opportunities** (H1): rows of `womdcut/opportunity.py` (every 0.5 s, candidate cutter, side; eligibility from
  the past only); human cutters, lag gap > 0, cutter within 60 m of the SDC; outcome: onset of a lane change into
  the target lane within 0.5 s.
- **Mining status**: both participants in `objects_of_interest` (pair), one, or neither. Mined interactions are
  selected on their outcome, so the confirmatory family uses **neither-mined** units only.

## 5. Confirmatory family

| | Comparison | Estimator | Bullying reading | Equivalence bounds |
|---|---|---|---|---|
| H1 | cut-in onset per opportunity, F = SDC vs human, C human | Mantel-Haenszel odds ratio within segment x lag-gap band (0-5, 5-10, 10-20, 20-40, >40 m) x cutter-speed band (<8, 8-15, >15 m/s), sampling weights; SE of the log odds ratio from 2,000 segment bootstrap draws | > 1 | 0.80-1.25 |
| H2 | `response`, F = SDC vs human, C human | OLS: group + B-splines (4 df) of gap and F's speed at onset + closing speed at onset + D; SE clustered by segment | < 0 | ±0.10 m/s² |
| H3 | `f_min_after`, same events | as H2 | < 0 | ±0.10 m/s² |
| H4 | `open_3`, same events | as H2 + B-spline of the headway at t_x | > 0 | ±0.10 s |
| H5 | `response` of human F, C = SDC vs human | as H2 | > 0 | ±0.10 m/s² |

Code: `scripts/s50_confirmatory.py`. Two-sided p-values (normal), Holm's step-down over H1-H5 at α = 0.05.
Equivalence by two one-sided tests at 0.05 (the 90% interval inside the bounds). Each hypothesis is reported as
"difference" (Holm-adjusted p < 0.05), "equivalent", or "inconclusive", with its direction, the estimate and the
95% interval, whatever the result. Development dry run: `results/dev/confirmatory.json` (all five point the
bullying way; none survives Holm on 15% of the data).

**Power.** Standard errors on the confirmation part should be about 0.42 times those of the dry run. With
α = 0.01 (Holm's first step) and 80% power, the smallest detectable effects are: H1 odds ratio 1.19; H2 0.11 m/s²;
H3 0.11 m/s²; H4 0.19 s; H5 0.26 m/s². The development estimates of H1 (1.10), H4 (0.09 s) and H5 (0.15 m/s²) are
below these, so a null result there would not show their absence; equivalence tests say whether it does.

## 6. Secondary analyses (all reported, labelled secondary, no correction)

- `s43`-`s48` on the confirmation part: all mining strata, regressions with mining as a covariate, the hazard
  models of `s45` (total and direct), the measurement checks of `s46` (distance gradient, follower identity), the
  gap bands of `s47`, headway recovery shares of `s48`, B3 (`c_min_after`).
- Sensitivity of H1: cutters within 30 m; strata "neither or one".
- Sensitivity of H4: the SDC's box extends 0.30-0.46 m behind the real car and up to 0.3 m ahead; headways
  recomputed with the SDC's front moved back by 0.3 m.

## 7. Open questions for the authors (to settle before freezing)

1. H1 sample: neither-mined only (selection-free, detects an odds ratio of about 1.19 or more) or neither or one
   (more power, some selection risk).
2. Whether B3 and B5 (intersections, not yet explored) join the family; adding hypotheses lowers the power of all.
3. Equivalence bounds (the ones above follow the original plan: 0.80-1.25 for rates, measurement floors otherwise).

## 8. Validation split

Secondary replication of the confirmed hypotheses with the same code, once events and opportunity rows exist for
the 9.1 s windows and overlapping windows are de-duplicated; prepared and tested on its own, frozen with the tag
`prereg-v1-validation` before it is run. Criterion: same direction, and the confirmation estimate inside the
validation 95% interval.

## 9. Procedure

1. The authors review this plan; changes are made before the tag.
2. Tag `prereg-v1` and push the tag.
3. `WOMD_SAMPLE=confirm python scripts/s50_confirmatory.py`, then `s43`-`s48` with the same setting.
4. The event and opportunity tables of all scenarios were built before the freeze (2026-12-13); building them
   computes no comparison.
5. Any change after the tag is entered in `prereg/DEVIATIONS.md`, run with `WOMD_ALLOW_DEVIATION=<id>`, and reported
   together with the frozen result.
