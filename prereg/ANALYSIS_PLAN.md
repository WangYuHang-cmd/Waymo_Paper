# Analysis plan: do human drivers bully the Waymo vehicle?

**Status: approved by the authors on 2026-12-14 (decisions in section 7, pre-freeze review in section 8); frozen
by the git tag `prereg-v1` on the commit that contains this text.** `womdcut/sample.py` refuses to read the
confirmation part before that tag exists, from code (`scripts/`, `womdcut/`) that differs from it, or from input
files that differ from `prereg/data_manifest.json`.

## 1. Question and terms

Do human drivers treat the Waymo data-collection vehicle (SDC) in ways that would count as bullying, and what does
it cost the SDC? WOMD does not label whether the SDC drove itself; every statement is about the vehicle as other
road users met it. Roles: C, the vehicle changing lanes (cutter); F, the vehicle behind it in the target lane
(follower). Behaviours B0-B5 are listed in `docs/BULLYING.md`.

## 2. Data and samples

- WOMD v1.3.1 `training_20s` (70,541 segments of 20 s), compact store with the exclusions of `docs/PARSE_LAYER.md`
  (misaligned scenarios dropped).
- Development subset: 15% of the shards (`womdcut.splits.dev_shards`, seed 20261208). All exploration of the
  behaviours B0-B5, all choices below, and the dry run of section 5 used only these shards (`results/dev/`).
- Confirmation part: the other 85% of the shards, read once with `WOMD_SAMPLE=confirm` (`results/confirm/`).
- `validation` (9.1 s windows): secondary replication, section 9.
- What was seen of the confirmation segments before the freeze, none of it a measure of H1-H5: (a) counts of
  detected cut-ins over all shards in `results/dev/first_look.json` (`s41`; for example 4,581 cut-ins in front of
  the SDC, 724 of them in the development shards), from which the confirmation count follows by subtraction;
  (b) the replication of the conference paper (`docs/REPLICATION.md`, `s30`, `s31`, `s33` part 1) on the 9.1 s
  windows of the `training` split, which are cut from the same 20 s segments: it compared the accepted gaps of cut-ins in front of
  the SDC and of human-driven vehicles, also by mining status; (c) row counts of the event and opportunity tables
  of all scenarios, built before the freeze.

## 3. What the development subset showed

| | Behaviour | Development result | In the confirmatory family |
|---|---|---|---|
| B0 | Tailgating the SDC | longer headways behind the SDC (`docs/TAILGATING.md`) | no |
| B1 | Cutting in front of the SDC more readily | odds ratio 2.36 over all rows; with fair detection (cutter within 60 m of the SDC), neither participant mined and within segment: 1.37 [1.09, 1.72] | H1 |
| B2 | Resisting the SDC's lane changes | +0.12 m/s² [-0.02, 0.29] relative to the before-trend over all events; clear only in mined pairs (+0.25 [0.05, 0.45]) | H5 |
| B3 | Cutting in and braking | signs differ by mining status | no (secondary) |
| B4 | The SDC paying for the cut-in | gives way more, brakes harder, drops back further; braking holds outside mined interactions | H2, H3, H4 |

Scripts `s42`-`s48`; results in `results/dev/`. Several checks of B1 (`s46`, `s47`) were written after its first
result and are labelled post hoc. The B1 values above use the corrected estimator and table of section 8; the
value in commit 282e0c2 (1.10) came from the biased estimator.

## 4. Units and measures

- **Events** (H2-H5): lane changes of `scripts/s43_dev_interactions.py` (valid, outside junctions, onset observed,
  the follower present at onset and the same at the crossing, bumper gap at onset in (0, 40] m, finite speeds).
  `response` = F's mean acceleration over [t_on, t_x] minus that over [t_on - D, t_on], D = t_x - t_on;
  `f_min_after` = F's lowest longitudinal acceleration over [t_x, t_x + 3 s] (`s44`); `open_3` = F's time headway
  to C at t_x + 3 s minus that at t_x, both with C as F's leader and F at 5 m/s or faster (`s48`). Each
  hypothesis uses the events on which its measure is defined.
- **Opportunities** (H1): rows of `womdcut/opportunity.py` for every 0.5 s instant, candidate cutter, side and
  target lane (eligibility from the past only), built without sampling (`scripts/s22_opportunity.py
  --keep-other 1.0`: the full risk set, every row weight 1) and reduced on loading to one row per opportunity
  (cutter, side, instant, follower) with one credit per lane change (`womdcut.opportunity.one_row_per_opportunity`);
  human cutters, lag gap > 0,
  cutter within 60 m of the SDC; outcome: onset of a lane change into the target lane within 0.5 s. The logistic
  fits of `s45`/`s46` use a fixed hash-chosen 25% of the human-follower rows without a cut-in (weight 4); rates and
  Mantel-Haenszel use every row.
- **Mining status**: both participants in `objects_of_interest` (pair), one, or neither; mining role: none,
  cutter only, follower only, both. Mined interactions are selected on their outcome. In the development rows
  with the cutter within 60 m, cut-ins per 1,000 rows were 49.7 (F = SDC) and 30.1 (F human) with both
  participants mined, against 2.2 and 1.4 with neither; mined cutters cut in about 4.0-4.2 times per 1,000 rows in
  front of either kind of follower (about three times the rate of unmined cutters in front of human followers,
  about twice in front of the SDC) and make up 20.8% of the SDC-follower rows but 8.7% of the human-follower
  rows. H1-H5 use **neither-mined** units.

## 5. Confirmatory family

| | Comparison | Estimator | Bullying reading | Equivalence bounds |
|---|---|---|---|---|
| H1 | cut-in onset per opportunity, F = SDC vs human, C human, neither mined | Mantel-Haenszel odds ratio within segment x lag-gap band (0-5, 5-10, 10-20, 20-40, >40 m) x cutter-speed band (<8, 8-15, >15 m/s) on the full risk set (no sampling weights); SE of the log odds ratio from 2,000 segment bootstrap draws | > 1 | 0.80-1.25 |
| H2 | `response`, F = SDC vs human, C human | OLS: group + B-splines (4 df) of gap and F's speed at onset + closing speed at onset + D; SE clustered by segment | < 0 | ±0.10 m/s² |
| H3 | `f_min_after`, F = SDC vs human, C human | as H2 | < 0 | ±0.10 m/s² |
| H4 | `open_3`, F = SDC vs human, C human | as H2 + B-spline of the headway at t_x | > 0 | ±0.10 s |
| H5 | `response` of human F, C = SDC vs human | as H2 | > 0 | ±0.10 m/s² |

Code: `scripts/s50_confirmatory.py`. Two-sided p-values (normal), Holm's step-down over H1-H5 at α = 0.05.
Equivalence by two one-sided tests at 0.05 (the 90% interval inside the bounds). Each hypothesis is reported as
"difference" (Holm-adjusted p < 0.05), "equivalent", or "inconclusive", with its direction, the estimate and the
95% interval, whatever the result. Development dry run with the frozen code (`results/dev/confirmatory.json`):
all five point the bullying way; H1 survives Holm on 15% of the data (odds ratio 1.37, Holm p = 0.037), H2-H5 do
not (H3: -0.18 m/s², p = 0.019, Holm p = 0.077).

**Power.** Standard errors on the confirmation part should be about 0.42 times those of the dry run. With
α = 0.01 (Holm's first step) and 80% power, the smallest detectable effects are: H1 odds ratio 1.18; H2 0.10
m/s²; H3 0.11 m/s²; H4 0.19 s; H5 0.26 m/s². The development estimates of H1 (1.37) and H3 (-0.18 m/s²) are above
theirs; those of H2 (-0.09 m/s²), H4 (0.09 s) and H5 (0.15 m/s²) are below, so a null result there would not show
their absence. Equivalence can be shown for H1-H3 (the expected 90% interval is narrower than the bounds); for H4
only with an estimate within about ±0.01 s, and for H5 not at all (its expected 90% interval, about ±0.13 m/s², is
wider than the bounds), so a null result for H4 or H5 will be "inconclusive".

## 6. Secondary analyses (all reported, labelled secondary, no correction)

- Computed by `s50` and reported next to the family: the other H1 options of section 7 (at most one participant
  mined, compared within the same mining role; the same rows pooled across roles, as a diagnostic of mining
  selection); H1 with cutters within 30 m of the SDC; rows with exactly one participant mined; all rows including
  mined pairs; H4 with the SDC's front moved back by 0.3 m (its box may reach up to 0.3 m beyond the real front).
- `s43`-`s48` on the confirmation part: all mining strata, regressions with mining as a covariate, the hazard
  models of `s45` (total and direct), the measurement checks of `s46` (distance gradient, follower identity,
  within-segment odds ratios), the gap bands of `s47`, headway recovery shares of `s48`, B3 (`c_min_after`).

## 7. Decisions of the authors (2026-12-14)

1. **H1 sample.** The draft offered two options: neither-mined rows only (selection-free), or rows with at most
   one participant mined (more power, some selection risk). The authors asked for the option that shows the
   bullying reading more clearly, chosen on the development subset and stated in the paper. The pre-freeze review
   (section 8) found that the draft's estimator was biased and that the pooled "at most one" option compared rows
   of different mining roles inside a stratum, which lets mining selection into the estimate. Rule fixed before
   the corrected values were computed: among the options that compare like with like, take the one with the
   larger z (log odds ratio / SE) in the bullying direction. Corrected development values (cutter within 60 m of
   the SDC, full risk set, 2,000 bootstrap draws):

   | Rows | Odds ratio | 95% interval | z | Cut-ins in informative strata (SDC / human F) |
   |---|---|---|---|---|
   | neither mined | 1.37 | 1.09-1.72 | 2.68 | 138 / 405 |
   | at most one mined, compared within mining role | 1.27 | 1.05-1.55 | 2.43 | 212 / 477 |
   | at most one mined, pooled across roles (diagnostic, not eligible) | 1.37 | 1.18-1.59 | 4.19 | 306 / 903 |

   H1 uses **neither mined**. The pooled option's higher z comes from comparing rows whose cutter is an object of
   interest (cut-in rate about three times that of unmined cutters in front of human followers, and
   over-represented in front of the SDC: 20.8% vs 8.7% of the rows) with unmined human-follower rows; compared
   within mining role, the one-mined rows give 1.06 [0.73, 1.54]. Rows with both participants mined stay out (41%
   of the cut-ins in front of the SDC in this population are mined pairs, 17% of those in front of human
   followers). Paper text: "The H1 sample was chosen on
   the development subset, before the confirmation part was read, as the option that showed the bullying reading
   most clearly (largest z) among the pre-listed options that compare units of the same mining status; the
   estimates of the other options are reported alongside."
2. **B3** stays secondary (not seen on the development subset). **B5** (intersections) is not in this family; if it
   is explored, it gets its own development analysis and plan, frozen with its own tag before it reads the
   confirmation part.
3. **Equivalence bounds** as in section 5: odds ratio 0.80-1.25, ±0.10 m/s², ±0.10 s.

## 8. Pre-freeze review (2026-12-14)

Three rounds of independent reviews of the code and this plan (three, three and two reviewers), each serious
finding checked by a separate reviewer who tried to refute it, before the tag. Defects found and fixed:

- **Mantel-Haenszel with sampling weights.** The opportunity table kept 25% of the human-follower rows without a
  cut-in, with weight 4; inside the Mantel-Haenszel ratio those weights bias the odds ratio toward values below 1
  in sparse strata. For the H1 rows the weighted value was 1.10 against 1.37 on the full risk set (-0.22 on the
  log scale, about four and a half standard errors of the confirmation run). Fixed: the table is rebuilt as the
  full risk set and the Mantel-Haenszel uses every row unweighted (`s46` refuses weighted input).
- **Mixed mining roles in a stratum.** See section 7. Fixed: options compare like with like; the pooled one is
  reported as a diagnostic only.
- **Order-dependent covariate and duplicate rows in the opportunity table.** `lane_end_ahead` (a covariate of the
  secondary logistic fits) came from a memo capped at nine successor links whose values depended on the order in
  which lanes were visited; it is now the longest successor chain within a 300 m budget, memoised on the lane and
  the remaining whole metres (order-independent; long chains may come out up to about 14 m short, which does not
  move the 100 m flag). The map can list one neighbour twice, which duplicated 6 of 2.4 million development rows.
  Fixed in `womdcut/opportunity.py` (tests added); tables rebuilt.
- **One opportunity in several rows, one lane change credited several times** (second and third reviews). Where
  the map splits the target lane into consecutive segments next to the cutter, each segment gave a row with the
  same cutter, side, instant and follower: 9% of the development rows, and 38 cut-ins counted twice. Where the
  corridors of two target lanes on one side both match a lane change (mostly at junctions), each of their
  followers was credited with it: about 40 extra credits, 4 of them once in each H1 group. Fixed: `s45.load` keeps
  one row per opportunity (covariates of the eligible row with the lowest target-lane id, outcomes pooled) and
  credits each lane change once (the follower at the crossing, else the nearest follower); the risk set is
  unchanged.
- **Freeze guard.** It now also refuses a tag without `prereg/data_manifest.json`; any change of that file or of
  the guard's own modules; input files that differ from the manifest, are missing, empty or left half-written;
  untracked or changed files under `scripts/`, `womdcut/` and top-level `*.py`; any program that is not a file of
  `scripts/` in the tag run as the main program without arguments (no `python -c`, `-i`, IPython); a deviation id
  that only partly matches a heading; and a deviation named when the code equals the tag. A deviation never
  excuses the guard or the inputs. The guard runs once per process; every result records the commit, arguments,
  manifest hash and library versions; a confirmation result is written once, and a deviation run writes to its own
  file.
- **Plan text.** The H4 sensitivity is now in the frozen code; the B2 interval, the subsets of H3/H4, the power
  numbers, the reach of the equivalence tests and the exposure of the confirmation segments (section 2) are
  stated correctly.

## 9. Validation split

Secondary replication of the confirmed hypotheses with the same code, once events and opportunity rows exist for
the 9.1 s windows and overlapping windows are de-duplicated; prepared and tested on its own, frozen with the tag
`prereg-v1-validation` before it is run. Criterion: same direction, and the confirmation estimate inside the
validation 95% interval.

## 10. Procedure

1. The authors review this plan; changes are made before the tag.
2. The event and opportunity tables of all scenarios are built before the freeze (events 2026-12-08, opportunity
   rows as the full risk set 2026-12-14); building them computes no comparison. Their hashes, the file list of the
   compact store and the library versions are written to `prereg/data_manifest.json`
   (`scripts/s49_data_manifest.py --write --force`, which refuses incomplete tables), and the manifest is committed
   with this plan, `scripts/`, `womdcut/` and `tests/`.
3. The development scripts are re-run from that commit; then the tag `prereg-v1` is set and pushed.
4. `python scripts/s49_data_manifest.py` (must pass), then `WOMD_SAMPLE=confirm python scripts/s50_confirmatory.py`,
   then `s43`-`s48` with the same setting, then `s49` again. The scripts check the tag, the code and the inputs
   themselves and refuse to overwrite a confirmation result.
5. Any change after the tag is entered in `prereg/DEVIATIONS.md`, run with `WOMD_ALLOW_DEVIATION=<id>` (results go
   to files named with the id), and reported together with the frozen result.
