# Replication of H1-H5 on the validation split (`prereg-v1-validation`)

This is the secondary replication of the hypotheses H1-H5 about the Waymo data-collection vehicle (SDC), confirmed in
`docs/CONFIRMATION.md`, on WOMD's `validation` split, as section 9 of `prereg/ANALYSIS_PLAN.md` requires. The plan
is `prereg/VALIDATION_PLAN.md`, frozen by the git tag `prereg-v1-validation` (commit 97bf355). The run was made
once, on 2026-12-17, from that commit and without deviation, on pseudo-segments stitched from the split's 9.1 s
windows. Results are in `results/validation/` (aggregates only).

## Run record

The scripts ran on 2026-12-17 from the tag commit, one after another, with `WOMD_SAMPLE=validation` and without
arguments (the input check with `--sample validation`). Times are UTC; each cap is the job's `MemoryMax`.

| Step | When | Code | Run time | Memory cap / peak | Result file |
|---|---|---|---|---|---|
| input check (`s49`) | 2026-12-17 14:19 | frozen | | | passed |
| `s50` confirmatory family H1-H5 | 14:19-14:25 | frozen | 349 s | 5 GB / 2.2 GB | `confirmatory.json` |
| `s51` criterion of plan section 9 | 14:25 | frozen | 2 s | 3 GB / 0.24 GB | `criterion.json` |
| `s43` | after `s51` | frozen | 10 s | 3 GB / 0.32 GB | `interactions.json` |
| `s44` | | frozen | 124 s | 3 GB / 0.48 GB | `response_dynamics.json` |
| `s45` | | frozen | 46 s | 3 GB / 1.36 GB | `cutin_hazard.json` |
| `s46` | | frozen | 28 s | 3 GB / 1.49 GB | `cutin_checks.json` |
| `s47` | | frozen | 10 s | 3 GB / 0.71 GB | `cutin_by_gap.json` |
| `s48` | | frozen | 236 s | 3 GB / 0.67 GB | `headway_recovery.json` |
| input check (`s49`) | 14:33 | frozen | | | passed |

Every step exited with status 0, and the inputs matched `prereg/data_manifest_validation.json` before and after.
Every result file of the run records the commit (97bf355, without local changes), empty arguments, no deviation,
the tag, the manifest hashes and the library versions. No deviation `V<k>` was needed.

Preparation (2026-12-17). The link table, the stitched store `validation_seg` and its event and opportunity tables
were built from a clean checkout of e997ced (`stitch_report.json`). The 44,097 windows formed 15,029 candidate
groups (14,138 complete triples, 716 pairs (0, 44), 76 pairs (0, 50) and 99 single windows). The rescue rule merged
16 pairs of groups, and the only groups left out were 413 (1,214 windows) whose mining status is unknown. This
leaves 14,600 pseudo-segments from 42,883 windows: 13,756 triples of 185 steps, 697 pairs (0, 44) of 135 steps, 74
pairs (0, 50) of 141 steps and 73 single middle windows of 91 steps. All 1,463,572 joins of tracks across window
boundaries were made by object id, none by position; no track in an overlap was left unjoined, and the stitcher
refused no group. 943 pseudo-segments share instants with another (14,113 drives). The checks ran from 9ca2f9d,
whose `scripts/` and `womdcut/` are identical to those of e997ced. Windows cut from 571 development segments, and
real `training` windows of 26 development segments, were stitched and paired with every track, lane change and
opportunity row of their reference segments (`stitch_check.json`). The link table recomputed from the windows
(44,097 rows) equalled the pinned one, and 200 pseudo-segments re-stitched from their windows equalled the stored
ones (`pretag_check.json`). No SDC-position fingerprint of the validation split occurs in `training_20s` or in the
downloaded `training` windows (`structure_check.json`). Commit 97bf355 (plan, manifest and these reports) was
tagged `prereg-v1-validation` and pushed before the run.

## Criterion of plan section 9

A hypothesis is replicated when (a) the validation estimate has the sign of the confirmation estimate, and (b) the
confirmation estimate (`results/confirm/confirmatory.json`) lies inside the validation 95% interval. That interval
is the estimate ± 1.96 SE on the scale of the test; for H1 it uses the log odds ratio and its segment-bootstrap SE.
Each hypothesis is judged on its own (`criterion.json`, computed by `s51` from the frozen `s50` result).

| | Comparison | Confirmation [95% interval] | Validation [95% interval] | Validation events, SDC / human | Same direction | Confirmation inside validation interval | Replicated |
|---|---|---|---|---|---|---|---|
| H1 | cut-in onset per opportunity, follower F = SDC vs human, odds ratio | 1.67 [1.52, 1.83] | 1.74 [1.44, 2.11] | 196 / 494 | yes | yes | yes |
| H2 | F's acceleration change while a human cuts in (`response`), m/s² | -0.106 [-0.162, -0.050] | -0.161 [-0.294, -0.027] | 121 / 648 | yes | yes | yes |
| H3 | F's hardest braking in the 3 s after the crossing (`f_min_after`), m/s² | -0.090 [-0.149, -0.032] | -0.095 [-0.206, 0.016] | 133 / 740 | yes | yes | yes |
| H4 | headway F opens on the cutter in the 3 s after the crossing (`open_3`), s | +0.137 [0.073, 0.201] | +0.125 [0.024, 0.227] | 43 / 147 | yes | yes | yes |
| H5 | human F's `response` when the SDC cuts in vs a human, m/s² | +0.149 [0.036, 0.262] | +0.140 [-0.088, 0.368] | 36 / 648 | yes | yes | yes |

For H1 the counts are cut-ins in informative strata (5,921 pseudo-segments).

All five hypotheses meet the criterion, each on its own: every validation estimate has the confirmed sign, and
every confirmation estimate lies inside its validation interval.

## Holm decisions on the validation split (reported alongside, not the criterion)

This is the frozen decision rule of `s50` applied to the validation split alone (Holm over H1-H5, α = 0.05;
`confirmatory.json`). "Inconclusive" means neither a difference nor equivalence.

| | p | Holm p | Decision | Bullying direction |
|---|---|---|---|---|
| H1 | 1e-8 | 7e-8 | difference | yes |
| H2 | 0.018 | 0.061 | inconclusive | yes |
| H3 | 0.095 | 0.189 | inconclusive | yes |
| H4 | 0.015 | 0.061 | inconclusive | yes |
| H5 | 0.228 | 0.228 | inconclusive | yes |

The plan expected standard errors about 2.1 times the confirmation ones (`prereg/VALIDATION_PLAN.md`, section 1);
they are 1.6 (H4) to 2.4 (H2) times as large, so at this precision the differences of H2-H5, of the order of
0.1 m/s² or 0.1 s, do not pass Holm's correction (H3 and H5 have p above 0.05 even without it), while H1 does.

## Secondary results (labelled secondary, no correction)

Each pair of numbers is confirmation → validation. The confirmation numbers come from `results/confirm/` (with the
`D1` files for `s45`-`s47` and `confirmatory.D2.json` for the D2 block) and equal those of `docs/CONFIRMATION.md`,
which does not report two of them: the 4,232 segments that share instants and the stratum without the segment
centre (2.37).

- **H1 variants** (`s50`): at most one participant mined, compared within mining role, 1.58 [1.46, 1.71] → 1.66
  [1.40, 1.96]; the same rows pooled across roles 1.57 [1.47, 1.67] → 1.69 [1.48, 1.92]; cutters within 30 m of the
  SDC 1.68 [1.48, 1.91] → 1.93 [1.48, 2.52]; exactly one participant mined 1.37 [1.17, 1.60] → 1.44 [1.01, 2.05];
  all rows including mined pairs 1.93 [1.83, 2.03] → 2.12 [1.91, 2.35] (inflated by mining).
- **H4 with the SDC's front moved back by 0.3 m**: +0.129 s (SE 0.033) → +0.121 s (SE 0.054), against +0.125 s for
  H4 itself. The box offset does not explain H4 on this split either.
- **Segments that share instants** (post hoc block of deviation D2 in `s50`; unlike the other secondary results,
  its decisions use Holm over H1-H5): 59,795 → 14,600 segments, of which 4,232 → 943 share instants with another;
  57,955 → 14,113 drives; 57,315 → 14,113 independent segments (one per drive in the validation split). The family
  with every interval clustered by drive, and on the independent segments only:

| | Clustered by drive | Independent segments |
|---|---|---|
| H1 odds ratio | 1.67 [1.52, 1.83] → 1.74 [1.44, 2.12] | 1.68 [1.53, 1.85] → 1.71 [1.40, 2.08] (789 / 2,092 → 182 / 462 cut-ins) |
| H2 m/s² | -0.106 [-0.163, -0.049] → -0.161 [-0.303, -0.018] | -0.090 [-0.148, -0.032] → -0.133 [-0.268, 0.003] |
| H3 m/s² | -0.090 [-0.150, -0.031] → -0.095 [-0.209, 0.019] | -0.089 [-0.150, -0.029] → -0.081 [-0.198, 0.036] |
| H4 s | +0.137 [0.073, 0.201] → +0.125 [0.023, 0.228] | +0.128 [0.061, 0.195] → +0.102 [0.002, 0.201] |
| H5 m/s² | +0.149 [0.036, 0.263] → +0.140 [-0.088, 0.368] | +0.135 [0.019, 0.251] → +0.138 [-0.097, 0.373] |

On the validation split H1 is a difference after Holm in both variants and H2-H5 are inconclusive, all ten in the
bullying direction (confirmation: all ten differences).

- **Cut-in hazard models** (`s45`, logistic, thinned rows, clustered by segment). All rows: 2.22 [2.14, 2.32] →
  2.36 [2.18, 2.56]. Without mined pairs: 1.70 → 1.73. Neither mined: 1.66 [1.54, 1.77] → 1.78 [1.55, 2.05]. Adding
  F's closing speed and acceleration (direct): 1.69 [1.58, 1.82] → 1.82 [1.59, 2.10], again close to the total.
  Mined pairs hold 37% → 41% of the cut-ins in front of the SDC and 16% → 18% of those in front of human followers.
  The stratum without the segment centre (instants 8.5-12.5 s left out), 2.37 → 2.49, comes with the note of plan
  section 4: on the 770 pseudo-segments that are (0, 44) pairs or single windows, that band falls in a different
  part of the mined window.
- **Measurement and selection checks** (`s46`).
  - Detection: among human-follower rows the cut-in rate falls with the cutter's distance from the SDC (odds ratio
    0.55 → 0.57 at 30-60 m and 0.17 → 0.19 at 60-100 m against 0-30 m), so the 60 m restriction is needed here too.
  - Within segment: all rows 2.11 → 2.31; within 60 m 1.93 → 2.12; neither mined 1.81 → 1.92; both restrictions
    1.67 → 1.74 (= H1).
  - The follower at the crossing is still F in 81% → 83% of the cut-ins in front of the SDC and 56% → 58% of those
    in front of human followers.
- **By lag gap** (`s47`, within 60 m, neither mined, within segment): 0-5 m 2.33 [1.79, 3.06] → 1.88 [1.07, 3.05];
  5-10 m 1.75 → 2.57; 10-20 m 1.50 → 1.70; 20-40 m 1.64 → 1.64; >40 m 1.66 → 1.08 [0.46, 2.39]. Four of the five
  validation intervals exclude 1 (not the one above 40 m). The highest point estimate is in the 5-10 m band, not at
  0-5 m; each band rests on 14 to 71 SDC cut-ins in informative strata, and the differences between the bands are not
  resolved (approximate Cochran's Q, post hoc: p = 0.43).
- **Responses** (`s44`).
  - B4, the SDC as follower, neither mined: `response` -0.12 [-0.18, -0.06] → -0.14 [-0.28, 0.01]; `f_min_after`
    -0.12 [-0.18, -0.05] → -0.11 [-0.23, 0.02].
  - B2, human followers when the SDC cuts in: +0.06 [0.01, 0.12] → +0.15 [0.02, 0.27] over all events, +0.11
    [0.00, 0.23] → +0.10 [-0.13, 0.34] neither mined.
  - B3, cutters braking after cutting in (`c_min_after`): +0.02 [-0.04, 0.07] → +0.12 [0.02, 0.21] over all events;
    mined pairs +0.24 → +0.30, one mined -0.17 → +0.02, neither mined -0.14 [-0.26, -0.02] → -0.04 [-0.25, 0.17].
    The sign still depends on mining status, and the neither-mined difference is not repeated. This is not a
    consistent finding.
- **Headway after the crossing** (`s48`, all events). In the 3 s after the crossing the SDC opens 0.58 → 0.65 s of
  headway and human followers 0.27 → 0.27 s (difference +0.31 [0.28, 0.35] → +0.38 [0.32, 0.45]; adjusted +0.24 →
  +0.30). Of the headway lost to the cut-in, the SDC regains 43% → 50% within 3 s and 66% → 74% within 5 s; human
  followers regain 20% → 20% and 36% → 39%.

## What the replication supports

Each of H1-H5 met the criterion of plan section 9. The validation estimates point the same way as the confirmed
ones (the bullying direction) and are close to them in size: H1 as registered 1.74 against 1.67 (between followers
recorded alike 1.04 [0.63, 1.72] against 1.33 [1.04, 1.69], see below), H3 -0.095 against -0.090 m/s²,
H4 +0.125 against +0.137 s, H5 +0.140 against +0.149 m/s²; H2 is larger (-0.161 against -0.106 m/s²). The
validation intervals are about twice as wide. The criterion tests agreement, not a difference from zero:
it fails when the estimate changes sign or lies more than 1.96 of its standard errors from the confirmed value. The
split thus agrees with the confirmation part for each hypothesis, but on its own it shows a difference after Holm's
correction only for H1, and the intervals of H3 and H5 include zero. Limits of the validation split: the
pseudo-segments are stitched from 9.1 s windows and last at most 18.4 s (about 19.8 s in the confirmation part);
413 groups (1,214 windows) were left out because their mining status is unknown; pseudo-segments of one drive
overlap (943 of 14,600 share instants), though clustering by drive or keeping one per drive leaves H1 at 1.74 and
1.71 and changes no sign; and H4 and H5 rest on 43 and 36 SDC events (187 and 128 in the confirmation run). As in
the confirmation part, these are conditional associations, not causal effects; WOMD does not label whether the SDC
drove itself, so they describe the vehicle as other road users met it.

## Further strata and event-time curves (deviation V1, post hoc)

The additions of D3 (`docs/CONFIRMATION.md`) on the validation split, run once on 2026-12-21
(`results/validation/cutin_checks.V1.json`, `headway_recovery.V1.json`); the earlier blocks are unchanged.

| Added strata | Confirmation part | Validation split | Cut-ins, validation (SDC / human) |
|---|---|---|---|
| distance of the cutter from the SDC | 1.80 [1.58, 2.04] | 2.29 [1.74, 3.01] | 146 / 146 |
| room ahead of the cutter in the target lane | 1.57 [1.40, 1.75] | 1.73 [1.36, 2.20] | 147 / 228 |
| headway of the cutter to its own leader | 1.52 [1.36, 1.70] | 1.75 [1.38, 2.23] | 146 / 220 |
| distance and room ahead | 1.59 [1.35, 1.87] | 2.16 [1.49, 3.11] | 91 / 67 |
| all three | 1.60 [1.27, 2.00] | 1.94 [1.12, 3.37] | 44 / 26 |

The SDC's mean acceleration after a cut-in again falls below that of human followers around the crossing (-0.33 m/s²
[-0.49, -0.17] at the crossing; 100 / 374 events) but returns to near zero difference by 2 s. For human followers of
the SDC there are 20 events, too few to confirm or exclude the dip seen in the confirmation part (+0.02 [-0.70, 0.79]
at 1 s).

## H1 between followers recorded alike (deviation V2, post hoc)

The comparison of deviation D4 on the validation split, run once on 2026-12-23: 1.04 [0.63, 1.72], too wide to tell; the mean with
the confirmation part is 1.27 [1.02, 1.58]. Against the human pairs near the SDC, H2 to H5 keep their signs. `docs/LIKE_FOR_LIKE.md`.

Deviation V3, the lane told from the SDC (`docs/LIKE_FOR_LIKE.md`): 1.24 [0.72, 2.12] for the SDC's lane, 1.00 [0.50, 1.98] for the SDC
beyond it if the lane counts as much there, 1.24 [0.83, 1.85] against the humans beside it; a check of direction only.
