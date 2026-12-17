# Confirmation run of the frozen analysis plan (`prereg-v1`)

The plan is `prereg/ANALYSIS_PLAN.md`, frozen by the git tag `prereg-v1` (commit f4ac520) on 2026-12-14. The
confirmation part is the 85% of the `training_20s` shards that no exploration used. Results are in
`results/confirm/` (aggregates only).

## Run record

| Step | When | Code | Memory cap / peak | Result file |
|---|---|---|---|---|
| input check (`s49`) | 2026-12-14 18:48 | frozen | | passed |
| `s50` confirmatory family H1-H5 | 18:48-19:39 | frozen | none / not recorded | `confirmatory.json` |
| `s43` | 19:39-19:40 | frozen | none | `interactions.json` |
| `s44` | 19:40-19:56 | frozen | none | `response_dynamics.json` |
| `s45` | 19:56-20:04 | frozen | none / ~22 GB | none: killed by the kernel's out-of-memory killer |
| `s48` | 21:16-21:48 | frozen | 3 GB / 0.7 GB | `headway_recovery.json` |
| `s47` | 2026-12-15 00:00-00:01 | deviation D1 | 10 GB / 0.8 GB | `cutin_by_gap.D1.json` |
| `s46` | 00:01-00:06 | deviation D1 | 10 GB / 4.5 GB | `cutin_checks.D1.json` |
| `s45` | 00:06-00:15 | deviation D1 | 10 GB / 4.5 GB | `cutin_hazard.D1.json` |
| input check (`s49`) | 00:16 | | | passed |
| input check (`s49`) | 2026-12-17 08:36 | | | passed |
| `s50` with the post hoc block | 08:36-09:18 | deviation D2 | 10 GB / 8.2 GB | `confirmatory.D2.json` |
| input check (`s49`) | 09:18 | | | passed |

Every result file records its commit, arguments, deviation, manifest hash and library versions. The `s50`
results were first read after D1 had been validated and committed (e77c250). The other results were read after all
runs had finished. Deviation D1 (`prereg/DEVIATIONS.md`) changes memory use only. On the development subset
it reproduces the frozen results exactly. After the killed run, the runs were coordinated with the
higher-priority project sharing the machine: one job at a time, a hard memory cap, and a stop if available memory
fell below 6 GB.

## Confirmatory family (Holm over H1-H5, α = 0.05)

| | Comparison | Estimate | 95% interval | p | Holm p | Decision | Bullying direction |
|---|---|---|---|---|---|---|---|
| H1 | cut-in onset per opportunity, F = SDC vs human; human cutters within 60 m of the SDC, neither participant mined, within segment (Mantel-Haenszel) | odds ratio 1.67 | 1.52-1.83 | 7e-27 | 3e-26 | difference | yes |
| H2 | F's acceleration change while a human cuts in (`response`), SDC vs human F | -0.106 m/s² | -0.162 to -0.050 | 0.0002 | 0.0007 | difference | yes |
| H3 | F's hardest braking in the 3 s after the crossing (`f_min_after`) | -0.090 m/s² | -0.149 to -0.032 | 0.003 | 0.005 | difference | yes |
| H4 | headway F opens on the cutter in the 3 s after the crossing (`open_3`) | +0.137 s | 0.073 to 0.201 | 3e-5 | 0.0001 | difference | yes |
| H5 | human F's `response` when the SDC cuts in vs a human | +0.149 m/s² | 0.036 to 0.262 | 0.010 | 0.010 | difference | yes |

Sample sizes: H1 841 cut-ins in front of the SDC and 2,231 in front of human followers in informative strata
(25,558 segments); H2 498 / 2,935 events; H3 545 / 3,244; H4 187 / 721; H5 128 / 2,935.

Size. H1 is large. H2 and H3 are about 0.1 m/s², the size the plan set as its equivalence bound (the measurement
floor). They are clearly different from zero but small. H4 and H5 lie between.

Against the development dry run: H1 1.37 → 1.67 (the difference is within sampling error, z ≈ 1.6), H2 -0.09 →
-0.11, H3 -0.18 → -0.09, H4 +0.09 → +0.14 s, H5 +0.15 → +0.15 m/s².

## Secondary results (labelled secondary, no correction)

- **H1 variants** (`s50`): at most one participant mined, compared within mining role, 1.58 [1.46, 1.71]; the same
  rows pooled across roles 1.57 [1.47, 1.67]; cutters within 30 m of the SDC 1.68 [1.48, 1.91]; exactly one
  participant mined 1.37 [1.17, 1.60]; all rows including mined pairs 1.93 [1.83, 2.03] (inflated by mining).
- **H4 with the SDC's front moved back by 0.3 m**: +0.129 s (SE 0.033). The box offset does not explain H4.
- **Cut-in hazard models** (`s45`, logistic, thinned rows, clustered by segment). All rows: 2.22 [2.14, 2.32].
  Without mined pairs: 1.70. Neither mined: 1.66 [1.54, 1.77]. Adding F's closing speed and acceleration
  (direct): 1.69 [1.58, 1.82], so the association does not run through the follower's motion. Mined pairs hold
  37% of the cut-ins in front of the SDC and 16% of those in front of human followers.
- **Measurement and selection checks** (`s46`).
  - Detection: among human-follower rows, the cut-in rate falls with the cutter's distance from the SDC (odds
    ratio 0.55 at 30-60 m and 0.17 at 60-100 m against 0-30 m). Restricting to within 60 m of the SDC is
    therefore needed.
  - Within segment: all rows 2.11; within 60 m 1.93; neither mined 1.81; both restrictions 1.67 (= H1).
  - The follower at the crossing is still F in 81% of the cut-ins in front of the SDC and 56% of those in front
    of human followers.
- **By lag gap** (`s47`, within 60 m, neither mined, within segment): 0-5 m 2.33 [1.79, 3.06]; 5-10 m 1.76;
  10-20 m 1.50; 20-40 m 1.64; >40 m 1.66. Every interval excludes 1, and the excess is largest for the shortest
  gaps.
- **Responses** (`s44`).
  - B4, the SDC as follower, neither mined: `response` -0.12 [-0.18, -0.06]; `f_min_after` -0.12 [-0.18, -0.05].
  - B2, human followers when the SDC cuts in: +0.06 [0.01, 0.12] over all events, +0.11 [0.00, 0.23] neither
    mined.
  - B3, cutters braking after cutting in (`c_min_after`): +0.02 [-0.04, 0.07] over all events. The sign differs
    by mining status: mined pairs +0.24, one mined -0.17, neither mined -0.14 [-0.26, -0.02]. This is not a
    consistent finding.
- **Headway after the crossing** (`s48`, all events). In the 3 s after the crossing the SDC opens 0.58 s of
  headway and human followers 0.27 s (difference +0.31 [0.28, 0.35]; adjusted +0.24). Of the headway lost to the
  cut-in, the SDC regains 43% within 3 s and 66% within 5 s; human followers regain 20% and 36%.

## What the results support

Human drivers start cut-ins in front of the Waymo data-collection vehicle about 1.7 times as readily per
opportunity as in front of human-driven followers. This holds at equal offered gaps and speeds, within the same
segment, with fair detection and outside mined interactions. The excess is largest at the shortest gaps.

When cut in on, the SDC gives way a little more, brakes a little harder and drops back further than human
followers. Human followers give way less when the SDC is the one changing lanes.

Together this is the pattern the bullying reading predicts. It is a set of conditional associations, not causal
effects. WOMD does not label whether the SDC drove itself, so statements concern the vehicle as other road users
met it. Remaining threats: unmeasured differences in where and when the SDC drives (partly removed by
within-segment comparison), selection by Waymo's mining (removed for H1-H5 by using neither-mined units), and
asymmetric measurement around the SDC (addressed by the 60 m restriction and the box-offset check).

## Segments that share instants (deviation D2, post hoc)

Found on 2026-12-17 while preparing the validation replication. WOMD's 20 s segments are cut from longer drives,
and some segments of one drive overlap in time. At the shared steps the SDC's pose is bit-identical, but the object
ids, boxes and maps differ. In `training_20s`, 4,992 of 70,541 segments share at least 2 s with another segment
(2,620 pairs; median overlap 158 steps; `results/validation/structure_check.json`). 672 of the pairs join a
development segment to a confirmation segment. A
lane change in the shared time is measured twice, overlapping segments are not independent clusters, and a little
of what the development subset showed reappears in the confirmation part. The plan did not foresee this.

`s50` was run once more on the confirmation part with deviation D2 (`prereg/DEVIATIONS.md`) from a clean checkout
of commit 50cf1fa. Its family H1-H5 and its secondary results equal the frozen ones exactly. The post hoc block
repeats the family two ways:
- with every interval clustered by drive instead of by segment (57,955 drives for 59,795 segments);
- on the 57,315 independent segments only. These segments share no instant with a development segment or with
  each other.

| | Frozen | Clustered by drive | Independent segments |
|---|---|---|---|
| H1 odds ratio | 1.67 [1.52, 1.83] | 1.67 [1.52, 1.83] | 1.68 [1.53, 1.85] (789 / 2,092 cut-ins) |
| H2 m/s² | -0.106 [-0.162, -0.050] | -0.106 [-0.163, -0.049] | -0.090 [-0.148, -0.032] |
| H3 m/s² | -0.090 [-0.149, -0.032] | -0.090 [-0.150, -0.031] | -0.089 [-0.150, -0.029] |
| H4 s | +0.137 [0.073, 0.201] | +0.137 [0.073, 0.201] | +0.128 [0.061, 0.195] |
| H5 m/s² | +0.149 [0.036, 0.262] | +0.149 [0.036, 0.263] | +0.135 [0.019, 0.251] |

All 15 decisions are "difference" after Holm, in the bullying direction (largest Holm p: 0.022, H5 on the
independent segments). Overlapping segments therefore do not explain the confirmed results. On the development
subset the block moves the estimates the same way, with wider intervals (H1 1.37 clustered by drive, 1.31 on
independent segments).

The replication on the `validation` split (plan section 9, `prereg/VALIDATION_PLAN.md`, tag
`prereg-v1-validation`) is recorded in `docs/VALIDATION.md`: each of H1-H5 met its criterion (same direction, and
the confirmation estimate inside the validation 95% interval).
