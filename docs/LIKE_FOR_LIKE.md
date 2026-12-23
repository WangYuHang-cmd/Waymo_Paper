# Cut-ins in front of the SDC and of the human car beside it (deviations D4 and V2, post hoc)

H1 compares the Waymo data-collection vehicle (SDC) with every human follower whose cutter is within 60 m of it. These
followers are not observed alike: records end early away from the SDC, the human followers are elsewhere on the road,
and in junctions most "cut-ins" are a car ahead that takes another path. Section D4 of `prereg/DEVIATIONS.md` gives the
reasons, the design and the reading, all fixed before the runs below; how the design was arrived at is told there too.

**Main comparison.** At the same instant, outside junctions: the odds of a cut-in in front of the SDC against those in
front of a human car beside it in another lane (centres within 15 m along the road). Recorded cut-ins are weighted for
the records that end before a cut-in could be seen. Conditional logistic regression within the instant with H1's bands
of lag gap and cutter speed; standard errors clustered by segment.

**Runs.** `s46` and `s48`, once on the confirmation part (branch `confirm-d4`, `WOMD_ALLOW_DEVIATION=D4`) and once on the validation
split (`main`, `V2`), after the code, the text of D4 and the hashes of the new tables (`prereg/attempt_tables.json`) had been pushed.
Results: `results/confirm/{cutin_checks,headway_recovery}.D4.json`, `results/validation/{cutin_checks,headway_recovery}.V2.json`. The
tables below are written by `qc/d4_report.py`. Brackets: 95% intervals; in parentheses the cut-ins (attempts) in front of the SDC / in
front of humans that inform the estimate.

**Reading, fixed in advance.** (a) p < 0.05: more (less) frequent, by the factor estimated; (b) otherwise, 90% interval
inside 0.80 to 1.25: no difference that matters; (c) otherwise: these data do not tell. The registered H1 counts as
evidence that drivers cut in more often in front of the SDC only in case (a) with a factor above 1.

## What came out

**Confirmation part: case (a).** The odds ratio is 1.33 [1.04, 1.69] (p = 0.023, 90% interval [1.08, 1.62]), from 154 cut-ins in
front of the SDC and 159 in front of a human car beside it. Cut-ins are more frequent in front of the SDC, and the size of the effect
is this factor, not H1's 1.67. The registered H1 was reproduced as required (log odds ratio 0.5110416199437591, 841 and 2,231 cut-ins).

**Validation split.** 1.04 [0.63, 1.72] (38 and 44 cut-ins): alone it would be case (c). The mean of the two samples, which has no
reading of its own, is 1.27 [1.02, 1.58].

**The control is above 1 as well.** Among human followers 15 to 40 m ahead of the SDC, those in its lane had more cut-ins in front of
them than those in other lanes: 1.74 [1.27, 2.39] on the confirmation part, 1.16 [0.59, 2.26] on the validation split. The SDC is not
a follower there. By the rule of D4 part of the main estimate may therefore belong to the lane in which the SDC drives. How much is
open:
- The main estimate divided by the control is 0.76 [0.51, 1.13] (the two taken as independent; added after the control was known):
  if the lane adds as much in front of the SDC, nothing is left for the SDC itself.
- That may go too far, but not for the reason first given here. Any vehicle is more likely to be found in a lane that many drivers
  enter, so the control could lie above 1 around ordinary vehicles too. Measured on the development subset, with every human-driven
  vehicle in the place of the SDC, it is 1.10 [0.89, 1.36], for attempts 1.00 [0.85, 1.18] (`results/dev/lane_yardstick.json`, without
  weights). This is too little to explain 1.74. What remains open is whether the lane adds as much at the SDC as 15 to 40 m ahead of it,
  and whether the SDC itself brings the difference about farther ahead.
- Within the SDC's lane the comparisons point both ways. Human followers within 15 m of the SDC had nearly its odds, 1.28 [0.85, 1.94]
  against 1.33 [1.13, 1.58], both relative to the humans beside it (`by_place`). H1 as registered is still 1.56 [1.29, 1.89] within the
  same target lane, but with followers at any distance along the lane and without weights for lost records.

**These data do not settle whether drivers prefer the space in front of the SDC to that in front of a human driver in the same lane.**

**From H1 to the main comparison** (outside junctions, H1's estimator): 2.20 for every human follower, 1.72 without the cutters that
would soon be far from the SDC, 1.71 for the followers that drive with the SDC, 1.45 for those beside it, 1.35 with the weights;
1.33 when compared at the same instant. With junctions the main design gives 1.02 [0.84, 1.23].

**Companions outside junctions** run from 1.15 [0.86, 1.55] (the same cutter, with the SDC on one side) to 1.52 [1.27, 1.82] (human
followers within 30 m). Attempts, completed or not: 1.30 [1.08, 1.58]. Of the attempts whose end is on record, 78% were completed in
front of the SDC and 73% in front of humans (odds ratio 1.23 [1.06, 1.43], all human followers).

**H2 to H5 near the SDC.** Against only those human pairs whose follower is near the SDC, every estimate of both samples keeps the sign of
the registered one, and no interval of the estimates within 15 m leaves out the registered estimate, so by the rule of D4 the registered
results stand as they were reported. Confirmation part, within 15 m: H2 -0.148 [-0.226, -0.070] m/s², H3 -0.175 [-0.260, -0.090] m/s²,
H4 +0.147 [+0.050, +0.244] s; H5 +0.098 [-0.027, +0.222] m/s², which holds zero, as it does within 30 m (+0.115 [-0.002, +0.231]). H3 is
larger near the SDC: within 30 m its interval, -0.170 [-0.235, -0.104], leaves out the registered -0.090.

## Confirmation part (D4)

#### Outside junctions

Human followers compared with the SDC; every cut-in weighted for the records that end early.

| Human followers | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| **humans beside it, in another lane, within 15 m** | 1.33 [1.04, 1.69] (154 / 159) | 1.46 [1.13, 1.90] (154 / 159) | 1.35 [1.06, 1.72] (200 / 163) |
| within 10 m | 1.19 [0.89, 1.58] (107 / 110) | 1.28 [0.94, 1.73] (107 / 110) | 1.25 [0.96, 1.65] (165 / 113) |
| within 20 m | 1.46 [1.18, 1.80] (195 / 195) | 1.56 [1.23, 1.97] (195 / 195) | 1.46 [1.18, 1.82] (242 / 203) |
| within 30 m | 1.52 [1.27, 1.82] (259 / 279) | 1.53 [1.26, 1.86] (259 / 279) | 1.50 [1.24, 1.82] (290 / 277) |
| within 15 m, no cutters from the SDC's lane | 1.17 [0.87, 1.56] (100 / 109) | 1.27 [0.93, 1.74] (100 / 109) | 1.12 [0.83, 1.50] (112 / 111) |
| the same cutter, human on its other side | 1.15 [0.86, 1.55] (102 / 83) | 1.26 [0.92, 1.74] (102 / 83) | 1.15 [0.86, 1.56] (102 / 83) |
| all humans driving with the SDC | 1.44 [1.26, 1.65] (401 / 720) | 1.42 [1.24, 1.63] (401 / 720) | 1.61 [1.39, 1.87] (426 / 711) |
| all human followers | 1.47 [1.29, 1.67] (436 / 828) | 1.47 [1.29, 1.68] (436 / 828) | 1.58 [1.39, 1.81] (470 / 855) |

| Outcome, humans beside it within 15 m | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| cut-ins | 1.33 [1.04, 1.69] (154 / 159) | 1.46 [1.13, 1.90] (154 / 159) | 1.35 [1.06, 1.72] (200 / 163) |
| cut-ins, no weights | 1.42 [1.12, 1.81] (154 / 159) | 1.57 [1.21, 2.04] (154 / 159) | 1.45 [1.14, 1.85] (200 / 163) |
| cut-ins, weights squared | 1.23 [0.97, 1.57] (154 / 159) | 1.36 [1.05, 1.76] (154 / 159) | 1.25 [0.99, 1.60] (200 / 163) |
| attempts | 1.30 [1.08, 1.58] (256 / 297) | 1.37 [1.11, 1.68] (256 / 297) | 1.27 [1.06, 1.52] (321 / 333) |
| attempts 0.3 m or more over the line | 1.45 [1.18, 1.77] (231 / 246) | 1.52 [1.22, 1.90] (231 / 246) | 1.47 [1.21, 1.78] (291 / 264) |

Control without the SDC (humans 15 to 40 m ahead of it, those in its lane against those in other lanes): 1.74 [1.27, 2.39] (101 / 75) 

| Follower, against humans beside the SDC | Cut-ins | Attempts |
|---|---|---|
| human beside sdc | 1 | 1 |
| sdc | 1.33 [1.13, 1.58] | 1.23 [1.08, 1.40] |
| in the sdcs lane within 15 m | 1.28 [0.85, 1.94] | 1.32 [1.00, 1.76] |
| behind more than 45 m | 0.88 [0.75, 1.03] | 0.72 [0.64, 0.81] |
| behind 30 45 m | 0.81 [0.69, 0.97] | 0.62 [0.54, 0.70] |
| behind 15 30 m | 0.75 [0.62, 0.90] | 0.66 [0.58, 0.76] |
| ahead 15 30 m | 1.08 [0.90, 1.30] | 1.14 [1.00, 1.31] |
| ahead 30 45 m | 1.01 [0.80, 1.27] | 1.01 [0.85, 1.20] |
| ahead more than 45 m | 0.83 [0.44, 1.54] | 1.09 [0.71, 1.68] |

#### All rows

Human followers compared with the SDC; every cut-in weighted for the records that end early.

| Human followers | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| **humans beside it, in another lane, within 15 m** | 1.02 [0.84, 1.23] (225 / 310) | 1.19 [0.96, 1.46] (225 / 310) | 1.11 [0.93, 1.33] (306 / 302) |
| within 10 m | 0.91 [0.73, 1.13] (158 / 222) | 1.04 [0.82, 1.33] (158 / 222) | 1.06 [0.87, 1.30] (255 / 212) |
| within 20 m | 1.14 [0.96, 1.35] (278 / 371) | 1.33 [1.11, 1.61] (278 / 371) | 1.20 [1.01, 1.42] (359 / 366) |
| within 30 m | 1.22 [1.05, 1.41] (364 / 490) | 1.41 [1.20, 1.65] (364 / 490) | 1.30 [1.12, 1.51] (433 / 475) |
| within 15 m, no cutters from the SDC's lane | 0.79 [0.62, 0.99] (141 / 228) | 0.97 [0.75, 1.24] (141 / 228) | 0.87 [0.69, 1.09] (176 / 219) |
| the same cutter, human on its other side | 1.29 [1.01, 1.65] (161 / 122) | 1.37 [1.06, 1.78] (161 / 122) | 1.28 [1.00, 1.63] (161 / 122) |
| all humans driving with the SDC | 1.25 [1.12, 1.41] (542 / 1,074) | 1.30 [1.16, 1.47] (542 / 1,074) | 1.48 [1.31, 1.66] (625 / 1,088) |
| all human followers | 1.23 [1.11, 1.36] (641 / 1,462) | 1.27 [1.14, 1.42] (641 / 1,462) | 1.34 [1.21, 1.48] (736 / 1,768) |

| Outcome, humans beside it within 15 m | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| cut-ins | 1.02 [0.84, 1.23] (225 / 310) | 1.19 [0.96, 1.46] (225 / 310) | 1.11 [0.93, 1.33] (306 / 302) |
| cut-ins, no weights | 1.10 [0.91, 1.33] (225 / 310) | 1.29 [1.05, 1.59] (225 / 310) | 1.20 [1.00, 1.43] (306 / 302) |
| cut-ins, weights squared | 0.94 [0.77, 1.14] (225 / 310) | 1.08 [0.88, 1.34] (225 / 310) | 1.02 [0.85, 1.23] (306 / 302) |
| attempts | 1.06 [0.92, 1.22] (418 / 569) | 1.12 [0.96, 1.31] (418 / 569) | 1.10 [0.96, 1.26] (519 / 609) |
| attempts 0.3 m or more over the line | 1.18 [1.02, 1.38] (369 / 460) | 1.27 [1.08, 1.50] (369 / 460) | 1.25 [1.07, 1.46] (452 / 471) |

Control without the SDC (humans 15 to 40 m ahead of it, those in its lane against those in other lanes): 1.64 [1.24, 2.17] (134 / 98) 

| Follower, against humans beside the SDC | Cut-ins | Attempts |
|---|---|---|
| human beside sdc | 1 | 1 |
| sdc | 1.05 [0.91, 1.21] | 1.11 [1.00, 1.24] |
| in the sdcs lane within 15 m | 1.00 [0.72, 1.40] | 1.11 [0.89, 1.39] |
| behind more than 45 m | 0.71 [0.62, 0.81] | 0.69 [0.62, 0.76] |
| behind 30 45 m | 0.67 [0.58, 0.78] | 0.60 [0.54, 0.67] |
| behind 15 30 m | 0.64 [0.55, 0.74] | 0.67 [0.60, 0.75] |
| ahead 15 30 m | 1.01 [0.86, 1.18] | 1.08 [0.97, 1.21] |
| ahead 30 45 m | 0.96 [0.78, 1.18] | 1.02 [0.88, 1.19] |
| ahead more than 45 m | 0.95 [0.55, 1.67] | 1.03 [0.69, 1.55] |

#### Steps from H1 to the followers beside the SDC (H1's estimator, no weights)

| Rows | all human followers | driving with the SDC | beside it, in another lane |
|---|---|---|---|
| rows of H1, all rows | 1.67 [1.52, 1.83] (841 / 2,231) | 1.56 [1.40, 1.74] (687 / 1,266) | 1.29 [1.08, 1.53] (346 / 334) |
| rows of H1, outside junctions | 2.20 [1.95, 2.49] (562 / 1,031) | 1.75 [1.53, 2.02] (469 / 801) | 1.54 [1.22, 1.93] (219 / 172) |
| near rows, all rows | 1.44 [1.30, 1.59] (736 / 1,768) | 1.56 [1.39, 1.75] (625 / 1,088) | 1.20 [1.00, 1.43] (306 / 302) |
| near rows, outside junctions | 1.72 [1.51, 1.97] (470 / 855) | 1.71 [1.48, 1.98] (426 / 711) | 1.45 [1.14, 1.85] (200 / 163) |

#### Records

| Share of the cutters still on record after | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---|---|---|---|---|---|
| sdc, near rows | 100% | 99% | 98% | 97% | 95% | 92% |
| human beside sdc, near rows | 99% | 98% | 96% | 94% | 89% | 83% |
| human with sdc, near rows | 99% | 98% | 97% | 95% | 93% | 90% |
| human other direction, near rows | 98% | 95% | 92% | 85% | 68% | 53% |

Cutter lost within 5 s: 16% (SDC) against 45% (human). H1 with the changes cut short by the end of a record counted as cut-ins: 1.58 [1.45, 1.73] (877 / 2,430).

#### Other checks of H1 as registered (all human followers)

| Change to H1 | Odds ratio (cut-ins or attempts, SDC / human) |
|---|---|
| same target lane | 1.56 [1.29, 1.89] (292 / 248) |
| same side of the move | 1.63 [1.47, 1.80] (752 / 1,321) |
| ten bands of the lag gap | 1.68 [1.52, 1.85] (784 / 1,674) |
| same target lane and ten bands | 1.48 [1.19, 1.85] (217 / 188) |
| human followers with a box 4 to 6 m long | 1.67 [1.52, 1.83] (836 / 2,115) |
| outside junctions | 2.20 [1.95, 2.48] (562 / 1,031) |
| in junctions | 1.03 [0.87, 1.22] (231 / 628) |
| attempts | 1.30 [1.22, 1.39] (1,467 / 4,931) |
| attempts 0.3 m or more over the line | 1.39 [1.29, 1.49] (1,278 / 4,026) |
| completed attempts | 1.72 [1.57, 1.90] (753 / 1,823) |
| attempts, bands of the distance | 1.41 [1.29, 1.54] (1,105 / 1,567) |
| 0.3 m or more, bands of the distance | 1.50 [1.36, 1.65] (956 / 1,283) |
| cutter within 60 m: H1's estimator | 1.67 [1.52, 1.83] (841 / 2,231) |
| cutter within 60 m: logistic model, segments with both kinds | 1.54 [1.44, 1.66] (938 / 6,055) |
| cutter within 60 m: logistic model, strata with both kinds | 1.63 [1.50, 1.77] (841 / 2,231) |
| cutter within 30 m: H1's estimator | 1.68 [1.48, 1.91] (481 / 903) |
| cutter within 30 m: logistic model, segments with both kinds | 1.41 [1.28, 1.55] (606 / 2,531) |
| cutter within 30 m: logistic model, strata with both kinds | 1.53 [1.35, 1.72] (481 / 903) |

Attempts completed, among those whose end is on record: 78% (SDC) and 73% (human), odds ratio 1.23 [1.06, 1.43].

#### H2 to H5 near the SDC and by completeness of the record

| Pairs of human-driven vehicles | H2 | H3 | H4 | H5 |
|---|---|---|---|---|
| all | -0.106 [-0.162, -0.050] (498 / 2,935) | -0.090 [-0.149, -0.032] (545 / 3,244) | +0.137 [+0.073, +0.201] (187 / 721) | +0.149 [+0.036, +0.262] (128 / 2,935) |
| within 15 m | -0.148 [-0.226, -0.070] (498 / 550) | -0.175 [-0.260, -0.090] (545 / 634) | +0.147 [+0.050, +0.244] (187 / 130) | +0.098 [-0.027, +0.222] (128 / 550) |
| within 30 m | -0.139 [-0.202, -0.076] (498 / 1,426) | -0.170 [-0.235, -0.104] (545 / 1,710) | +0.118 [+0.045, +0.191] (187 / 374) | +0.115 [-0.002, +0.231] (128 / 1,426) |
| within 45 m | -0.113 [-0.171, -0.056] (498 / 2,302) | -0.122 [-0.182, -0.062] (545 / 2,675) | +0.131 [+0.062, +0.199] (187 / 598) | +0.140 [+0.026, +0.254] (128 / 2,302) |

| Follower on record | H2 | H3 | H5 |
|---|---|---|---|
| complete | -0.128 [-0.197, -0.060] (341 / 1,488) | -0.080 [-0.147, -0.013] (421 / 1,832) | +0.163 [-0.017, +0.343] (60 / 1,488) |
| other | -0.061 [-0.162, +0.040] (157 / 1,447) | -0.072 [-0.198, +0.054] (124 / 1,412) | +0.136 [-0.004, +0.277] (68 / 1,447) |

## Validation split (V2)

#### Outside junctions

Human followers compared with the SDC; every cut-in weighted for the records that end early.

| Human followers | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| **humans beside it, in another lane, within 15 m** | 1.04 [0.63, 1.72] (38 / 44) | 0.95 [0.54, 1.65] (38 / 44) | 1.15 [0.73, 1.82] (48 / 47) |
| within 10 m | 1.22 [0.64, 2.33] (25 / 23) | 1.02 [0.51, 2.06] (25 / 23) | 1.33 [0.76, 2.34] (38 / 28) |
| within 20 m | 1.19 [0.78, 1.83] (46 / 52) | 1.15 [0.72, 1.83] (46 / 52) | 1.24 [0.81, 1.91] (54 / 53) |
| within 30 m | 1.23 [0.87, 1.75] (65 / 76) | 1.32 [0.91, 1.91] (65 / 76) | 1.42 [0.98, 2.07] (66 / 74) |
| within 15 m, no cutters from the SDC's lane | 0.94 [0.53, 1.67] (27 / 31) | 0.78 [0.38, 1.61] (27 / 31) | 1.17 [0.63, 2.17] (29 / 28) |
| the same cutter, human on its other side | 1.50 [0.71, 3.17] (23 / 18) | 1.30 [0.51, 3.33] (23 / 18) | 1.15 [0.60, 2.21] (23 / 18) |
| all humans driving with the SDC | 1.42 [1.08, 1.85] (93 / 177) | 1.46 [1.11, 1.92] (93 / 177) | 1.68 [1.27, 2.21] (102 / 181) |
| all human followers | 1.40 [1.09, 1.79] (105 / 220) | 1.42 [1.10, 1.83] (105 / 220) | 1.54 [1.19, 1.98] (109 / 212) |

| Outcome, humans beside it within 15 m | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| cut-ins | 1.04 [0.63, 1.72] (38 / 44) | 0.95 [0.54, 1.65] (38 / 44) | 1.15 [0.73, 1.82] (48 / 47) |
| cut-ins, no weights | 1.12 [0.67, 1.84] (38 / 44) | 1.01 [0.58, 1.77] (38 / 44) | 1.23 [0.78, 1.95] (48 / 47) |
| cut-ins, weights squared | 0.97 [0.59, 1.61] (38 / 44) | 0.88 [0.51, 1.53] (38 / 44) | 1.07 [0.67, 1.69] (48 / 47) |
| attempts | 1.32 [0.88, 1.97] (65 / 63) | 1.33 [0.85, 2.06] (65 / 63) | 1.33 [0.95, 1.88] (86 / 82) |
| attempts 0.3 m or more over the line | 1.39 [0.92, 2.11] (60 / 57) | 1.39 [0.87, 2.22] (60 / 57) | 1.34 [0.92, 1.94] (78 / 73) |

Control without the SDC (humans 15 to 40 m ahead of it, those in its lane against those in other lanes): 1.16 [0.59, 2.26] (20 / 23) 

| Follower, against humans beside the SDC | Cut-ins | Attempts |
|---|---|---|
| human beside sdc | 1 | 1 |
| sdc | 1.44 [1.02, 2.03] | 1.44 [1.10, 1.88] |
| in the sdcs lane within 15 m | 1.07 [0.49, 2.35] | 1.19 [0.72, 1.98] |
| behind more than 45 m | 1.12 [0.83, 1.51] | 0.82 [0.65, 1.05] |
| behind 30 45 m | 1.10 [0.78, 1.56] | 0.80 [0.60, 1.05] |
| behind 15 30 m | 1.03 [0.70, 1.50] | 0.88 [0.67, 1.16] |
| ahead 15 30 m | 1.01 [0.70, 1.45] | 1.24 [0.95, 1.63] |
| ahead 30 45 m | 0.84 [0.52, 1.36] | 1.09 [0.76, 1.56] |
| ahead more than 45 m | 0.23 [0.03, 1.96] | 0.83 [0.29, 2.41] |

#### All rows

Human followers compared with the SDC; every cut-in weighted for the records that end early.

| Human followers | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| **humans beside it, in another lane, within 15 m** | 1.00 [0.66, 1.50] (55 / 72) | 0.99 [0.65, 1.52] (55 / 72) | 1.07 [0.73, 1.56] (72 / 72) |
| within 10 m | 1.01 [0.61, 1.65] (37 / 45) | 1.02 [0.59, 1.73] (37 / 45) | 1.10 [0.71, 1.73] (53 / 47) |
| within 20 m | 1.20 [0.84, 1.71] (69 / 85) | 1.27 [0.87, 1.84] (69 / 85) | 1.17 [0.82, 1.67] (80 / 82) |
| within 30 m | 1.20 [0.89, 1.62] (92 / 121) | 1.34 [0.97, 1.83] (92 / 121) | 1.29 [0.94, 1.77] (96 / 113) |
| within 15 m, no cutters from the SDC's lane | 0.82 [0.52, 1.31] (39 / 56) | 0.80 [0.49, 1.31] (39 / 56) | 0.89 [0.55, 1.43] (41 / 48) |
| the same cutter, human on its other side | 1.22 [0.75, 1.99] (38 / 30) | 1.03 [0.58, 1.82] (38 / 30) | 1.23 [0.77, 1.98] (38 / 30) |
| all humans driving with the SDC | 1.34 [1.07, 1.68] (126 / 254) | 1.36 [1.08, 1.72] (126 / 254) | 1.64 [1.31, 2.06] (150 / 254) |
| all human followers | 1.35 [1.10, 1.66] (150 / 346) | 1.37 [1.11, 1.70] (150 / 346) | 1.44 [1.17, 1.76] (176 / 403) |

| Outcome, humans beside it within 15 m | same instant | same instant, more covariates | H1's estimator |
|---|---|---|---|
| cut-ins | 1.00 [0.66, 1.50] (55 / 72) | 0.99 [0.65, 1.52] (55 / 72) | 1.07 [0.73, 1.56] (72 / 72) |
| cut-ins, no weights | 1.06 [0.71, 1.59] (55 / 72) | 1.05 [0.69, 1.61] (55 / 72) | 1.14 [0.78, 1.67] (72 / 72) |
| cut-ins, weights squared | 0.94 [0.62, 1.42] (55 / 72) | 0.94 [0.61, 1.43] (55 / 72) | 0.99 [0.68, 1.46] (72 / 72) |
| attempts | 1.13 [0.84, 1.53] (93 / 115) | 1.15 [0.83, 1.59] (93 / 115) | 1.05 [0.79, 1.38] (120 / 146) |
| attempts 0.3 m or more over the line | 1.29 [0.94, 1.77] (87 / 96) | 1.27 [0.91, 1.79] (87 / 96) | 1.17 [0.87, 1.58] (111 / 118) |

Control without the SDC (humans 15 to 40 m ahead of it, those in its lane against those in other lanes): 1.30 [0.72, 2.35] (29 / 29) 

| Follower, against humans beside the SDC | Cut-ins | Attempts |
|---|---|---|
| human beside sdc | 1 | 1 |
| sdc | 1.26 [0.94, 1.68] | 1.28 [1.03, 1.61] |
| in the sdcs lane within 15 m | 0.89 [0.48, 1.62] | 1.14 [0.75, 1.72] |
| behind more than 45 m | 0.93 [0.72, 1.21] | 0.79 [0.65, 0.98] |
| behind 30 45 m | 0.93 [0.69, 1.27] | 0.76 [0.59, 0.97] |
| behind 15 30 m | 0.91 [0.67, 1.25] | 0.92 [0.73, 1.16] |
| ahead 15 30 m | 0.88 [0.64, 1.21] | 1.16 [0.92, 1.47] |
| ahead 30 45 m | 0.84 [0.55, 1.28] | 1.03 [0.74, 1.42] |
| ahead more than 45 m | 0.19 [0.02, 1.57] | 0.91 [0.36, 2.27] |

#### Steps from H1 to the followers beside the SDC (H1's estimator, no weights)

| Rows | all human followers | driving with the SDC | beside it, in another lane |
|---|---|---|---|
| rows of H1, all rows | 1.74 [1.45, 2.10] (196 / 494) | 1.64 [1.31, 2.05] (164 / 290) | 1.20 [0.84, 1.72] (79 / 75) |
| rows of H1, outside junctions | 2.22 [1.74, 2.83] (125 / 237) | 1.83 [1.40, 2.38] (111 / 195) | 1.31 [0.85, 2.03] (50 / 47) |
| near rows, all rows | 1.53 [1.25, 1.88] (176 / 403) | 1.74 [1.39, 2.18] (150 / 254) | 1.14 [0.78, 1.67] (72 / 72) |
| near rows, outside junctions | 1.70 [1.32, 2.19] (109 / 212) | 1.79 [1.36, 2.37] (102 / 181) | 1.23 [0.78, 1.95] (48 / 47) |

#### Records

| Share of the cutters still on record after | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---|---|---|---|---|---|
| sdc, near rows | 100% | 99% | 98% | 98% | 95% | 92% |
| human beside sdc, near rows | 99% | 98% | 96% | 94% | 89% | 84% |
| human with sdc, near rows | 99% | 98% | 97% | 95% | 93% | 90% |
| human other direction, near rows | 98% | 95% | 92% | 85% | 69% | 53% |

Cutter lost within 5 s: 16% (SDC) against 45% (human). H1 with the changes cut short by the end of a record counted as cut-ins: 1.67 [1.39, 2.01] (205 / 540).

#### Other checks of H1 as registered (all human followers)

| Change to H1 | Odds ratio (cut-ins or attempts, SDC / human) |
|---|---|
| same target lane | 1.47 [1.00, 2.15] (72 / 67) |
| same side of the move | 1.75 [1.41, 2.17] (179 / 297) |
| ten bands of the lag gap | 1.76 [1.43, 2.17] (177 / 356) |
| same target lane and ten bands | 1.89 [1.20, 2.95] (57 / 46) |
| human followers with a box 4 to 6 m long | 1.78 [1.47, 2.15] (194 / 461) |
| outside junctions | 2.22 [1.73, 2.85] (125 / 237) |
| in junctions | 1.18 [0.81, 1.74] (54 / 106) |
| attempts | 1.30 [1.13, 1.49] (317 / 1,073) |
| attempts 0.3 m or more over the line | 1.43 [1.23, 1.66] (281 / 867) |
| completed attempts | 1.86 [1.51, 2.28] (174 / 414) |
| attempts, bands of the distance | 1.47 [1.21, 1.79] (238 / 337) |
| 0.3 m or more, bands of the distance | 1.65 [1.34, 2.03] (218 / 278) |
| cutter within 60 m: H1's estimator | 1.74 [1.44, 2.11] (196 / 494) |
| cutter within 60 m: logistic model, segments with both kinds | 1.65 [1.42, 1.91] (224 / 1,366) |
| cutter within 60 m: logistic model, strata with both kinds | 1.76 [1.48, 2.09] (196 / 494) |
| cutter within 30 m: H1's estimator | 1.93 [1.48, 2.52] (117 / 183) |
| cutter within 30 m: logistic model, segments with both kinds | 1.68 [1.38, 2.04] (152 / 542) |
| cutter within 30 m: logistic model, strata with both kinds | 1.96 [1.52, 2.51] (117 / 183) |

Attempts completed, among those whose end is on record: 79% (SDC) and 75% (human), odds ratio 1.30 [0.93, 1.81].

#### H2 to H5 near the SDC and by completeness of the record

| Pairs of human-driven vehicles | H2 | H3 | H4 | H5 |
|---|---|---|---|---|
| all | -0.161 [-0.294, -0.027] (121 / 648) | -0.095 [-0.206, +0.016] (133 / 740) | +0.125 [+0.024, +0.227] (43 / 147) | +0.140 [-0.088, +0.368] (36 / 648) |
| within 15 m | -0.199 [-0.373, -0.026] (121 / 136) | -0.181 [-0.336, -0.027] (133 / 158) | +0.170 [-0.002, +0.341] (43 / 33) | +0.146 [-0.126, +0.418] (36 / 136) |
| within 30 m | -0.188 [-0.331, -0.046] (121 / 326) | -0.210 [-0.332, -0.087] (133 / 396) | +0.094 [-0.030, +0.218] (43 / 78) | +0.137 [-0.098, +0.373] (36 / 326) |
| within 45 m | -0.165 [-0.303, -0.026] (121 / 501) | -0.149 [-0.262, -0.036] (133 / 594) | +0.145 [+0.034, +0.257] (43 / 108) | +0.141 [-0.092, +0.375] (36 / 501) |

| Follower on record | H2 | H3 | H5 |
|---|---|---|---|
| complete | -0.285 [-0.438, -0.132] (86 / 293) | -0.086 [-0.214, +0.042] (99 / 374) | +0.082 [-0.205, +0.368] (18 / 293) |
| other | +0.004 [-0.248, +0.255] (35 / 355) | -0.158 [-0.377, +0.060] (34 / 366) | +0.145 [-0.205, +0.495] (18 / 355) |
