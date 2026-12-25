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
The next section, "The lane told from the SDC", gives the matched comparison of deviation D5.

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

## The lane told from the SDC (deviations D5 and V3)

The control sets the SDC's lane against all other lanes and tells lanes by the distance to the side. D5 (section D5 of `prereg/DEVIATIONS.md`; designed when the control was
known, its code and reading fixed before the run) sets it against the lanes of the vehicles beside the SDC, told by the map. One model holds the SDC, the humans beside
it and the humans 15 to 60 m ahead, each described by its lane and its place along the road (`womdcut/lane_match.py`, `scripts/s54_lane_match.py`). Runs: once on the
confirmation part (branch `confirm-d5`), once on the validation split (`main`), both through `s46`. A first start on the confirmation part had ended at the script's own
check without showing or writing a result: it compared D4's control with one that leaves out followers near both lanes (6 of 1,871 rows there). Section D5 has the details.

**Confirmation part.** From 289 cut-ins in front of the SDC, 170 in front of humans ahead in its lane, 452 in neighbours' lanes and 41 in third lanes:
- a human in the SDC's lane against one in a neighbour's lane, at the same place along the road: 1.52 [1.19, 1.94];
- the SDC against a human in its lane, if the lane counts as much at the SDC as ahead of it: 0.88 [0.64, 1.21];
- their product, the SDC against a human in a neighbour's lane: 1.34 [1.10, 1.64].

**Case (b).** Drivers enter the SDC's lane more often in front of human drivers too, and nothing is shown for the SDC beyond that. The lane may account for some or all of
the excess. This does not show that the excess is due to the lane, nor that the lane has more cut-ins whoever drives in it: the SDC may have caused the difference ahead of it.
What is left for the SDC lies between the last two ratios if the lane counts at its place between not at all and as much as farther ahead.

With attempts the three are 1.42 [1.18, 1.72], 0.92 [0.73, 1.18] and 1.32 [1.13, 1.54]; with the humans 15 to 45 m behind the SDC as well 1.30 [1.10, 1.55],
1.05 [0.82, 1.35] and 1.37 [1.15, 1.64]. Behind the SDC alone, its lane against a neighbour's gives 0.98 [0.71, 1.36] (validation split
0.83 [0.39, 1.79]). By the rule of D5 this is a difference ahead of the SDC, not one on both sides of it.

**Validation split** (a check of direction, no reading of its own): 1.24 [0.72, 2.12], 1.00 [0.50, 1.98] and 1.24 [0.83, 1.85].

## The lanes that the SDC usually takes, its speed and its room (deviations D6 and V4)

D5 left open whether drivers like the lane that the SDC keeps to, whoever drives in it, and the SDC is slower than the vehicles beside it. D6 (section
D6 of `prereg/DEVIATIONS.md`; post hoc, designed when D4 and D5 were known, its code and reading fixed before the run) holds three things constant:
how often the SDC took the follower's lane on its *other* trips past that place (`habit`), the speeds of the cutter and of the follower, and the room
ahead of the follower. Because holding the room can itself make an excess, one counts as left only if the odds ratio is above 1 in both models, with
habit and speeds and with all three. It also asks how much larger the standard errors are when segments on one stretch of street go together. Code:
`womdcut/streets.py`, `womdcut/other_trips.py`, `scripts/s65_street_errors.py`. Every interval below has the largest of four errors (over segments and
over stretches of 250 m, sandwich and jackknife).

**Runs.** Once on the confirmation part (branch `confirm-d6`, from `ca98a3d`, 24 December 2026, 17:39 to 18:40 EST), result
`results/confirm/street_errors.D6.json`, committed as written in `763027c`. V4, the same analysis on the validation split, was run from `main`. Its first
start (`eac9966`, 25 December 2026, 01:05 EST) ended after ten minutes with `FileNotFoundError`, because the external disk with the tables of the streets
had dropped out of the system while it ran; it showed and wrote nothing, and by the entry such a start may be repeated. The second one (`56a4dc7`, the
same code and tables, 01:20 to 01:32 EST) wrote `results/validation/street_errors.V4.json`.

**Confirmation part.** Odds ratio of a cut-in ahead of the SDC, and the factor by which what is held changes it:

| | as on file | habit and speeds held | factor | all three held | factor |
|---|---|---|---|---|---|
| against the humans beside it (`added`, D4's main comparison) | 1.33 [1.04, 1.69] | 1.01 [0.76, 1.35] | 0.76 [0.65, 0.90] | 0.89 [0.64, 1.24] | 0.67 [0.54, 0.84] |
| with the human followers at all places along the road (`by_place`) | 1.33 [1.12, 1.59] | 1.14 [0.96, 1.36] | 0.88 [0.83, 0.93] | 1.10 [0.92, 1.31] | 0.84 [0.79, 0.90] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 1.52 [1.16, 1.99] | 1.49 [1.12, 1.99] | 0.98 [0.90, 1.07] | 1.47 [1.10, 1.97] | 0.97 [0.87, 1.08] |

**Case (b) in both comparisons (outcome 3 of the reading).** The lanes that the SDC usually takes and its speed may account for a part of the excess, and
none is shown beyond them that is there with the room held as well as without. Each of the two lowers the odds ratio by itself in both comparisons (habit
alone 0.84 [0.75, 0.95] and 0.90 [0.86, 0.95]; speeds alone 0.89 [0.81, 0.98] and 0.96 [0.93, 0.99]); the room does not. That is a statement about what
may explain the excess, not that it does: in simulated traffic a fall can come about without it. The sentence of D5 stays: the lane in which the SDC
drives, which drivers enter more often ahead of human drivers too, may account for some or all of the excess. The 1.33 stays the answer to D4's question.

**`lane`: case (a).** Habit, speeds and room do not account for all of the lane's factor. The SDC, how seldom it changes lanes, or what brought it into
this lane on this trip may be behind the rest.

**Validation split (V4), a check of direction without a reading of its own.** The habit is known much worse there (5 other trips past the place in the
median, none for 17% of the rows of the SDC), and the comparison with the humans beside the SDC rests on 38 and 44 cut-ins. The direction is that of the
confirmation part:

| | as on file | habit and speeds held | factor | all three held | factor |
|---|---|---|---|---|---|
| against the humans beside it (`added`) | 1.04 [0.62, 1.75] | 0.59 [0.30, 1.16] | 0.56 [0.35, 0.90] | 0.50 [0.24, 1.04] | 0.48 [0.27, 0.85] |
| with the human followers at all places along the road (`by_place`) | 1.44 [1.01, 2.05] | 1.21 [0.84, 1.73] | 0.85 [0.77, 0.93] | 1.17 [0.81, 1.70] | 0.82 [0.74, 0.91] |
| D5's `lane` | 1.24 [0.71, 2.17] | 1.13 [0.62, 2.05] | 0.91 [0.77, 1.07] | 1.11 [0.60, 2.05] | 0.90 [0.75, 1.08] |

The errors of H1 to H5 over stretches are 0.95 to 1.05 times those over segments.

**The same streets.** Over stretches of 250 m (6,244 of them; a segment shares its own with 62 others on average) the standard errors of H1 to H5 are 0.98
to 1.09 times those over segments; with squares of the other sizes, and for the odds ratios of completed cut-ins, 0.95 to 1.12 times, for attempts up to
1.26 times. No registered decision changes with any of the sizes: all five stay significant after Holm's correction (largest corrected p 0.019), and the
interval of the main comparison stays [1.04, 1.69]. 82% of the segments of the confirmation part lie on a
stretch that also holds segments of the development subset: the confirmation part is new segments, not new streets.

**How the SDC drives.** At the instants with a vehicle beside it, the SDC drove at 9.9 m/s against 10.7 m/s and had 31 against 38 m of recorded room ahead
(where both have somebody ahead, 22.6 against 23.4 m).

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

## Tables of deviations D5 and V3

Written by `qc/d5_report.py`; brackets: 95% intervals.

| Odds ratio of a cut-in | Confirmation part | Validation split |
|---|---|---|
| `lane`: a human in the SDC's lane against one in a neighbour's | 1.52 [1.19, 1.94] | 1.24 [0.72, 2.12] |
| `beyond_the_lane`: the SDC against a human in its lane | 0.88 [0.64, 1.21] | 1.00 [0.50, 1.98] |
| `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 1.34 [1.10, 1.64] | 1.24 [0.83, 1.85] |
| cut-ins ahead of the SDC / of humans in its lane, in neighbours' lanes, in third lanes | 289 / 170 / 452 / 41 | 67 / 34 / 102 / 12 |

#### Confirmation part

| Model | `lane` | `beyond_the_lane` | `sdc_vs_beside` |
|---|---|---|---|
| humans 15 to 60 m ahead | 1.52 [1.19, 1.94] | 0.88 [0.64, 1.21] | 1.34 [1.10, 1.64] |
| humans 15 to 60 m ahead, no weights | 1.54 [1.21, 1.97] | 0.93 [0.68, 1.28] | 1.44 [1.18, 1.75] |
| humans 15 to 60 m ahead, attempts | 1.42 [1.18, 1.72] | 0.92 [0.73, 1.18] | 1.32 [1.13, 1.54] |
| humans 15 to 60 m ahead, lanes by distance to the side | 1.47 [1.14, 1.89] | 0.91 [0.66, 1.26] | 1.34 [1.10, 1.63] |
| humans 15 to 60 m ahead, lanes by distance to the side, no weights | 1.49 [1.16, 1.91] | 0.97 [0.70, 1.34] | 1.44 [1.18, 1.75] |
| humans 15 to 60 m ahead, lanes by distance to the side, attempts | 1.41 [1.16, 1.71] | 0.93 [0.73, 1.19] | 1.31 [1.12, 1.53] |
| and 15 to 45 m behind | 1.30 [1.10, 1.55] | 1.05 [0.82, 1.35] | 1.37 [1.15, 1.64] |
| and 15 to 45 m behind, no weights | 1.31 [1.10, 1.56] | 1.12 [0.88, 1.43] | 1.47 [1.23, 1.76] |
| and 15 to 45 m behind, attempts | 1.33 [1.17, 1.52] | 0.97 [0.81, 1.16] | 1.29 [1.13, 1.48] |
| and 15 to 45 m behind, lanes by distance to the side | 1.34 [1.12, 1.61] | 1.02 [0.79, 1.31] | 1.37 [1.15, 1.64] |
| and 15 to 45 m behind, lanes by distance to the side, no weights | 1.36 [1.13, 1.62] | 1.08 [0.84, 1.39] | 1.47 [1.23, 1.75] |
| and 15 to 45 m behind, lanes by distance to the side, attempts | 1.36 [1.18, 1.56] | 0.95 [0.79, 1.15] | 1.29 [1.13, 1.49] |
| more covariates | 1.48 [1.16, 1.90] | 0.88 [0.64, 1.22] | 1.31 [1.07, 1.61] |
| more covariates, attempts | 1.36 [1.12, 1.65] | 0.94 [0.73, 1.21] | 1.28 [1.09, 1.51] |
| with humans in its lane up to 15 m ahead | 1.52 [1.21, 1.92] | 0.88 [0.65, 1.19] | 1.34 [1.10, 1.63] |
| with humans in its lane up to 15 m ahead, attempts | 1.36 [1.14, 1.62] | 0.97 [0.77, 1.22] | 1.32 [1.13, 1.54] |
| lane apart for 15 to 30 m and 30 to 60 m | 1.62 [1.18, 2.24]; 30 to 60 m 1.38 [0.94, 2.02] | 0.83 [0.56, 1.22] | 1.34 [1.10, 1.64] |
| lane apart for 15 to 30 m and 30 to 60 m, attempts | 1.65 [1.30, 2.11]; 30 to 60 m 1.09 [0.80, 1.49] | 0.79 [0.59, 1.05] | 1.31 [1.12, 1.53] |
| without cutters that were behind the SDC | 1.51 [1.18, 1.94] | 0.89 [0.64, 1.22] | 1.34 [1.10, 1.64] |
| without cutters that were behind the SDC, attempts | 1.44 [1.19, 1.75] | 0.91 [0.71, 1.16] | 1.31 [1.12, 1.52] |
| neighbours' lanes without possible cutters | 1.34 [1.03, 1.76] | 1.01 [0.72, 1.42] | 1.36 [1.12, 1.66] |
| neighbours' lanes without possible cutters, attempts | 1.36 [1.11, 1.66] | 0.97 [0.76, 1.25] | 1.32 [1.13, 1.54] |

| Humans in the SDC's lane against those in | 15 to 40 m ahead | 15 to 40 m ahead, attempts | 15 to 60 m ahead | 15 to 60 m ahead, attempts | 15 to 45 m behind | 15 to 45 m behind, attempts |
|---|---|---|---|---|---|---|
| a neighbour's lane | 1.71 [1.21, 2.41] | 1.48 [1.14, 1.92] | 1.66 [1.22, 2.25] | 1.44 [1.13, 1.83] | 0.98 [0.71, 1.36] | 1.11 [0.88, 1.41] |
| a neighbour's lane, lanes by distance to the side | 1.65 [1.15, 2.35] | 1.46 [1.11, 1.90] | 1.56 [1.14, 2.13] | 1.44 [1.13, 1.84] | 0.98 [0.69, 1.39] | 1.08 [0.83, 1.40] |
| all other lanes | 1.72 [1.26, 2.35] | 1.45 [1.14, 1.85] | 1.67 [1.26, 2.21] | 1.44 [1.16, 1.79] | 0.99 [0.74, 1.32] | 1.10 [0.89, 1.35] |
| all other lanes, lanes by distance to the side | 1.73 [1.26, 2.37] | 1.48 [1.16, 1.88] | 1.68 [1.27, 2.22] | 1.51 [1.22, 1.87] | 0.99 [0.73, 1.34] | 1.00 [0.80, 1.24] |

| The SDC against the humans beside it | Cut-ins | Attempts |
|---|---|---|
| standard error over drives | 1.33 [1.03, 1.70] | 1.30 [1.07, 1.58] |
| independent segments (one per drive) | 1.34 [1.04, 1.73] | 1.32 [1.08, 1.61] |
| one segment left out at a time | 1.33 [1.04, 1.69] | 1.30 [1.08, 1.58] |
| 50 parts left out, weights anew | 1.33 [1.06, 1.65] | 1.30 [1.04, 1.63] |
| main comparison of D4 | 1.33 [1.04, 1.69] | 1.30 [1.08, 1.58] |
| the same, lanes to the kerb held constant | 1.32 [1.04, 1.68] | 1.27 [1.05, 1.53] |
| humans at all places along the road | 1.33 [1.13, 1.58] | 1.23 [1.08, 1.40] |
| the same, lanes to the kerb held constant | 1.35 [1.14, 1.60] | 1.23 [1.08, 1.40] |
| the same, lanes with odds of their own beside the SDC | 1.35 [1.14, 1.60] | 1.28 [1.12, 1.45] |

| Lanes between it and the kerb, share of the rows | 0 | 1 | 2 | 3 or more |
|---|---|---|---|---|
| the SDC | 0.26 | 0.28 | 0.30 | 0.16 |
| humans beside it | 0.18 | 0.32 | 0.27 | 0.22 |

#### Validation split

| Model | `lane` | `beyond_the_lane` | `sdc_vs_beside` |
|---|---|---|---|
| humans 15 to 60 m ahead | 1.24 [0.72, 2.12] | 1.00 [0.50, 1.98] | 1.24 [0.83, 1.85] |
| humans 15 to 60 m ahead, no weights | 1.34 [0.78, 2.29] | 0.97 [0.49, 1.93] | 1.30 [0.87, 1.95] |
| humans 15 to 60 m ahead, attempts | 1.27 [0.84, 1.92] | 1.18 [0.70, 1.98] | 1.50 [1.08, 2.08] |
| humans 15 to 60 m ahead, lanes by distance to the side | 1.04 [0.60, 1.82] | 1.18 [0.59, 2.38] | 1.23 [0.82, 1.85] |
| humans 15 to 60 m ahead, lanes by distance to the side, no weights | 1.13 [0.65, 1.97] | 1.15 [0.57, 2.31] | 1.30 [0.86, 1.95] |
| humans 15 to 60 m ahead, lanes by distance to the side, attempts | 1.31 [0.86, 2.01] | 1.14 [0.67, 1.92] | 1.49 [1.07, 2.07] |
| and 15 to 45 m behind | 1.02 [0.70, 1.48] | 1.31 [0.79, 2.18] | 1.34 [0.92, 1.93] |
| and 15 to 45 m behind, no weights | 1.06 [0.73, 1.54] | 1.33 [0.80, 2.22] | 1.41 [0.98, 2.04] |
| and 15 to 45 m behind, attempts | 1.21 [0.91, 1.60] | 1.26 [0.87, 1.83] | 1.52 [1.14, 2.03] |
| and 15 to 45 m behind, lanes by distance to the side | 0.89 [0.60, 1.33] | 1.49 [0.88, 2.54] | 1.34 [0.92, 1.93] |
| and 15 to 45 m behind, lanes by distance to the side, no weights | 0.94 [0.63, 1.39] | 1.51 [0.89, 2.56] | 1.41 [0.98, 2.04] |
| and 15 to 45 m behind, lanes by distance to the side, attempts | 1.25 [0.93, 1.68] | 1.22 [0.83, 1.79] | 1.52 [1.14, 2.03] |
| more covariates | 1.31 [0.75, 2.30] | 0.97 [0.48, 1.97] | 1.28 [0.85, 1.92] |
| more covariates, attempts | 1.26 [0.83, 1.93] | 1.22 [0.73, 2.06] | 1.55 [1.11, 2.16] |
| with humans in its lane up to 15 m ahead | 1.24 [0.73, 2.09] | 1.01 [0.52, 1.94] | 1.25 [0.84, 1.85] |
| with humans in its lane up to 15 m ahead, attempts | 1.34 [0.92, 1.97] | 1.10 [0.69, 1.75] | 1.48 [1.07, 2.04] |
| lane apart for 15 to 30 m and 30 to 60 m | 1.37 [0.71, 2.64]; 30 to 60 m 0.99 [0.37, 2.63] | 0.90 [0.42, 1.94] | 1.23 [0.82, 1.85] |
| lane apart for 15 to 30 m and 30 to 60 m, attempts | 1.22 [0.74, 2.01]; 30 to 60 m 1.37 [0.71, 2.67] | 1.23 [0.69, 2.19] | 1.50 [1.08, 2.08] |
| without cutters that were behind the SDC | 1.23 [0.71, 2.12] | 1.00 [0.50, 1.98] | 1.23 [0.82, 1.84] |
| without cutters that were behind the SDC, attempts | 1.31 [0.86, 2.01] | 1.11 [0.66, 1.88] | 1.46 [1.05, 2.02] |
| neighbours' lanes without possible cutters | 0.86 [0.49, 1.50] | 1.41 [0.69, 2.89] | 1.22 [0.81, 1.83] |
| neighbours' lanes without possible cutters, attempts | 1.05 [0.68, 1.62] | 1.42 [0.83, 2.42] | 1.49 [1.07, 2.08] |

| Humans in the SDC's lane against those in | 15 to 40 m ahead | 15 to 40 m ahead, attempts | 15 to 60 m ahead | 15 to 60 m ahead, attempts | 15 to 45 m behind | 15 to 45 m behind, attempts |
|---|---|---|---|---|---|---|
| a neighbour's lane | 1.05 [0.48, 2.33] | 1.17 [0.62, 2.21] | 1.09 [0.52, 2.27] | 1.18 [0.66, 2.11] | 0.83 [0.39, 1.79] | 0.95 [0.58, 1.56] |
| a neighbour's lane, lanes by distance to the side | 0.98 [0.47, 2.06] | 1.15 [0.63, 2.11] | 0.93 [0.44, 1.97] | 1.18 [0.66, 2.11] | 0.58 [0.24, 1.41] | 1.04 [0.59, 1.83] |
| all other lanes | 1.03 [0.52, 2.03] | 1.17 [0.68, 2.00] | 1.02 [0.55, 1.88] | 1.15 [0.70, 1.87] | 0.74 [0.40, 1.38] | 0.85 [0.56, 1.29] |
| all other lanes, lanes by distance to the side | 1.11 [0.56, 2.20] | 1.29 [0.76, 2.19] | 0.99 [0.54, 1.83] | 1.25 [0.77, 2.01] | 0.47 [0.23, 0.97] | 0.86 [0.55, 1.34] |

| The SDC against the humans beside it | Cut-ins | Attempts |
|---|---|---|
| standard error over drives | 1.04 [0.63, 1.73] | 1.32 [0.88, 1.98] |
| independent segments (one per drive) | 1.07 [0.64, 1.79] | 1.37 [0.91, 2.08] |
| one segment left out at a time | 1.04 [0.62, 1.76] | 1.32 [0.87, 1.99] |
| 50 parts left out, weights anew | 1.04 [0.56, 1.95] | 1.32 [0.83, 2.11] |
| main comparison of D4 | 1.04 [0.63, 1.72] | 1.32 [0.88, 1.97] |
| the same, lanes to the kerb held constant | 0.96 [0.59, 1.57] | 1.36 [0.92, 2.01] |
| humans at all places along the road | 1.44 [1.02, 2.03] | 1.44 [1.10, 1.88] |
| the same, lanes to the kerb held constant | 1.41 [0.99, 2.00] | 1.45 [1.11, 1.89] |
| the same, lanes with odds of their own beside the SDC | 1.42 [1.00, 2.02] | 1.49 [1.14, 1.95] |

| Lanes between it and the kerb, share of the rows | 0 | 1 | 2 | 3 or more |
|---|---|---|---|---|
| the SDC | 0.24 | 0.33 | 0.31 | 0.12 |
| humans beside it | 0.17 | 0.29 | 0.27 | 0.26 |

## Tables of deviations D6 and V4

Written by `qc/d6_report.py` from `figs/numbers.json`; brackets: 95% intervals with the largest of the errors over segments and over stretches of 250 m
(sandwich and jackknife).

#### Confirmation part (D6)

Stretches of 250 m with rows of H1: 6244; a segment shares its own with 62 others on average (the largest holds 474 segments). 82% of the segments lie on a stretch that also holds segments of the development subset.

| Standard error over stretches against the one over segments | 250 m | 100 m | 500 m | 1,000 m | Estimate's interval with the larger of the two (250 m) |
|---|---|---|---|---|---|
| H1 | 1.07 | 1.07 | 1.10 | 1.09 | [1.51, 1.84] |
| H2 | 1.02 | 1.03 | 1.03 | 1.00 | [−0.163, −0.048] |
| H3 | 1.09 | 1.04 | 1.10 | 1.08 | [−0.154, −0.027] |
| H4 | 0.98 | 0.99 | 0.99 | 0.99 | [0.073, 0.201] |
| H5 | 1.06 | 1.01 | 1.05 | 1.10 | [0.030, 0.269] |
| `added` | 0.99 | 0.98 | 1.00 | 0.95 | [1.04, 1.69] |
| `by_place` | 1.01 | 1.02 | 1.04 | 1.03 | [1.12, 1.58] |
| `lane` | 1.09 | 0.97 | 1.12 | 1.06 | [1.16, 1.99] |
| `beyond_the_lane` | 1.06 | 0.99 | 1.08 | 0.97 | [0.63, 1.24] |
| `sdc_vs_beside` | 1.04 | 1.03 | 1.07 | 0.98 | [1.09, 1.65] |

| Odds ratio, completed cut-ins | as on file | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.33 [1.04, 1.69] | 1.12 [0.85, 1.46] | 1.18 [0.91, 1.53] | 1.37 [1.05, 1.78] | 1.01 [0.76, 1.35] | 1.09 [0.82, 1.45] | 0.89 [0.64, 1.24] | 0.93 [0.67, 1.29] | 1.13 [0.86, 1.49] |
| `by_place`: the same with the human followers at all places along the road | 1.33 [1.12, 1.59] | 1.18 [0.99, 1.40] | 1.25 [1.05, 1.48] | 1.28 [1.07, 1.52] | 1.14 [0.96, 1.36] | 1.20 [1.00, 1.43] | 1.10 [0.92, 1.31] | 1.10 [0.92, 1.31] | 1.19 [1.00, 1.42] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 1.52 [1.16, 1.99] | 1.39 [1.05, 1.83] | 1.61 [1.22, 2.13] | 1.52 [1.16, 1.99] | 1.49 [1.12, 1.99] | 1.60 [1.20, 2.12] | 1.47 [1.10, 1.97] | 1.48 [1.10, 1.97] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 0.88 [0.63, 1.24] | 0.87 [0.62, 1.23] | 0.76 [0.54, 1.08] | 0.82 [0.58, 1.15] | 0.76 [0.54, 1.07] | 0.68 [0.47, 0.97] | 0.68 [0.47, 0.97] | 0.68 [0.47, 0.97] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 1.34 [1.09, 1.66] | 1.21 [0.97, 1.51] | 1.23 [0.99, 1.52] | 1.24 [1.00, 1.54] | 1.13 [0.90, 1.42] | 1.08 [0.87, 1.35] | 0.99 [0.78, 1.26] | 1.00 [0.79, 1.27] |  |

| Factor on the odds ratio, completed cut-ins | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 0.84 [0.75, 0.95] | 0.89 [0.81, 0.98] | 1.03 [0.93, 1.14] | 0.76 [0.65, 0.90] | 0.82 [0.71, 0.95] | 0.67 [0.54, 0.84] | 0.70 [0.57, 0.87] | 0.85 [0.75, 0.96] |
| `by_place`: the same with the human followers at all places along the road | 0.90 [0.86, 0.95] | 0.96 [0.93, 0.99] | 0.98 [0.95, 1.00] | 0.88 [0.83, 0.93] | 0.92 [0.88, 0.96] | 0.84 [0.79, 0.90] | 0.84 [0.79, 0.90] | 0.91 [0.87, 0.96] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 0.91 [0.86, 0.97] | 1.06 [1.00, 1.13] | 1.00 [0.96, 1.04] | 0.98 [0.90, 1.07] | 1.05 [0.96, 1.14] | 0.97 [0.87, 1.08] | 0.97 [0.87, 1.09] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 0.99 [0.96, 1.02] | 0.86 [0.79, 0.94] | 0.92 [0.86, 0.99] | 0.86 [0.79, 0.94] | 0.77 [0.68, 0.86] | 0.76 [0.68, 0.86] | 0.77 [0.68, 0.87] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 0.90 [0.84, 0.97] | 0.91 [0.86, 0.97] | 0.92 [0.88, 0.96] | 0.84 [0.76, 0.93] | 0.81 [0.75, 0.87] | 0.74 [0.66, 0.83] | 0.75 [0.67, 0.84] |  |

| `by_place`, completed cut-ins | with the two indicators alone | all three |
|---|---|---|
| all instants | 1.31 [1.10, 1.55] | 1.10 [0.92, 1.31] |
| a human beside the SDC | 1.30 [1.06, 1.61] | 1.06 [0.85, 1.31] |
| nobody beside it | 1.31 [1.03, 1.66] | 1.15 [0.90, 1.46] |

| Odds ratio, attempts | as on file | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.30 [1.03, 1.65] | 1.20 [0.95, 1.52] | 1.17 [0.94, 1.47] | 1.31 [1.02, 1.68] | 1.09 [0.87, 1.38] | 1.09 [0.85, 1.39] | 0.99 [0.77, 1.27] | 1.03 [0.80, 1.33] | 1.15 [0.93, 1.44] |
| `by_place`: the same with the human followers at all places along the road | 1.23 [1.06, 1.42] | 1.13 [0.98, 1.30] | 1.17 [1.01, 1.35] | 1.18 [1.02, 1.38] | 1.10 [0.95, 1.27] | 1.12 [0.97, 1.29] | 1.05 [0.91, 1.21] | 1.07 [0.92, 1.23] | 1.13 [0.98, 1.30] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 1.42 [1.16, 1.74] | 1.35 [1.11, 1.64] | 1.43 [1.17, 1.75] | 1.40 [1.14, 1.71] | 1.36 [1.12, 1.66] | 1.39 [1.12, 1.71] | 1.31 [1.07, 1.61] | 1.32 [1.07, 1.62] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 0.92 [0.72, 1.18] | 0.92 [0.72, 1.17] | 0.85 [0.67, 1.09] | 0.89 [0.69, 1.16] | 0.85 [0.67, 1.09] | 0.80 [0.62, 1.04] | 0.80 [0.62, 1.04] | 0.81 [0.63, 1.06] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 1.32 [1.10, 1.57] | 1.24 [1.04, 1.47] | 1.22 [1.03, 1.45] | 1.25 [1.04, 1.50] | 1.16 [0.98, 1.38] | 1.12 [0.93, 1.34] | 1.05 [0.88, 1.26] | 1.07 [0.89, 1.28] |  |

| Factor on the odds ratio, attempts | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 0.92 [0.85, 1.00] | 0.90 [0.83, 0.98] | 1.01 [0.95, 1.07] | 0.84 [0.75, 0.94] | 0.83 [0.75, 0.93] | 0.76 [0.66, 0.88] | 0.79 [0.68, 0.92] | 0.89 [0.80, 0.98] |
| `by_place`: the same with the human followers at all places along the road | 0.93 [0.89, 0.97] | 0.97 [0.95, 0.99] | 0.98 [0.96, 1.00] | 0.91 [0.86, 0.95] | 0.93 [0.90, 0.95] | 0.87 [0.82, 0.92] | 0.88 [0.83, 0.93] | 0.94 [0.90, 0.97] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 0.95 [0.90, 0.99] | 1.01 [0.98, 1.04] | 0.98 [0.95, 1.01] | 0.96 [0.91, 1.01] | 0.97 [0.93, 1.02] | 0.92 [0.87, 0.98] | 0.93 [0.87, 0.99] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 0.99 [0.98, 1.01] | 0.92 [0.88, 0.98] | 0.97 [0.92, 1.02] | 0.92 [0.87, 0.98] | 0.87 [0.81, 0.94] | 0.87 [0.80, 0.94] | 0.88 [0.81, 0.95] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 0.94 [0.89, 0.99] | 0.93 [0.89, 0.97] | 0.95 [0.91, 0.98] | 0.88 [0.82, 0.95] | 0.85 [0.80, 0.90] | 0.80 [0.74, 0.86] | 0.81 [0.75, 0.88] |  |

| `by_place`, attempts | with the two indicators alone | all three |
|---|---|---|
| all instants | 1.21 [1.05, 1.40] | 1.05 [0.91, 1.21] |
| a human beside the SDC | 1.20 [1.00, 1.45] | 1.02 [0.85, 1.23] |
| nobody beside it | 1.22 [1.02, 1.46] | 1.09 [0.91, 1.31] |

| Reading (letters of the log of deviations) | Case |
|---|---|
| `added` | b |
| `by_place` | b |
| `lane` | a |

| How the SDC drives beside human followers | SDC | Humans beside it | Difference (humans less the SDC) |
|---|---|---|---|
| speed, m/s | 9.9 | 10.7 | 0.8 [0.7, 1.0] |
| room to the vehicle ahead, m | 31 | 38 | 7 [6, 8] |
| nobody on record within 100 m ahead | 10% | 19% | 9% [8, 9] |
| room where both have somebody ahead, m | 22.6 | 23.4 | 0.9 [0.5, 1.2] |

| `added` with the covariates of the registered models | Cut-ins | Attempts |
|---|---|---|
| total model (as in D4) | 1.46 [1.12, 1.91] | 1.37 [1.06, 1.75] |
| direct model (closing speed and accelerations as well) | 1.25 [0.94, 1.65] | 1.17 [0.92, 1.49] |

| The lane on other trips | The SDC | Humans beside it | Humans elsewhere |
|---|---|---|---|
| share of the other trips past the place in the lane of the row | 46% | 21% | 30% |
| other trips past the place, median | 29 | 29 | 26 |
| rows without another trip | 5% | 9% | 8% |

How well the habit tells the lane of the SDC: odds ratio 3.14 [2.64, 3.73] per unit; from the lowest class of the habit to the highest, 11%, 28%, 52%, 91% of the rows are the SDC's.

#### Validation split (V4)

Stretches of 250 m with rows of H1: 3123; a segment shares its own with 15 others on average (the largest holds 91 segments).

| Standard error over stretches against the one over segments | 250 m | 100 m | 500 m | 1,000 m | Estimate's interval with the larger of the two (250 m) |
|---|---|---|---|---|---|
| H1 | 0.99 | 1.03 | 0.97 | 0.98 | [1.44, 2.11] |
| H2 | 1.05 | 1.05 | 1.07 | 1.08 | [−0.301, −0.020] |
| H3 | 1.04 | 1.03 | 1.04 | 1.07 | [−0.210, 0.020] |
| H4 | 0.95 | 0.95 | 0.94 | 0.92 | [0.024, 0.227] |
| H5 | 1.00 | 1.00 | 1.00 | 0.97 | [−0.088, 0.368] |
| `added` | 0.98 | 0.96 | 1.01 | 0.95 | [0.63, 1.72] |
| `by_place` | 1.01 | 1.05 | 1.04 | 1.05 | [1.01, 2.04] |
| `lane` | 1.01 | 1.03 | 1.00 | 1.02 | [0.72, 2.14] |
| `beyond_the_lane` | 1.05 | 1.04 | 1.07 | 1.07 | [0.49, 2.05] |
| `sdc_vs_beside` | 1.05 | 1.02 | 1.13 | 1.10 | [0.81, 1.89] |

| Odds ratio, completed cut-ins | as on file | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.04 [0.62, 1.75] | 1.07 [0.61, 1.90] | 0.58 [0.31, 1.09] | 1.03 [0.60, 1.77] | 0.59 [0.30, 1.16] | 0.51 [0.26, 0.99] | 0.50 [0.24, 1.04] | 0.54 [0.24, 1.22] | 1.13 [0.61, 2.08] |
| `by_place`: the same with the human followers at all places along the road | 1.44 [1.01, 2.05] | 1.32 [0.92, 1.90] | 1.31 [0.92, 1.88] | 1.41 [0.98, 2.02] | 1.21 [0.84, 1.73] | 1.27 [0.88, 1.84] | 1.17 [0.81, 1.70] | 1.16 [0.80, 1.69] | 1.35 [0.94, 1.95] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 1.24 [0.71, 2.17] | 1.11 [0.63, 1.97] | 1.23 [0.68, 2.20] | 1.27 [0.71, 2.25] | 1.13 [0.62, 2.05] | 1.21 [0.66, 2.22] | 1.11 [0.60, 2.05] | 1.15 [0.61, 2.18] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 1.00 [0.48, 2.09] | 1.03 [0.48, 2.19] | 0.78 [0.36, 1.66] | 0.99 [0.47, 2.09] | 0.79 [0.37, 1.72] | 0.78 [0.36, 1.69] | 0.80 [0.37, 1.75] | 0.78 [0.34, 1.78] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 1.24 [0.80, 1.91] | 1.14 [0.73, 1.78] | 0.95 [0.61, 1.49] | 1.26 [0.81, 1.95] | 0.89 [0.57, 1.41] | 0.95 [0.60, 1.50] | 0.89 [0.56, 1.41] | 0.90 [0.55, 1.48] |  |

| Factor on the odds ratio, completed cut-ins | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.03 [0.82, 1.29] | 0.56 [0.37, 0.83] | 0.99 [0.88, 1.11] | 0.56 [0.35, 0.90] | 0.49 [0.30, 0.78] | 0.48 [0.27, 0.85] | 0.52 [0.26, 1.01] | 1.08 [0.84, 1.39] |
| `by_place`: the same with the human followers at all places along the road | 0.93 [0.87, 0.99] | 0.92 [0.87, 0.97] | 0.99 [0.95, 1.02] | 0.85 [0.77, 0.93] | 0.89 [0.83, 0.96] | 0.82 [0.74, 0.91] | 0.81 [0.73, 0.91] | 0.95 [0.89, 1.00] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 0.90 [0.80, 1.00] | 0.99 [0.87, 1.13] | 1.02 [0.96, 1.09] | 0.91 [0.77, 1.07] | 0.98 [0.84, 1.14] | 0.90 [0.75, 1.08] | 0.93 [0.75, 1.16] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 1.03 [0.95, 1.11] | 0.78 [0.62, 0.97] | 0.99 [0.92, 1.07] | 0.79 [0.63, 1.00] | 0.78 [0.61, 0.99] | 0.80 [0.63, 1.02] | 0.78 [0.57, 1.07] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 0.92 [0.84, 1.01] | 0.77 [0.64, 0.92] | 1.02 [0.97, 1.06] | 0.72 [0.59, 0.89] | 0.76 [0.63, 0.93] | 0.72 [0.58, 0.89] | 0.73 [0.56, 0.95] |  |

| `by_place`, completed cut-ins | with the two indicators alone | all three |
|---|---|---|
| all instants | 1.43 [1.00, 2.04] | 1.17 [0.81, 1.70] |
| a human beside the SDC | 1.22 [0.76, 1.96] | 1.00 [0.62, 1.60] |
| nobody beside it | 1.78 [1.03, 3.05] | 1.49 [0.84, 2.64] |

| Odds ratio, attempts | as on file | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.32 [0.87, 1.99] | 1.34 [0.87, 2.05] | 1.01 [0.64, 1.59] | 1.30 [0.85, 1.99] | 1.03 [0.64, 1.65] | 0.96 [0.60, 1.53] | 0.97 [0.59, 1.58] | 1.00 [0.59, 1.70] | 1.55 [0.99, 2.42] |
| `by_place`: the same with the human followers at all places along the road | 1.44 [1.10, 1.90] | 1.38 [1.05, 1.82] | 1.32 [1.01, 1.74] | 1.44 [1.09, 1.90] | 1.27 [0.97, 1.67] | 1.31 [1.00, 1.73] | 1.26 [0.96, 1.66] | 1.26 [0.96, 1.67] | 1.39 [1.05, 1.84] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 1.27 [0.79, 2.05] | 1.22 [0.76, 1.96] | 1.28 [0.80, 2.04] | 1.28 [0.79, 2.07] | 1.23 [0.77, 1.97] | 1.28 [0.80, 2.05] | 1.24 [0.77, 1.98] | 1.27 [0.79, 2.06] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 1.18 [0.66, 2.10] | 1.19 [0.67, 2.12] | 1.04 [0.58, 1.87] | 1.19 [0.66, 2.14] | 1.05 [0.59, 1.89] | 1.05 [0.58, 1.90] | 1.06 [0.59, 1.92] | 1.06 [0.58, 1.95] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 1.50 [1.06, 2.11] | 1.45 [1.03, 2.04] | 1.33 [0.94, 1.88] | 1.53 [1.08, 2.17] | 1.30 [0.92, 1.82] | 1.35 [0.95, 1.90] | 1.31 [0.93, 1.86] | 1.35 [0.95, 1.93] |  |

| Factor on the odds ratio, attempts | habit | speeds | room | habit and speeds | speeds and room | all three | all three, speeds and room as curves | habit alone, in four classes |
|---|---|---|---|---|---|---|---|---|
| `added`: the SDC against the humans beside it (D4's main comparison) | 1.01 [0.89, 1.16] | 0.77 [0.62, 0.94] | 0.98 [0.88, 1.10] | 0.78 [0.60, 1.00] | 0.72 [0.56, 0.94] | 0.73 [0.55, 0.98] | 0.76 [0.53, 1.08] | 1.17 [0.97, 1.42] |
| `by_place`: the same with the human followers at all places along the road | 0.96 [0.92, 1.00] | 0.92 [0.88, 0.97] | 1.00 [0.97, 1.03] | 0.89 [0.83, 0.95] | 0.91 [0.86, 0.97] | 0.88 [0.81, 0.95] | 0.88 [0.81, 0.95] | 0.97 [0.93, 1.01] |
| D5's `lane`: a human in the SDC's lane against one in a neighbour's | 0.96 [0.89, 1.03] | 1.01 [0.96, 1.05] | 1.01 [0.96, 1.07] | 0.97 [0.89, 1.06] | 1.01 [0.94, 1.08] | 0.97 [0.88, 1.08] | 1.00 [0.89, 1.13] |  |
| D5's `beyond_the_lane`: the SDC against a human in its lane | 1.01 [0.98, 1.03] | 0.88 [0.80, 0.97] | 1.01 [0.92, 1.10] | 0.89 [0.81, 0.98] | 0.89 [0.79, 1.01] | 0.90 [0.79, 1.02] | 0.90 [0.78, 1.04] |  |
| D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane | 0.97 [0.91, 1.03] | 0.89 [0.81, 0.97] | 1.02 [0.96, 1.09] | 0.87 [0.78, 0.96] | 0.90 [0.80, 1.00] | 0.88 [0.78, 0.99] | 0.90 [0.79, 1.03] |  |

| `by_place`, attempts | with the two indicators alone | all three |
|---|---|---|
| all instants | 1.44 [1.09, 1.89] | 1.26 [0.96, 1.66] |
| a human beside the SDC | 1.36 [0.98, 1.89] | 1.16 [0.84, 1.61] |
| nobody beside it | 1.55 [1.06, 2.27] | 1.40 [0.95, 2.09] |

| How the SDC drives beside human followers | SDC | Humans beside it | Difference (humans less the SDC) |
|---|---|---|---|
| speed, m/s | 9.8 | 10.7 | 0.9 [0.7, 1.1] |
| room to the vehicle ahead, m | 31 | 40 | 9 [8, 11] |
| nobody on record within 100 m ahead | 10% | 21% | 11% [9, 13] |
| room where both have somebody ahead, m | 22.4 | 24.2 | 1.8 [1.0, 2.5] |

| `added` with the covariates of the registered models | Cut-ins | Attempts |
|---|---|---|
| total model (as in D4) | 0.95 [0.51, 1.75] | 1.33 [0.83, 2.13] |
| direct model (closing speed and accelerations as well) | 0.54 [0.22, 1.32] | 1.10 [0.66, 1.84] |

| The lane on other trips | The SDC | Humans beside it | Humans elsewhere |
|---|---|---|---|
| share of the other trips past the place in the lane of the row | 42% | 20% | 28% |
| other trips past the place, median | 5 | 5 | 5 |
| rows without another trip | 17% | 21% | 18% |

How well the habit tells the lane of the SDC: odds ratio 2.68 [1.80, 3.97] per unit; from the lowest class of the habit to the highest, 15%, 27%, 49%, 67% of the rows are the SDC's.
