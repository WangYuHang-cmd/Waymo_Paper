# External checks on nuPlan and TGSIM

**Status: frozen on 24 December 2026 by the tag `prereg-v1-external` (draft 15). Until then no comparison of cut-ins or of responses between a reference vehicle and other vehicles has been
computed on nuPlan, and none on TGSIM outside the development site** (section 2 says what was looked at). The tag
`prereg-v1-external` holds the plan together with the code and a manifest of the inputs (`prereg/data_manifest_external.json`, checked by
`womdcut/external.py`). Each analysis script is then run once, as section 5 says.

## 1. Purpose

**Terms** (definitions: `prereg/ANALYSIS_PLAN.md`, sections 2, 4 and 5, and deviation D4 in `prereg/DEVIATIONS.md`). The SDC is Waymo's
data-collection vehicle. A cut-in is a lane change into the gap ahead of a follower. H1: drivers begin a cut-in more readily ahead of the
SDC than ahead of human followers. H2: how much the follower slows while the cut-in happens, its mean acceleration from the start to the
crossing of the line minus that over as long a time before. H3: its lowest acceleration in the 3 s after the crossing. H4: the growth of its
time headway in these 3 s. H5: the measure of H2 for human followers when the SDC changes lanes. The confirmation part is the 85% of WOMD's
training segments that were analysed once after that plan was frozen, the development subset the other 15%, the validation split WOMD's own.
H1's bands are 0-5, 5-10, 10-20, 20-40 and over 40 m of lag gap (from the follower's front to the cutter's rear) and below 8, 8-15 and over
15 m/s of the cutter's speed. A vehicle is mined if WOMD lists it as an object of interest, which its interactions decide. An attempt is a
move in which the cutter's body reaches the line or comes over it, completed or not.

The pattern confirmed on the Waymo Open Motion Dataset (WOMD) has four groups of explanations that WOMD cannot separate:
(a) **viewpoint**: the data-collection vehicle (SDC) measures itself exactly and everyone else through its sensors, so events around
it may be seen or measured differently from events between other vehicles. Deviation D4 (post hoc: decided after the results on the
confirmation part and the validation split were known) found that records that end early raise the odds ratio of H1, that the places of
the human followers may raise it, and that most cut-ins counted in junctions are none. It defines a comparison that holds these as equal
as the data allow: the SDC against the human followers beside it, at the same instant and outside junctions, with weights for the records
that end;
(b) **lane**: the SDC may keep to lanes into which drivers cut in more often, whoever drives there (deviation D5: on the confirmation part
they also do so ahead of the human followers 15 to 60 m ahead in its lane, and nothing is shown for the SDC beyond that);
(c) **appearance**: the SDC is visibly a sensor vehicle, whoever drives it;
(d) **behaviour**: the way the SDC drives, automated or not, invites cut-ins and yields to them.

| Dataset | Reference vehicle | Shares with WOMD | Lacks | Informs |
|---|---|---|---|---|
| nuPlan (Motional) | human-driven car with a visible roof-lidar rig that records the data | (a), (c) | an automated driver | whether (a) and (c), with a professional human driver, go with an excess |
| TGSIM (US DOT) | none: every vehicle is filmed from outside | nothing | (a) for every vehicle | how large an excess (a) can create, by degrading the data the way an SDC would see them |

Neither dataset tests H1-H5 on an automated vehicle, and neither is presented as such. nuPlan can show that an excess does not need the
Waymo vehicle. It cannot show that the excess on WOMD does: vehicle, sensors, labels, cities, time of day, the choice of segments and the
drivers all differ, and WOMD mixes manual and automated driving of the SDC without marking them.

## 2. What was seen before the freeze

- **nuPlan, the mini split** (64 logs, 7.2 h; none of them is among the logs analysed below). Documentation, sizes, terms (accepted by an author on
  2026-12-21, before any database or map was downloaded); structure, lane and track checks; single counts for the ego: its opportunity rows, by lane
  and by whether a human follower is beside it at the same instant, the cut-ins ahead of it (43), the events of H2 to H4 with it as follower (37), and
  lane changes in total. Pictures of some of these cut-ins were looked at, and the kinds of lane they used. No cut-in and no response was compared
  between the ego and other followers (the counts of both are on file, so that a crude comparison could be made; none was). The lanes, sides, gaps,
  speeds and places in the ego's rows were compared with those of its neighbours, because the form of the first question depends on them. The analysis
  script ran on mini only with scrambled labels: the ego's rows dropped, and in its place in each segment a human follower drawn at random among those
  that were beside it, with the rows in which they were; for H2 to H5 one event in ten got the label of each kind at random.
- **Comparisons among human followers of mini** were computed with their true labels (in the scrambled runs without the rows of the followers that
  took the ego's place). By the ego's lane against others: the control of deviation D4 gave 0.12 [0.04, 0.37] for completed cut-ins outside junctions
  (4 and 8 cut-ins) and 0.59 [0.23, 1.49] for attempts (15 and 16); the lane model of D5 gave `lane` 0.49 [0.16, 1.52], with attempts 0.75 [0.37,
  1.52] (errors over the days of each vehicle). By their place along the road, by the side of the ego, by the direction of the move, by drive, by
  stretch of road, by single lanes of the map on different days, and by the number of lanes between them and the kerb: these last two comparisons,
  with the exposure of the ego and without its outcomes, and simulated cut-ins on these rows, decided the form of the first question and of its
  standard errors (section 3; `scripts/s57_nuplan_design.py`). In the last review also by how much the ego uses the lane (lanes that it uses against
  lanes beside it 0.97 [0.53, 1.77], attempts 1.04 [0.69, 1.56]; the same without the followers in its own lane more than 15 m from it 0.99 [0.40,
  2.47] and 1.42 [0.78, 2.62]; its share of the lane as a number 1.19 [0.64, 2.22] and 1.26 [0.87, 1.83]; with a second definition of use 0.90 [0.47,
  1.70] and 1.14 [0.76, 1.70]; lanes in which more than half of the rows are its own against all others 0.90 [0.55, 1.49], attempts 1.08 [0.77,
  1.53]), and in the ego's own lane more than 15 m from it against all others (0.89 [0.48, 1.67], attempts 0.94 [0.59, 1.50]). The covariate of other
  days was picked among some 60 definitions (class of lane, lane of the map or distance to the side; within 40 to 150 m or at any distance; other
  dates or other days of a vehicle; cut-ins or attempts; 0.5 to 2 added) by how much each raises the likelihood of the cut-ins ahead of mini's human
  followers: by 5 to 17 for completed cut-ins, the one chosen by 15 (15.5 with the final code). Before that, 24 definitions by class of lane (within
  40 to 400 m, 0.5 to 5 added) were looked at by their coefficients, 1.8 to 5.1 standard errors above 0 for completed cut-ins and 2.9 to 5.3 for
  attempts. A version by class of lane within 60 m was simulated first. Of their responses the scatter was computed, and how far they go together
  within a stretch of road, a drive and a segment.
- **The rule for connectors** (section 3) was fixed after its effect on the count of mini was seen: without neighbours for connectors mini
  held 10 cut-ins ahead of the ego (218 projected to val and test), with them 43 (937), 6 of them in junctions; about 500 will enter the
  first question (Power, below). The first draft of this plan had asked for about 370. The limits of the rule (4.25 m, 30 degrees) were
  taken from WOMD's maps.
- **nuPlan, val and test:** file names and sizes, then the converted segments, whose tables were built but not analysed. The logs of these jobs give
  the numbers of segments, lane changes, opportunity rows, lane-change attempts by how they ended, and vehicles of each part, never by kind of
  vehicle. The table of segments (hours, vehicles, times) was used for the size of the simulated studies, and reviews of this plan counted from it the
  days of each vehicle and the breaks between its drives, and from the other tables the opportunity rows and the vehicles of each segment and city.
  The positions of the recording cars were read, to find where two came near each other (`qc/nuplan_cars_that_met.py`) and, in these reviews, to count
  the stretches of road that they pass (93 in Las Vegas; 99% of the segments there lie on stretches that mini has too, 99.7% on ones passed on two or
  more other dates), and the tracks of such cars as the others detected them, to measure what detection does to a lowest acceleration
  (`scripts/s58_nuplan_errors.py`). For lane changes between human-driven cars, selected as the events of H3 are (also by the gap), their number
  (about 6,700), the distance of the follower from the ego and its speed were tabulated, to size the effect of detection on H3 (section 3). The form
  of the correction of H3 and its classes were chosen on the cars seen twice and on the tracks of human-driven cars of mini. The check of section 5,
  step 2, reads all of these tables without the ego's events and shows only how many parts it read.
- **TGSIM.** All five sites: loading, row counts, lane geometry, sizes of the vehicle boxes by run. The development site 6a6e-vfvi
  (I-90/I-94 moving): everything in section 4; its results (`results/external/dev/tgsim_bench.json`) were known when the statements
  below were chosen. From published server-side aggregates, a rough count of human lane entries ahead of the ACC cars on I-294
  (16-36 within 40-150 m) and 420 human lane changes there.
- **WOMD.** Everything of the confirmation part and the validation split (docs/CONFIRMATION.md, docs/VALIDATION.md), with the results of
  deviations D4 and V2 (docs/LIKE_FOR_LIKE.md): main comparison 1.33 [1.04, 1.69] on the confirmation part (log odds ratio 0.2816, standard
  error 0.1236; 154 cut-ins ahead of the SDC and 159 ahead of a human beside it) and 1.04 [0.63, 1.72] on the validation split; the same
  against the humans beside it with the followers at all places along the road in one model (`by_place`) 1.33 [1.13, 1.58] and 1.44 [1.02,
  2.03]; with junctions 1.02 [0.84, 1.23]; the control without the SDC, its lane against other lanes, 1.74 [1.27, 2.39] on the
  confirmation part, 1.16 [0.59, 2.26] on the validation split and 0.80 [0.31, 2.03] on the development subset; and, since 24 December, the
  lane model of deviations D5 (confirmation part) and V3 (validation split): `lane` 1.52 [1.19, 1.94] and 1.24 [0.72, 2.12],
  `beyond_the_lane` 0.88 [0.64, 1.21] and 1.00 [0.50, 1.98]; with the number of lanes to the kerb held constant the main comparison 1.32
  [1.04, 1.68] and 0.96 [0.59, 1.57], and `by_place` 1.35 [1.14, 1.60] and 1.42 [1.00, 2.02]. The repeatability of tracks was estimated on 64
  pairs of overlapping development segments (results/external/womd_repeatability.json).

## 3. nuPlan: a human-driven sensor vehicle

**Data.** v1.1, splits val and test, without the 20 logs that mini also contains (`prereg/nuplan_logs_in_mini.json`): 2,710 logs of 274
drives, cut into 33,211 segments of 20 s, 183.6 h (Las Vegas 117.5, Singapore 28.9, Pittsburgh 20.9, Boston 16.2). 19 of these drives gave
other logs to mini; what was computed on mini is said in section 2. Nearly all of the information comes from Las Vegas: 96% of the
opportunity rows of val and test, and on mini 99% of the instants with a cutter for both the ego and a human beside it and all 43 cut-ins
ahead of the ego. There val and test cover seven days (25 May to 24 July 2021), 106 drives and 12 vehicles, which pass the same streets
again and again. The result is one about this fleet in Las Vegas and is worded so, in the abstract too. nuPlan's train split (981 h, 647 h
of them in Las Vegas) is not used. It will not be added after the run, whatever the first question gives.

**Adapter.** `womdcut/nuplan.py`, ADAPTER_VERSION 2; its docstring is the definition (20 s segments at 10 Hz, ego box centre from the rear
axle, vehicles from the released boxes, lanes and lane connectors). nuPlan's connectors, the lanes inside junctions, have no neighbours of
their own. As on WOMD's maps, connectors that run side by side are neighbours where they are less than 4.25 m apart
(`scripts/s60_nuplan_ingest.py --connector-neighbours`), and only connectors that turn by 30 degrees or more are marked as junction lanes;
the rule was checked on WOMD's own maps (`qc/nuplan_structure.py`, block `m5_on_womd`). Connectors that fan out of one lane or merge into
one are not neighbours here, while WOMD's maps list such lanes. On mini 3% of the opportunity rows are in junctions, against 18% on WOMD, so
the comparisons with junctions do not ask the same question on the two datasets. nuPlan gives a vehicle that was lost a new id: no track of
mini has a gap inside, so WOMD's bridging of gaps under 1 s has nothing to bridge here, and the weights below allow for these losses as
well.

### First question: do drivers cut in more ahead of the ego than ahead of the human drivers beside it?

**Rows.** Those of the main comparison of deviation D4 (`womdcut/like_for_like.py`), with the ego in the place of the SDC: the rows of H1
(human cutters, follower fully behind, cutter within 60 m of the ego) outside junctions whose cutter is expected to be within 60 m of the ego
3.5 s later. nuPlan segments are cut from continuous logs without regard to interactions, so no vehicle is mined.

**Why the lane is held constant.** D4 sets the reference vehicle against its neighbours, who are by definition in other lanes. On WOMD that
does little harm. The SDC and its neighbours are not spread alike over the lanes there either (23%, 29%, 36% and 12% of the SDC's rows with
0, 1, 2 and 3 or more lanes between it and the kerb against 18%, 36%, 27% and 18%, development subset), but the effects nearly cancel: with
the lane odds given below and no effect of the SDC, D4's comparison would give 0.99 (1.05 if the odds of the lanes differ beside the SDC and
farther along the road; `qc/external_side_numbers.py`). On nuPlan it does harm, because the ego keeps near the kerb: on mini 26%, 56%, 18%
and 0% of its rows at the instants with a human beside it had 0, 1, 2 and 3 or more lanes to the kerb, against 12%, 17%, 38% and 33% of its
neighbours'. And drivers cut in more often there, whoever drives: among human followers alone (186 cut-ins in 35 drives) the odds against
two lanes to the kerb were 3.70 [2.11, 6.50] in the lane next to the kerb, 1.87 [1.13, 3.11] with one lane in between and 1.87 [1.12, 3.12]
with three or more. With these odds and no effect of the ego, D4's comparison would give 1.28 on nuPlan (1.43 if the odds of the lanes
differ beside the ego and farther along the road, as mini suggests).

**Estimate.** `womdcut/beside.py`, estimator "along_the_road, lanes by place and other days" (`scripts/s62_nuplan_h1.py`): a conditional
logit within segment and instant over all human followers that drive with the ego, with H1's bands of the lag gap and of the cutter's speed,
the place of the follower along the road (beside the ego; in its lane within 15 m; behind and ahead by distance) and two covariates of the
lane that the cutter enters:
- the number of lanes between it and the kerb (0, 1, 2, 3 or more; to the right, in Singapore to the left), with odds of their own for the
  ego and the followers beside it and for all other followers;
- how often drivers entered that very lane of the map on other days: the logarithm of the number of cut-ins into it ahead of human followers
  on all other dates, one added, over the number that the model without this covariate predicts for them, one added, with one coefficient.
  Counted are the cut-ins at the instants that enter this model, each with its weight (for attempts, the attempts). Drivers like single
  lanes more or less than their place on the road says, on every day, and the ego passes the same streets again and again. No cut-in ahead
  of the ego is counted here, and none of the same date, on which another recording car may have seen the same cut-in. The model that
  predicts the numbers is fitted to all cut-ins, those ahead of the ego and those of the same date among them; in simulated studies this
  moved the log odds ratio by about 0.02 at most.

The odds ratio is that of the ego against the human followers beside it (same direction, centre 1.5 m or more to the side and within 15 m
along the ego's heading) in like lanes. Every completed cut-in is weighted for the records that end early, with curves estimated on nuPlan. A
row whose lane the map does not have is left out.

The standard error of the log odds ratio allows for cut-ins that go together within a day of one vehicle, which one operator may have driven all day
(68 such days, 36 of them in Las Vegas; the date is that of the city), and for cut-ins that go together at one stretch of road, a square of 250 m by
250 m together with one of four directions of travel; a segment belongs to the stretch where the ego is in its middle. Its square is the variance over
the days plus that over the stretches less that over both at once (Cameron, Gelbach and Miller 2011), each by the jackknife, with every unit left out
by one Newton step, because few units hold much of the information, and never less than that over either alone (MacKinnon, Nielsen and Webb, arXiv
2406.08880v4 and 2406.00650v2). A unit that is left out is also left out of the covariate of other days, which is made of the cut-ins of all units (to
first order, `womdcut/beside.py`). With that covariate held as it is the standard error was about a tenth smaller than the scatter of the estimates in
simulated studies with a true odds ratio of 1. The errors over days and over stretches are computed once more by complete refits, as a check that is
reported. Errors over the days alone would be too small, because the days share their streets. Intervals and p-values of both questions use Student's
t distribution with one degree of freedom less than there are units, of the kind with fewer units, that tell of any coefficient of the model, as these
authors recommend with this error; for logit models with the conventional error over clusters they find that the normal distribution "always makes
matters even worse". WOMD's own intervals, over thousands of segments, keep the normal distribution. In a ratio to WOMD, or a difference from it, the
degrees of freedom are those of Welch and Satterthwaite.

The form was chosen on mini without the ego's outcomes, among the six of `womdcut/beside.py` (ESTIMATORS), after first simulated studies; those
described under Power were run afterwards and confirm it: with lanes that count differently along the road and are liked for themselves it is centred
at the true value and scatters least. WOMD's counterpart is `by_place` on the confirmation part, 1.33 [1.13, 1.58]: the same rows, places and weights
without the lanes. It was fixed before the lanes to the kerb were known to make no difference on WOMD (1.33 without them and 1.35 with them on the
confirmation part, 1.44 and 1.42 on the validation split). The cut-ins of other days cannot be used there: WOMD's files give no dates, and a lane has
no common name in them. Its standard error is over segments, although they pass the same streets again and again too: by the shapes of their lanes,
which are the same wherever a lane is shown, a segment of the confirmation part shares its square of 250 m and its direction with 58 others of that
part on average. On the development subset, where a segment shares them with only 10 others, the error over such stretches is 0.98 times that over
segments (attempts 0.92), which does not tell how large it is on the confirmation part. Should an analysis of the confirmation part with errors over
such stretches, proposed as deviation D6, give a larger one, the ratio to WOMD's counterpart is given with that one too.

**Decision, N1** (one two-sided test at the level 0.05, the rule of deviation D4): the odds ratio of nuPlan equals 1. "Difference" if p <
0.05; "equivalent" if not and the 90% interval lies inside 0.80-1.25; "inconclusive" otherwise. The **ratio to WOMD's counterpart**, and to
the mean of its two samples (confirmation part and validation split, weighted by their precision: 1.35 [1.16, 1.58]), is an estimate with a
95% interval, not a test, and "not different from WOMD" is not used as a finding. In the table, WOMD's estimate is this counterpart on the
confirmation part, 1.33.

**Reading, fixed in advance**

| N1 | Reading in the paper |
|---|---|
| difference, above 1 | an excess also appears ahead of a sensor vehicle that a professional drives by hand, beyond what the place of its lane on the road and the cut-ins there on other days explain, so it needs neither the Waymo vehicle nor an automated driver. The look, what is left of the viewpoint or of a liking for the lanes that it uses, the way professionals drive or the labels can produce it. The excess on WOMD no longer counts as evidence about the Waymo vehicle in particular, in the abstract too |
| difference, below 1 | fewer cut-ins ahead of the ego than ahead of human drivers beside it in like lanes. Being a sensor vehicle is not enough to draw cut-ins; an effect of the look or the viewpoint that the way the operators drive outweighs is not excluded |
| equivalent | no excess of a relevant size ahead of this vehicle. Its look, the viewpoint and professional driving together do not produce one here, though the last may cancel the others. Whether the Waymo vehicle has more is told only by the ratio to WOMD and its interval |
| inconclusive, 95% interval below WOMD's estimate | no excess shown. The 95% interval leaves out one as large as the estimate from WOMD, taken as exact; whether the two samples differ is told only by their ratio and its interval. This neither supports nor refutes that any sensor vehicle draws such an excess |
| inconclusive, 95% interval holds WOMD's estimate | undecided. The 95% interval holds both no excess and one as large as the estimate from WOMD |
| not a difference above 1, while the estimate without the cut-ins of other days is one (by the same rule); this row goes before the others | undecided. The odds are higher ahead of the ego than beside it in lanes of the same place on the road, but this is not shown once the cut-ins into its lane on other days are held constant. These data do not tell whether drivers like its lanes or the ego draws them there, and N1 is not read as the absence of an excess |
| no estimate | undecided. The fit gave no estimate |

If N1 is a difference and the 90% interval lies inside 0.80-1.25, the paper adds: "The difference is smaller than the smallest one that the
plan of WOMD calls relevant".

**What the cut-ins of other days cannot tell.** Every cut-in that this covariate counts was seen from the ego, and the ego keeps to its lanes. By the
last review of this plan, from which the numbers of this paragraph come, on mini 91% of the rows of the ego and of the followers beside it in its
lanes on other dates are its own, against 5% in the lanes of those beside it, and about seven in ten of the human cut-ins that the model expects in
its lanes on other dates are ahead of followers in its own lane more than 15 m from it. The covariate therefore cannot tell a lane that drivers like
from one into which the ego draws them, also ahead of the vehicles around it, and a part of such an effect is taken out of the ego's own. In simulated
studies a true 1.33 came out as 1.25 if the ego made cut-ins 1.74 times as frequent ahead of the followers 15 to 40 m ahead of it in its lane, as
large as the control of deviation D4 on WOMD's confirmation part, and as 1.13 if also ahead of those as far behind it. This goes towards no excess.
The reverse holds as well: if cut-ins ahead of the followers in its own lane were a fifth rarer, or were seen that much less often, a true 1 would
come out as 1.08. The estimate without the cut-ins of other days (secondary, 2) does not have this fault but the opposite one: a liking for the lanes
that the ego uses counts as an effect of the ego. The covariate takes out about 62% of that (49% to 69% with single lanes that differ by 0.6 to 1.2):
a true 1 would come out as 1.08 where the estimate without it would be 1.23, and as 1.23 where it would be 1.73. Hence the row of the table for the
case in which the two disagree; with a true 1 and neither fault it applied in 3 of 100 simulated studies. WOMD's counterpart has no such covariate, so
the ratio to it is given for the estimate without it, too.

**What else goes into it.** nuPlan's web page says that its operators were told to drive "safely, confidently and assertively"; its paper
says "to use a natural driving style and drive safely" (arXiv 2403.04133). Both say that they drove by hand towards a goal; the paper adds
that routes were known beforehand, for example between hotels and casinos in Las Vegas. An assertive driver may be cut in on less than the
average human follower, and one who slows down near a goal more, so the way they drive may hide an effect of the look or the viewpoint or
add to it. The cities, roads and label pipelines differ too. WOMD's segments were selected for interactions; no selection for interactions
is documented for nuPlan, whose splits were balanced across days, cities and driving scenarios and which leaves out night and heavy rain.
This is said wherever N1 is read.

**Power.** `scripts/s57_nuplan_design.py` (`results/external/nuplan_design.json`) simulated studies of the size of val and test in Las Vegas
(117.5 h; 106 drives on 36 days of 12 vehicles, seven dates) on the rows of mini, with the lane odds of its human followers, drives that
differ in how often anybody cuts in (standard deviation 0.7 of the log rate, an assumption that hardly matters), cut-ins as frequent as on
mini, and odds of its own for every single lane. How much single lanes differ was taken from mini's human followers: there the covariate of
other days raises the log likelihood by 15.5 for completed cut-ins and by 18.6 for attempts, against 1.0 and 1.0 by chance, and log odds of
single lanes with a standard deviation of 0.9 raise it by 10.6 and 25.3. The studies pass the streets of mini again and again, as val and
test do. Mini shows no bias from this liking but cannot exclude a moderate one: if drivers liked every lane as the cut-ins of the other days
say and the ego had no effect, the estimate would be 0.98 without the covariate and 0.97 with it (attempts: 1.01 and
0.98), but in simulated samples of the size of mini (last review) this calculation gives only 1.10 (1.14) where the true value without the covariate
is 1.76.

With about 500 cut-ins ahead of the ego that enter this question (drawn without an effect of it), 840 ahead of the followers beside it and 3,340
elsewhere the standard error is 0.101 (scatter of the estimates 0.100), with up to 35 degrees of freedom. A true odds ratio of 1.33 comes out as a
difference in 83% of the studies, one of 0.75 in 79%, one of 1.2 in 44% and one of 1.1 in 15%; a true 1 ends as "equivalent" in 38%. The 95% interval
holds the truth in 96% of the 2,400 studies of this kind (six true odds ratios), and a true 1 comes out as a difference in 6.5% of its 400 studies.
(Each share for one case comes from 400 studies: one near 90% has a standard error of 1.5 points, one near 50% of 2.5.) Without the covariate of other
days the standard error would be 0.136, 1.33 would be found in 52% and a true 1 end as "equivalent" in 8%. Were lanes liked by their place alone, the
standard error would be 0.080 with and without the covariate. With single lanes that differ by 0.6 or 1.2 in place of 0.9 it is 0.092 and 0.112, and
with cut-ins as rare as on WOMD 0.124 (1.33 found in 66%, 1 "equivalent" in 17%). If drivers like classes of lane by squares of 62.5 m, by quarter of
the compass, not single lanes (standard deviation 0.75, with which, by a calculation in the reviews of this plan, cut-ins of different drives within
60 m of each other go to the same class about as often as on mini), it is 0.103 (1.33 found in 78%, 1 "equivalent" in 38%; the interval holds a true 1
in 97%). A true ratio at the bound, 1.25, is called "equivalent" in 3%, against at most 5% by the rule. If the effect of the ego differs between the
days of a vehicle (standard deviation 0.5 of the log odds ratio, with odds ratios of 1 on average over the cut-ins), the standard error is 0.141 and
the interval holds this average in 93%: the first question is about the average over cut-ins, not about the typical drive.

### Second question: do the responses of H2 to H4 come out for the ego as well?

H2, H3 and H4 with the models of `scripts/s50_confirmatory.py`: the ego against human followers after a cut-in. Standard errors are those of the first
question: by the jackknife over the same two kinds of unit, here exact. With made-up responses (830 events ahead of the ego on the real days and
stretches, simulated in the review of this plan) it called a true 0 different in 3 to 6% of the studies, and in 7 to 8% if the ego's effect differed
from stretch to stretch (standard deviation 0.2 m/s²) or both from day to day and from stretch to stretch (0.15 m/s² each). A question of its own,
with Holm's correction over the three two-sided tests at the level 0.05; none between the two questions. "Equivalent" if not different and the 90%
interval lies inside 0.10 m/s² (H2, H3) or 0.10 s (H4) to either side of 0, as for WOMD. On nuPlan as on WOMD one vehicle measures itself and the
others are tracked, and here a professional drives it. The difference from WOMD's estimate is given with its interval, for H3 in both versions
(below); it is not read as an effect of automated driving. The 37 events of this kind on mini project to about 830 in val and test (580 to 1,140 from
the chance of the count alone; 614 on WOMD's confirmation part). Fewer enter the models, on WOMD 498, 545 and 187 for H2, H3 and H4. By a review's
scaling of the scrambled run on mini the standard error is 0.03 or less for H2 and H3 and about 0.05 s for H4, which needs a follower faster than 5
m/s. With these errors a true 0 ends as "equivalent" in about 90% of the cases for H2 and H3. For H4, whose error is a rough guess (0.045 to 0.065 s),
it does so in 26% at 0.05 s and in 42% at best, so that "inconclusive" is the expected end of no effect there. A difference of WOMD's size is found in
about 86%, 71% and 61% at the strictest step of Holm's correction.

| Outcome (each of H2, H3, H4) | Reading in the paper |
|---|---|
| difference with WOMD's sign (H2 and H3 below 0, H4 above) | a recording vehicle that a professional drives by hand shows it too, so it needs neither the Waymo vehicle nor an automated driver. The abstract and the conclusion no longer give it as something particular to the Waymo vehicle |
| difference with the other sign | the recording vehicle differs from the others in the other direction. Being a recording vehicle with a professional driver does not produce the difference found on WOMD here |
| equivalent, 95% interval without WOMD's estimate | no difference of a relevant size, and the 95% interval leaves out the estimate from WOMD, taken as exact. Being a recording vehicle with a professional driver does not produce the difference found on WOMD here |
| equivalent, 95% interval with WOMD's estimate | no difference as large as the bound. The 95% interval also holds the estimate from WOMD, so these data do not tell whether being a recording vehicle with a professional driver produces the difference found there |
| inconclusive | undecided; no statement |

**Detection and H3.** The ego's track is exact, those of the others are detections, and noise lowers a lowest acceleration, the measure of
H3. How much was measured on nuPlan itself: several of its cars recorded in one city at the same time, and 22 of them were detected by
others, the same car at the same time measured twice (3,501 pairs of segments, 2,699 of them with moving cars;
`scripts/s58_nuplan_errors.py`, `results/external/nuplan_cars_seen_twice.json`). By detection the lowest acceleration in 3 s of a car faster
than 0.5 m/s came out lower by 0.09 m/s² on average: by 0.02 within 15 m, by 0.04, 0.13 and 0.16 at 15 to 30, 30 to 45 and 45 to 60 m and by
0.24 beyond, more for cars that came the other way or crossed (0.23) than for those that drove the same way (0.05), and less for cars that
braked (0.03 below -1 m/s²) than for those that did not (0.10). It depends most of all on how rough the detected track is: on its
acceleration by the kernel of 0.25 s less that by the one of 0.5 s (`womdcut/kinematics.py`), root mean square over the 3 s. Below 0.2 m/s²
of roughness the change is at most 0.02, above 1 m/s² it is 0.68. Predicted from the other half of the pairs by roughness and direction
alone, it comes out at 0.04, 0.06, 0.13, 0.16 and 0.19 in the five bands of distance. The tracks of mini's human followers are 1.20 [1.10,
1.30] times as rough as those of recording cars at like places and speeds. Detection would thus make the ego and human followers who brake
alike differ by 0.11 to 0.16 m/s², more than WOMD's estimate of H3 (-0.09) and than the bound (`qc/nuplan_detection_check.py`).

H3 is therefore decided with the ego's values as they would have come out, had it been detected like the others (`womdcut/seen_twice.py`): to each is
added the mean change of cars seen twice that braked as hard (the 25 windows next below and the 25 next above) and whose detected track was as rough
(nine classes) and went the same way as the detecting car or not, averaged over the tracks of the human followers of its speed (below 0.5, 0.5 to 6,
above 6 m/s). This takes a track of the same roughness to be lowered as much, whoever drives. `qc/nuplan_detection_check.py` tests it on followers
with a known answer, made of the cars seen twice, with driving 1 to 1.6 times as lively and errors of detection 0.9 to 1.3 times as large. Between
groups that brake alike the correction left -0.016 to +0.017 m/s² in these 15 cases, and -0.012 to +0.010 in the six with errors 1.1 and 1.2 times as
large, the ones most like mini's followers, against a standard error of about 0.03. By classes of distance, direction and speed in place of the
roughness it would have left -0.033 to +0.048. The change is taken as known; its own standard error is about 0.004 m/s² (0.003 over pairs of drives;
0.012 from the choice of mini's 268 human followers, which is 0.002 for the some 6,700 of val and test). The corrected H3 is also the one in Holm's
correction.

Why H3 is corrected here and not on WOMD: without the correction an exact track would be set against noisy ones. The correction was measured
on the same cars recorded twice, whatever they were doing, and fixed before any response of the ego was looked at. It lowers the ego's
values and so moves H3 towards WOMD's sign, that is, towards the reading that costs the paper its claim. WOMD has no such cars, and there
the noise works against the finding, by about 0.03 m/s² with the errors of the bench in section 4. H3 by the ego's own track, as on WOMD, is
given beside the corrected one, and the difference from WOMD's estimate for both. Neither difference is clean: detection raises "ego minus
human" by about 0.14 m/s² on nuPlan and by about 0.03 on WOMD. The two versions of H3 are expected to lead to different rows of the table.
Where they do, the paper adds: "By the ego's own exact track the outcome is another one, so here the noise of detected tracks is as large as
the effect in question". H2 is a mean and has no such bias (0.002 m/s² on the same cars). H4, a difference of headways, should have none
(some 0.001 to 0.002 s, worked out from the offsets and speeds of these cars). In item 8 below H3 is by the ego's own track, which detection alone
raises by about 0.04 to 0.09, 0.07 to 0.09 and 0.12 to 0.14 m/s² against the followers within 15, 30 and 45 m (by their places and by the
roughness of their tracks), so a trend over the three limits is not read as behaviour.

### Secondary (no correction for multiple tests, labelled as such)

In each version of the first question the model and the covariate of other days are computed again from the rows that are left, for attempts
from the attempts.

An odds ratio that rests on fewer than 15 cut-ins ahead of one of the kinds of follower that it compares is given as numbers of cut-ins only. The
standard errors are those of the first question in 1 to 4, those of the second for H5, and over the days of each vehicle alone, as in the scripts of
WOMD by the sandwich (H1's own estimator in 6: by a bootstrap with 2,000 draws) and with the normal distribution, in 5, in 6 and in 8 near the ego.
1. Attempts in place of completed cut-ins in the first question, read by the rule of N1 and given beside it whatever N1 gives. If the two
   disagree, N1 decides.
2. The first question by each of the six estimators of `womdcut/beside.py`: without the cut-ins of other days, without the lanes, and from
   the instants with a human beside the ego alone. The one from these instants and without the lanes is D4's main comparison. Each with its
   ratio to WOMD's where that exists.
3. The first question taken apart: by the cutter's speed and by the lag gap; with followers of a car's length (4 to 6 m) alone; the largest changes
   from leaving out one day of a vehicle and one stretch of road; the lanes, speeds and gaps ahead of the ego and of those beside it at the instants
   with a cut-in or an attempt in front of the ego or of any human follower that drives with it, with errors over the days of each vehicle alone
   (these instants are chosen by the outcome, so the numbers are not comparable with the shares of lanes above, which are over all instants with
   both). Without the segments in which two recording cars met: several drove in one city at the same time; in 14% of the segments (20% in Las Vegas)
   another one came within 60 m of the ego, in 7% within 15 m, and it is then among the human-driven vehicles, and one cut-in can be in two drives
   (`prereg/nuplan_cars_that_met.json`; the numbers for Las Vegas in this item were counted in reviews). And with errors over the drives in place of
   the days, those of such cars taken as one, with the number of clusters that remain (23 in Las Vegas, one of them with 19% of the segments there, so
   that this error is itself uncertain). With the lateness of the released boxes corrected: against the ego's poses they come 0.027 s late for
   detected recording cars that went the same way and 0.037 s for the others (`scripts/s58_nuplan_errors.py`), so that at 10 m/s the gap behind a
   cutter comes out 0.3 m too short ahead of the ego and not between two other cars (on WOMD's development subset a delay of 0.03 s raises an odds
   ratio of 1 to 1.008, `qc/external_side_numbers.py`); here 0.03 s times the cutter's speed is added to the ego's lag gaps before the bands are
   formed. And with how the follower drives at that instant held constant, for completed cut-ins and attempts, by N1's estimator, by the same without
   the cut-ins of other days and by D4's main comparison: first the speeds, the cutter's own, and the follower's less the cutter's with one slope
   where the follower is faster and one where it is slower; then the speeds and the room from the follower to the vehicle ahead of it, by the
   distance, by its log, and by whether nobody is on record within 100 m. Each comes with its ratio to the estimate without them and the error of that
   ratio (a jackknife over the days of each vehicle and one over the stretches of road, the larger of the two; its interval by Student's t with the
   degrees of freedom of the estimate with them held). Drivers who pass a slower vehicle move in ahead of it, whoever drives it, and the bands hold
   only the gap and the cutter's speed; and a vehicle that wants to drive slower has more room ahead of it, into which drivers move. In simulated
   traffic in which nobody knows the reference vehicle, one that wants to drive 10% slower than the others has an odds ratio of 1.86 by D4's main
   comparison and of 1.50 with the followers along the road; at equal speeds 1.46 and 1.26 are left, at equal speeds and room 0.99 and 0.96
   (`scripts/s66_slower_simulation.py`, `results/dev/slower_simulation.json`; neither of the two holds the lane constant, as N1 does, and an ordinary
   vehicle has 0.91 and 0.84 there, 0.96 and 0.91 at equal speeds and room). So the version with the room is the one that is read, and only for a fall
   of the odds ratio: holding the room can also make an excess. Around a vehicle that keeps to the lane that drivers enter most, and that nobody
   knows, the two odds ratios are 1.03 and 0.98 as they are and 1.28 and 1.24 with speeds and room held, so nothing is read from an excess that is
   left with them held. Nor does a fall show that they are behind the excess: around a vehicle that keeps a headway of 2.0 s, against 1.2 s on
   average, the two go from 0.81 and 0.65 to 0.53 and 0.56, although its driving makes no excess. How a vehicle is driven belongs to what N1 asks
   about, so N1 itself is read without them. If N1 is a difference above 1 and the ratio of the estimate at equal speeds and room to it lies below 1
   (95% interval), the paper adds that the speed at which the vehicle is driven and the room ahead of it may account for a part of the excess or for
   all of it, whether or not the estimate with them held is above 1; otherwise it gives the numbers without that sentence. The speeds were added after
   a review of the paper, the room and what is said of it after a review of deviation D6 and one of this plan, all on 2026-12-24. On WOMD's
   development subset the SDC was 0.9 m/s slower than the vehicles beside it, but had no more room on record ahead of it (32.7 against 36.0 m, a
   difference of -3.3 [-7.7, 1.1]). By the form of N1 its odds ratio went there from 1.30 to 1.21 [0.80, 1.84] with the speeds held (a factor of 0.93
   [0.87, 0.99]) and to 1.22 [0.80, 1.86] with the room as well (0.94 [0.86, 1.02]); by D4's main comparison, from far fewer cut-ins, from 1.28 to
   0.95 [0.51, 1.78] (0.74 [0.54, 1.03]) and to 1.07 [0.55, 2.11] (0.84 [0.51, 1.38]).
4. The first question within each city, with the weights of all cities.
5. The lane model of deviation D5 (`womdcut/lane_match.py`), which asks the same of the ego's own lane: `lane`, a human follower 15 to 60 m
   ahead of the ego in the ego's lane against one in the lane of a vehicle beside it, and `beyond_the_lane`, the ego against a human
   follower in its lane. Read as in D5: `beyond_the_lane` above 1 (95% interval): the lane does not account for all of an excess; otherwise,
   `lane` above 1: nothing is shown to be left for the vehicle beyond its lane; otherwise these data do not tell the two apart. It changes
   nothing in the reading of N1; where it speaks against it the paper says so. Where N1 is not "difference, above 1", no excess of the
   vehicle is read from a ratio to the lane. Each with its ratio to WOMD's (1.52 and 0.88 on the confirmation part).
6. H1 as registered for WOMD, its ratio to WOMD's H1, and all of `womdcut/like_for_like.py` (the steps from there to D4's main comparison;
   with junctions, other limits, all followers, the same cutter, attempts, more covariates, H1's own estimator, the odds by place along the
   road, the ego's lane against other lanes), each with its ratio to WOMD's.
7. How attempts end, by kind of follower; exposure, crude rates and the balance of the rows.
8. H5 (human followers when the ego changes lanes) and its difference from WOMD's estimate; H2 to H5 against the pairs of human-driven
   vehicles whose follower is within 15, 30 and 45 m of the ego.

On the WOMD development subset the script reproduces the estimates of H1 to H5 of `scripts/s50_confirmatory.py`, of the blocks of deviation
D4 and of `scripts/s54_lane_match.py` exactly (`results/external/dev/nuplan_h1_womd_dev.json`). There its standard errors are over drives
alone: for the odds ratios they are 0.97 to 1.06 times those on file, and for H2 to H5 they equal the ones by drive of deviation D2.

## 4. TGSIM: how large an excess can the viewpoint create?

**Idea.** TGSIM films a road from the air or from an overpass. Every vehicle is measured by one method, and nothing sets one car
apart from the others. In the bench a human-driven car, the reference, takes the part of the SDC. The same 20 s are analysed twice
by the code of the WOMD analyses: as filmed, and as the reference would have recorded them. **B** is the odds ratio of the second
analysis over that of the first: the factor that the viewpoint alone puts on an odds ratio. The bench says nothing about look or
driving, because the reference is an ordinary car.

**Data.** Five highway sites; a run is used if `tgsim.usable()` accepts it, from the road files alone: positions within 0.6 m
(spread) of the centrelines of their lanes, and a lane spacing within 10% of 12 ft, so that the images hold still and are to scale.

| Site | Runs used | Not used |
|---|---|---|
| 6a6e-vfvi, I-90/I-94 moving (development) | 1-4 | |
| 7zjf-a4zf, I-294 L1 | 1, 3, 7, 8, 9, 11, 18, 19, 20, 21 | |
| tpsq-zrwa, I-294 L2 | 5, 23, 28, 29, 30, 31, 33, 36, 38, 41, 42 | 35 (spacing 4.03 m) |
| 9uas-hf8b, I-90/I-94 stationary | 4 | 1, 2, 6 (spread; 2 also the spacing), 3 and 5 (spacing 4.03 and 3.02 m) |
| 97n2-kuqi, I-395 | none | 1 (spacing 4.23 m) |

Runs that are out of scale are not rescaled. The size of the cars cannot confirm a factor: the released boxes end at 6.0 m, or have
one length for all cars (I-395). The main result comes from the 22 unseen runs, which hold 1.17 times the rows of the development
site. The development site alone and all sites together are reported beside it.

**Scenes** (`womdcut/window_design.py`, `womdcut/tgsim.py`). For each human-driven car, at most 2,500 per site, one window of 20 s drawn at random,
and one more around every lane change into the gap directly ahead of it (up to 60 m), with weights that make the sample as good as one drawn at
random. Rows with one of the project's automated cars, with interpolated, displaced or stray positions or with a lane number that changes for 2 s at
most are left out in all views alike. Seed 20261221.

**Views** (`womdcut/vantage.py`; the constants are in its docstring, the rates in `results/external/dev/vantage_calibration.json`
and `results/external/womd_repeatability.json`, both in the manifest)

| View | What the reference records | Draws |
|---|---|---|
| `complete` | everything that was filmed | 1 |
| `range` | vehicles within 78 m | 1 |
| **`womd`** | the same with errors of position and length that grow with distance, and with records that break off, come back or start late as often as those of WOMD's development segments, by distance | 5 |
| `published` | the same errors, boxes missed at the highest published rate, vehicles hidden behind others | 5 |

**`womd` decides**, because its losses are those of WOMD's own records. `published` is a harsher case. Its odds ratios are reported beside those of
`womd` in every table and sentence, and decide nothing. The responses (T3, T4) are measured in `womd` alone, in its first draw. By the calculation of
a review the length of the records alone would turn an odds ratio of 1 into 1.06 in `womd`, 1.08 to 1.09 on the development subset of WOMD (followers
that drive with the SDC, outside junctions) and 1.19 in `published`.

**Estimates.** Per view, the comparisons of deviation D4 by the same code: H1's estimator without weights ("registered"), and the main
comparison, the reference against the human-driven vehicles beside it at the same instant, weighted for records that end early. Intervals:
for the odds ratios behind the statements, their B, H2 and H3, the estimate is computed again without each block of 60, 120 and 180 s; the
length with the widest interval counts; t distribution with blocks - 1 degrees of freedom. The other comparisons use the first-order form of
the same. The sites are taken as they are, so no interval covers other roads.

**Statements**, one-sided, each against the WOMD estimate that it protects (confirmation part). False means "not shown".

| | True if | Sentence if true (view `womd`) |
|---|---|---|
| T1 | H1's estimator among the followers that drive with the SDC outside junctions, 1.755 [1.526, 2.018], divided by B(registered), has its lower 95% limit above 1 | losses and errors like those of WOMD's records do not by themselves produce the registered odds ratio among vehicles that drive with the SDC |
| T2 | the upper 95% limit of B(main comparison) is below the odds ratio of the main comparison, 1.325 | nor that of the main comparison |
| T3, T4 | the 95% interval of the difference "reference - human" that measurement alone creates in `response` (H2) and in `f_min_after` (H3) ends before the estimate, -0.106 and -0.090 m/s², seen from 0 | nor the differences of H2 and H3 |

If a statement is false in `womd`, the paper says that the viewpoint may account for the result in question; for T2 the abstract says so too. If
`published` gives another answer than `womd` on T1 or T2, the same sentence says so. TGSIM has one direction of travel and no junctions, so T1 uses
the followers that TGSIM has; the inflation of H1 over all followers and roads is larger (from the loss of records alone 1.25, outside junctions 1.32;
`prereg/DEVIATIONS.md`, D4).

**Known from the development site.** B(registered) is 1.12 [0.96, 1.31] in `womd` and 1.48 [1.15, 1.91] in `published`; B(main comparison) 0.93 [0.76,
1.13] and 1.00 [0.77, 1.30]; measurement creates -0.008 [-0.024, 0.008] m/s² in H2 and +0.032 [0.013, 0.052] m/s² in H3. There all statements are true
in `womd`, and T1 is false in `published`. With errors of the same size on the unseen runs, T1 comes out true if B(registered) is below about 1.4, and
T2 if B(main comparison) is below about 1.09. Few blocks carry the variance (by a review's count B(main comparison) rests on the equivalent of 4.6 of
11), so these intervals are still somewhat too narrow.

**Boxes.** The released boxes of small vehicles are larger on the unseen sites (I-294: 2.67 m wide, medians 5.6 to 6.0 m long) than on the development
site (2.0 m, 4.8 to 5.1 m) and are used as released. In a trial during the reviews, with boxes of that size, development windows lost 5% of their rows
in `womd` and 32% in `published`, where larger vehicles hide more; `complete` and `womd` showed about 20% more attempts, because a wider car touches
the line earlier. `published` is therefore harsher on the unseen sites than on the development site.

**Descriptive, without statements.** The other comparisons of D4 (all followers, the same cutter, attempts, places ahead and behind, the reference's
lane against other lanes); all of it for windows that are filmed far enough ahead and behind; for the random windows alone H1's estimator, the main
comparison, also for attempts, and all followers; whether cut-ins are credited to the right follower. For completed cut-ins the lane control rests on
some 20 events a side in `womd` and decides nothing.

**Limits.** (1) The losses of `womd` depend on distance only. WOMD loses cutters ahead of human followers somewhat more often than
ahead of the SDC at equal distance; on the development subset the length of the records alone gives 1.02 for the SDC against the
followers beside it. `womd` lacks this, `published` overstates it. (2) Highway traffic in one direction. No factor B is used to correct
a WOMD estimate for city streets. (3) No wording such as "free of bias" or "removed": the bench shows how large an effect of recording
is in simulated views, not that none is left in WOMD.

## 5. Procedure

1. Adapters, tests and structure checks (nuPlan mini, the TGSIM development site, WOMD development segments).
2. Download and conversion of val and test, log by log; tables of events, opportunities, attempts and records by scripts/s20, s22 and s25, and of the
   recording cars that others detected by scripts/s58. No lane change, gap or response of the ego is analysed on them before the tag; what was read is
   in section 2. One check reads the parts and measures the lane changes behind H2 to H5 the way the analysis does (`scripts/s62_nuplan_h1.py
   --check`), with the ego's rows and events dropped, to find errors that only these tables can cause; it estimates nothing but the weights of lost
   records and prints how many parts were read (342 on 2026-12-24). The manifest holds the hash of every file that the scripts read.
3. Analysis scripts `scripts/s62_nuplan_h1.py` and `scripts/s63_tgsim_bench.py`, tested on synthetic data, on the TGSIM development
   site, on the WOMD development subset and, with scrambled labels, on nuPlan mini.
4. Independent review of plan and code. The result of deviation D5 on WOMD's confirmation part is among the inputs (`womdcut/external.py`). The cars
   seen twice (s58), the simulated studies (s57) and the dry run of s63 again from a clean commit. After these only the text of a reading in
   `womdcut/nuplan_h1.py` changed and, for the room in item 3 of the secondary analyses, `womdcut/beside.py` and s62 (with s66 added); a short run of
   s57 gives the same output before and after. The dry runs of s62 are from this state, and every number that the ones before had is the same; after
   them nothing in `scripts/` and `womdcut/` changed but s66, by three more cases (`figs/`, which only turns result files into numbers and tables, is
   not part of the analysis). A trial of the final mode on stand-in tables; manifest (`scripts/s64_external_manifest.py`); tag `prereg-v1-external`,
   set and pushed before the first start.
5. One run of each script, that is, until its result file exists (`results/external/nuplan_h1.json`, `results/external/tgsim_bench.json`),
   all starts from one checkout of its own at the tag, where the results are committed at once. Neither script shows or writes an estimate
   before its end. A start that ends without the result file (refused, not started by the queue, stopped for memory, killed, or an error)
   has shown nothing and may be repeated from the same tag, without arguments and with unchanged inputs; s63 is started again until no chunk
   is left. No result file, and no log of a start that ended with status 0, is opened before both scripts have written their results or the
   repair of the other one is committed. Every start that passes the guard is written to `results/external/final_starts.jsonl` and listed in
   `docs/EXTERNAL.md` with how it ended. If an error can only be removed by a change of the code, the change and the error message get an
   entry `X<n>` in `prereg/DEVIATIONS.md`, both committed, before the next start. Such a change concerns memory or the error only, no
   estimand, sample, statistic or setting; the dry runs give the same results with it, and `<name>.X<n>.json` is then the result of the
   script. The guard compares all scripts at once: if the other script has no result yet, it is started with the same id, although nothing
   in it changed, and its result carries the id too. No entry excuses a changed input: if an input turns out to be wrong, the repaired
   inputs get a new manifest and a new tag, `prereg-v2-external`, whose name is set in `womdcut/external.py` in the same commit, before the
   next start, with the reason in `prereg/DEVIATIONS.md`. Once the result file exists the script is not started again; a later change is an
   entry `X<n>`, and its result is reported beside the first one.
6. After the runs the inputs are compared with the manifest again; `docs/EXTERNAL.md` gives the commit of the tag and all results.
