# Replication of the conference results

Target: A. Alhuraish, Y. Wang, H. Zhou, "Cut-In Gap Acceptance Toward Autonomous vs. Human-Driven Vehicles:
Evidence from the Waymo Open Motion Dataset", ITSC 2026 (arXiv:2605.01485). The original code and event
tables are not available, so the detector is rebuilt from the text (`womdcut/replica.py`).

## 1. Protocol (written before any result was computed)

**Data.** WOMD v1.3.1, `training` split (9.1 s windows), shards 0–134, scenarios in which the SDC's stored
speed is at least 5 m/s for at least 50 consecutive steps. This gives 25,870 scenarios; the paper reports
25,906. No prefix of shards and no variant of the speed rule that we tried reproduces 25,906 exactly
(nearest: 25,870 with shards 0–134; 25,920 with shards 0–135 and speeds from position differences).

**Detector.** The eight criteria of the paper's Sec. IV-A on raw stored values, in the frame of the target
vehicle, without a map. The text leaves several choices open (the lateral threshold, when a manoeuvre counts
as complete, how many steps the cutter must first spend in the adjacent lane, how the 25 m proximity is
measured, whether targets must be moving, whose heading defines the frame). `replica.family()` enumerates
392 readings.

**Choosing the centre setting.** The centre is the reading whose *non-outcome* statistics are closest to
the published ones, by the distance

    D = |ln(n_AV / 706)| + |ln(n_HDV / 3172)| + |median duration − 0.60 s| / 0.1 s + |left share − 0.421| / 0.1

where n_AV and n_HDV are the event counts with the SDC and with another vehicle as the target, the duration
is pooled over both groups, and the left share is the share of SDC-targeted events entered from the left
(the paper: 297 of 706). The gap at entry, the speeds and every comparison between the two groups are **not
looked at** for this choice. Ties are broken towards the fewest departures from the literal text
(target-heading frame, front-bumper proximity, five pre-entry steps).

**What counts as reproduced** (centre setting; the published value should also lie inside the range
spanned by the family):

| # | Criterion |
|---|---|
| R1 | median gap at entry, SDC minus other targets: negative, between −1.0 and −3.0 m (paper −1.99) |
| R2 | each group's median gap within 1.0 m of the paper (7.58 and 9.57 m) |
| R3 | share of gaps under 5 m lower for SDC targets (paper 9.1% vs 14.4%) |
| R4 | share of gaps between 5 and 10 m higher for SDC targets by at least 10 points (paper 58.9% vs 37.4%) |
| R5 | median cut-in speed higher for SDC targets (paper 51.7 vs 37.7 km/h) |
| R6 | share of SDC-targeted events in which the target is faster than the cutter within 5 points of 8.6% |
| R7 | gap difference still negative for target speeds of 40–65 km/h (paper 7.51 vs 9.25 m) |

P values and the case replay are not replication targets. A criterion that fails is reported as failed;
the detector is not tuned to make it pass.

**After the replication** the same events are (i) de-duplicated across overlapping windows
(`segments.link_by_fingerprint`, `dedup_events`) and (ii) matched to the map-based lane changes of
`womdcut/lanechange.py` on the 20 s segments, to show which published numbers survive each correction.

## 2. Published values used as targets

| Metric | SDC target (n = 706) | Other target (n = 3,172) |
|---|---|---|
| Gap at entry, median (m) | 7.58 [7.43, 7.80] | 9.57 [9.14, 9.99] |
| Minimum distance (m) | 12.10 | 13.21 |
| TTC (s), valid cases only | 10.22 (61 cases) | 8.34 |
| Cut-in speed (km/h) | 51.70 | 37.72 |
| Speed difference, cutter minus target (km/h) | 6.90 | 3.83 |
| Lane-change duration (s) | 0.60 | 0.60 |
| Lead speed drop over 2 s (km/h) | 2.42 | 1.42 |
| Gap under 10 m | 68.0% | 51.8% |
| Gap under 5 m | 9.1% | 14.4% |
| Entered from the left / right | 297 / 409 | not given |
| Target speed 40–65 km/h: n, median gap | 291, 7.51 m | 1,007, 9.25 m |

## 3. Results

Computed by `scripts/s31_replication.py`; numbers in `results/replication/replication.json` and
`results/replication/family.csv` (one row per reading).

### 3.1 Data

65,920 windows in shards 0–134, of which 25,870 pass the speed filter (published: 25,906).

### 3.2 Centre reading

The pre-specified distance selects `thr = 1.85 m, moving targets` (entry when the cutter comes within 1.85 m
of the target's axis, completion within 1.5 m, targets at 2 m/s or more).

| Statistic | Published | Centre reading |
|---|---|---|
| Events, SDC target / other target | 706 / 3,172 | 568 / 3,673 |
| Median duration (s) | 0.60 | 0.60 |
| Entered from the left, SDC target | 42.1% | 39.6% |
| Median gap at entry, SDC target (m) | 7.58 [7.43, 7.80] | 9.20 [8.17, 10.14] |
| Median gap at entry, other target (m) | 9.57 [9.14, 9.99] | 8.09 [7.92, 8.22] |
| Difference (m) | −1.99 | **+1.11 [0.07, 2.11]** |
| Gap under 5 m | 9.1% / 14.4% | 5.3% / 15.2% |
| Gap under 10 m | 68.0% / 51.8% | 53.5% / 62.3% |
| Median cut-in speed (km/h) | 51.7 / 37.7 | 40.2 / 41.0 |
| Target faster than cutter, SDC target | 8.6% | 17.8% |
| Target speed 40–65 km/h: median gap (m) | 7.51 / 9.25 | 10.55 / 8.73 |

Intervals are 95% percentile intervals from 2,000 bootstrap resamples of scenarios.

| # | Criterion | Result |
|---|---|---|
| R1 | difference between −1.0 and −3.0 m | fail |
| R2 | both medians within 1.0 m of the paper | fail |
| R3 | share under 5 m lower for SDC targets | pass |
| R4 | share in 5–10 m higher for SDC targets by 10 points | fail |
| R5 | cut-in speed higher for SDC targets | fail |
| R6 | target faster than cutter in 8.6% ± 5 points | fail |
| R7 | difference negative for target speeds of 40–65 km/h | fail |

**The published contrast is not reproduced by the centre reading.** 722 of its 4,241 events (17%) are the
same physical event seen in overlapping windows; without them there are 464 / 3,055 events and the difference
is +1.27 m [0.23, 2.37].

### 3.3 The family of readings

Of the 392 readings, 88% give a negative difference, as published; the median is −2.34 m and the range −5.31
to +4.64 m. The published medians and the published difference lie inside the ranges spanned by the family.
The sign depends on one unstated detail, the rule for when the manoeuvre is complete, together with the
lateral threshold:

| Completion rule | Threshold 1.75 m | 1.85 m | 2.00 m | 2.25 m |
|---|---|---|---|---|
| within 1.5 m of the target's axis | +3.21 | −0.34 | −2.18 | −2.72 |
| within 1.0 m | −2.28 | −2.52 | −2.59 | −2.62 |
| within 0.5 m | −2.30 | −2.41 | −2.54 | −2.70 |
| lateral speed below 0.2 m/s | −1.49 | −1.65 | −1.82 | −1.92 |

(median difference in metres over the readings of each cell). Events in front of the SDC per cell (median):
230, 610, 1,470 and 2,498 in the first row; 1,800–2,800 elsewhere. Median duration: 0.60–0.80 s in the first
row; 0.8–2.8 s elsewhere.

Two regimes explain this.
- With completion at 1.5 m and a threshold of 1.75–1.85 m, the manoeuvre covers 0.25–0.35 m. The minimum
  duration of 0.5 s then demands a lateral speed below 0.5–0.7 m/s, which an ordinary lane change exceeds
  near the line (the map-based lane changes of `docs/EVENTS.md` peak at a median of 1.1 m/s). These readings
  discard ordinary lane changes and keep slow lateral drifts.
  They are the only ones that match the published event counts and the published 0.60 s duration, and they
  give no difference or a positive one.
- Every other reading keeps ordinary lane changes and gives a difference of −1.5 to −2.7 m, close to the
  published −1.99 m, but with two to four times the published number of events and longer durations.

No reading matches the published event counts and the published gaps together. By a distance to the
published outcomes defined afterwards (gaps, counts, speeds; not used for any choice), the closest reading is:
threshold 2.25 m, completion when the lateral speed falls below 0.2 m/s, moving targets, frame along the
SDC's heading for every target. It gives 1,646 / 5,756 events (2.3 and 1.8 times the published counts), a
median duration of 2.7 s, median gaps of 7.37 / 9.91 m (difference −2.54 m) and cut-in speeds of 53.4 /
40.0 km/h, but more gaps under 5 m in front of the SDC (13.7% against 11.6%), the opposite of the published
9.1% / 14.4%.

### 3.4 Mined pairs among the events

41% of these scenarios list `objects_of_interest`. In the centre reading, cutter and target are that mined
pair in 26% of the SDC-targeted events and 18% of the others, and those events have the same narrow gap in
both groups: median 6.95 m (quartiles 6.26–7.70) and 6.75 m (5.35–7.68). The 9.1 s windows do not always
list the pair their segment was mined for, so the remaining events are not all free of mining; the 20 s
segments always list it (see `docs/EVENTS.md`).

### 3.5 What the detector detects

`scripts/s32_reconcile.py` runs the replica on the development 20 s segments (where the map-based lane changes
of `docs/EVENTS.md` are available), removes duplicates, and classifies each event by the map-based lane
changes within 3 s of its entry step: **A** the cutter changed into a lane in which the target is the nearest
follower (a real cut-in in front of that target); **B** the cutter changed lane but the target is not its
nearest follower; **C** the cutter did not change lane but the target did; **D** neither changed lane
(turns, curves, rotation of the frame). Segments passing the speed filter; `results/replication/reconciliation.json`.

| Reading | Target | Events | A | B | C | D | Median gap: all / A / not A (m) |
|---|---|---|---|---|---|---|---|
| Centre (protocol) | SDC | 217 | 58% | 1% | 2% | 39% | 9.61 / 7.70 / 12.20 |
| | other | 1,511 | 35% | 6% | 21% | 38% | 8.50 / 8.05 / 8.90 |
| Closest to the published outcomes (post hoc) | SDC | 705 | 62% | 2% | 11% | 25% | 7.64 / 6.80 / 12.48 |
| | other | 3,170 | 23% | 7% | 24% | 46% | 10.02 / 7.33 / 11.26 |

Share of the map-based cut-ins (valid lane change outside junctions, follower gap 0–25 m) that the replica
also reports: centre reading 18% in front of the SDC and 18% in front of other vehicles; post-hoc reading
**60% in front of the SDC and 24% in front of other vehicles**.

- Most events of the map-free detector are not cut-ins in front of the target: 42–65% in front of the SDC are
  real cut-ins under the two readings, 23–35% in front of other vehicles.
- In the reading that reproduces the published difference, the frame follows the SDC's heading. That is right
  for the SDC as target and wrong for every other target, whose "lateral offset" is then measured across
  someone else's direction of travel. The detector therefore finds real cut-ins in front of the SDC two and a
  half times as often as in front of other vehicles, and fills the other group with turns, curves and the
  target's own lane changes, whose gaps are longer (11.3 m).
- Among the real cut-ins (class A) the difference is −0.53 m (6.80 against 7.33 m) instead of −2.38 m. This
  remainder is of the size explained by the mined pairs (section 3.4 and `docs/EVENTS.md`).

### 3.6 Readings that keep ordinary lane changes (asked for after the protocol results)

The readings that match the published counts and duration call the manoeuvre complete after about 0.3 m of
lateral motion. The 288 readings examined here require real progress: completion within 1.0 m or 0.5 m of the
target's axis, or once the lateral speed falls below 0.2 m/s (`scripts/s33_normal_lane_changes.py`;
`results/replication/normal_lc.json`, `normal_lc_readings.csv`, `normal_lc_criteria.csv`). This analysis is
not part of the protocol. Every number below was recomputed by an independent check with separate code.

**On the paper's windows a subset of these readings reproduces the published pattern.** On de-duplicated
events, 91 of the 288 pass all seven criteria (108 without de-duplication). They pass only with thresholds up
to 2.0 m and with front-bumper or centre proximity, and always with 2–4 times the published event counts
(1,469–2,204 SDC-target and 5,571–13,621 other-target events) and durations of 0.8–2.5 s.

| Frame / completion | Readings passing all seven | Median difference after de-duplication (m) |
|---|---|---|
| SDC heading / within 0.5 m | 22 of 48 | −2.52 |
| SDC heading / within 1.0 m | 18 of 48 | −2.67 |
| SDC heading / lateral speed | 11 of 48 | −2.80 |
| target heading / within 0.5 m | 24 of 48 | −2.34 |
| target heading / within 1.0 m | 16 of 48 | −1.68 |
| target heading / lateral speed | 0 of 48 | −0.33 |

Two readings with a 1.85 m threshold (de-duplicated windows; intervals resample windows, which overlap within a
segment, so they are somewhat too narrow):

| Statistic | Published | Within 0.5 m, target frame | Lateral speed, target frame |
|---|---|---|---|
| Events, SDC / other target | 706 / 3,172 | 2,055 / 10,132 | 1,539 / 3,769 |
| Median gap (m) | 7.58 / 9.57 | 8.01 / 10.17 | 7.99 / 8.15 |
| Difference (m) | −1.99 | −2.15 [−2.35, −1.93] | −0.16 [−0.41, 0.04] |
| Gap under 5 m | 9.1% / 14.4% | 6.6% / 12.7% | 6.5% / 15.1% |
| Gap 5–10 m | 59% / 37% | 55% / 36% | 57% / 46% |
| Cut-in speed (km/h) | 51.7 / 37.7 | 50.3 / 33.4 | 51.7 / 41.2 |
| Median duration (s) | 0.60 | 1.3 / 1.1 | 2.5 / 2.6 |

**What the difference is made of** (development 20 s segments, exploratory; medians over the 91 readings that
pass all seven criteria):

- *Which events count.* 56% of the detector's SDC-target events are real cut-ins in front of the target
  (class A of section 3.5), against 18% of its other-target events. The others have long gaps (11–13 m). In
  the 1.85 m / 0.5 m example a third of the other-target events have a stationary target (parked or queued
  vehicles), against 9% of the SDC-target events, because the speed filter applies to the SDC only; among
  moving targets the difference is −1.12 m [−1.69, −0.52] instead of −1.73 m.
- *Which cut-ins are found.* The detector finds 76% of the map-based cut-ins in front of the SDC and 48% of
  those in front of other vehicles; by follower gap 0–5 / 5–10 / 10–15 / 15–20 m: 93 / 91 / 74 / 56% against
  63 / 74 / 46 / 34%.
- *Mined pairs.* 47% of the SDC-target events and 15% of the others are the scenario's mined pair. Their gaps
  do not differ: map-based 6.87 against 6.87 m, difference 0.00 [−0.31, 0.22].
- Among the real cut-ins this detector finds, the difference is −0.33 m (range over readings −0.76 to −0.08).

Map-based cut-ins on the same segments (valid, outside junctions, follower gap 0–25 m), by mining status:

| Stratum | n, SDC / other | Median gap (m) | Difference [95%] (m) |
|---|---|---|---|
| All | 657 / 2,165 | 7.81 / 11.86 | −4.05 [−4.68, −3.37] |
| Cutter and follower are the mined pair | 382 / 654 | 6.87 / 6.87 | 0.00 [−0.31, 0.22] |
| Exactly one of them is mined | 148 / 473 | 13.72 / 15.87 | −2.15 [−3.80, −0.13] |
| Neither is mined | 127 / 1,038 | 16.03 / 15.10 | +0.93 [−1.62, 2.38] |

The last two rows are what the development subset cannot settle. Where neither vehicle is mined the
difference is compatible with zero, but the interval also contains differences of about −1.5 m. Where exactly
one is mined there is a difference of about 2 m. Those events are still touched by the selection, because one
participant was mined for an interaction with a third road user, so the selection mechanism needs to be
understood before this difference can be read as driver behaviour.

**Conclusion of this section.** Readings that keep ordinary lane changes can reproduce the published contrast
on WOMD. Most of it is a property of the event sample, not evidence that drivers accept shorter gaps in front
of the SDC: the detector counts many non-cut-ins in front of other vehicles, finds real cut-ins in front of the
SDC more readily, and half of the SDC-target events are Waymo's mined pairs, whose gaps are the same in both
groups. Whether a residual difference exists among cut-ins the selection did not touch is left to the
confirmation subset and the validation split, with the strata above specified in advance.

### 3.7 Summary

- The detector cannot be rebuilt uniquely from the text. The pre-specified reading fails six of seven
  criteria; most alternative readings give a negative difference, and 91 of the 288 readings that keep
  ordinary lane changes reproduce the published pattern, with 2–4 times the published event counts.
- In those readings most of the difference is made by the event sample, not by drivers: most events in front
  of other vehicles are not cut-ins in front of them, real cut-ins in front of the SDC are found more readily,
  and half of the SDC-target events are Waymo's mined pairs, whose gaps are the same in both groups. Among the
  real cut-ins the detector finds, the difference shrinks to about −0.3 m. Among cut-ins the selection did not
  touch, the development subset is compatible with no difference but cannot exclude about −1.5 m, and cut-ins
  with exactly one mined participant show about −2 m (section 3.6).
- The published event counts and the published 0.60 s "lane-change duration" point to a reading in which the
  duration covers about 0.3 m of lateral motion, not a lane change.
- One event in six is a duplicate from overlapping windows.
- The published Cliff's delta (−0.14) is inconsistent with the published U statistic, which gives −0.130.

The windows used here are cut from the same 20 s segments as the confirmation subset of the main study. The
confirmatory analyses use other estimands and are also run on the validation split, which shares no segment
with them.
