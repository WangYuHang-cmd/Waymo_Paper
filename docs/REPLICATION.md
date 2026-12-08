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

Not yet computed.
