# Pilot report: format checks on real WOMD shards

Date: 2026-12-01. Data: WOMD v1.3.1 scenario protos. Pilot = 20 shards of `training_20s`
(1,458 segments), 10 shards of `training` (4,899 windows of 9.1 s), 10 shards of `validation`
(2,976 windows). Produced by `scripts/s12_pilot_report.py`, which reads the raw TFRecord files directly;
all numbers are in `results/pilot/pilot_report.json`.

## Verdicts

| # | Question | Result | Evidence |
|---|---|---|---|
| P1 | Do 9.1 s windows share a coordinate frame with the 20 s segments? | **Yes** | 105 of 4,899 training windows (2.14%) match a pilot segment through the SDC-position fingerprint; 2.0% is expected if both sets cover the same segments and shards are shuffled. The median match is 91 of 91 steps. |
| P2 | Are windows exact time slices of segments? | **Nearly** | In 40 window/segment pairs the SDC states are identical at every step and the number of active tracks is equal. 96.2% of window tracks keep the same object id; among those, 97.7% have the same validity mask, and then positions (max deviation 8e-6 m), sizes, headings and velocities are identical. Object ids therefore cannot be relied on for de-duplication; position matching is needed. |
| P3 | How many shards correspond to the conference paper's 25,906 usable scenarios? | **About 134** | 39.5% of 9.1 s training windows pass "SDC at least 5 m/s for 5 consecutive seconds"; at 490 windows per shard, 25,906 scenarios correspond to 65.6k windows, i.e. 13.4% of the training set. |
| P4 | Where do windows sit inside a segment? | Known | Training windows start at 0, 2, 4, 5, 6, 8 and 10 s of the segment (7 per segment). Validation windows of one segment are 4.4 s or 5.0 s apart (3 per segment). A moment near the 10 s mark is therefore contained in up to six training windows. |
| P5 | Is the lane topology usable? | **Yes** | 640k neighbour entries: none point to a missing lane, none have start > end, index ranges are inclusive, every entry carries boundary segments, 0.37% lack the mirror entry. 99.7% of successor joints coincide (< 0.1 m); 0.3% are more than 3 m apart. |
| P6 | Lane polyline spacing | 0.5 m | 99.6% of intervals are within 0.45-0.55 m; 0.4% of lanes have fewer than two points. |
| P8 | Is the SDC box comparable with other boxes? | **Reference point yes; size is fixed** | The SDC box is 5.29 x 2.33 x 2.33 m in every scenario of all three splits and constant in time. Its reported point lies 1.33 m ahead of the no-slip point (rear axle), i.e. it is the box centre. For other vehicles the same test gives 0.95-0.97 m, and 35% of tracks have a box length that changes over time (26% by more than 5 cm standard deviation). |
| P9 | Parsing cost | Fine | 0.045 s per 9.1 s scenario without map, 0.08 s per 20 s scenario with map, single core. Raw size 1.31 MB per 20 s scenario, 0.94 MB per 9.1 s scenario. |
| P12 | Unknown proto fields | None | No scenario carries fields unknown to the compiled protos. |
| - | Is `sdc_track_index` always usable? | **Yes** | Present, a vehicle, in 100% of scenarios; the SDC is valid at every step in all but one segment. |
| - | Are validation segments disjoint from training? | **Yes** | No validation window matches a pilot training segment. |
| - | Do different segments share a coordinate frame? | **Mostly not** | Only 2 of 1,458 segments continue another segment in the same frame; map feature ids are local to a scenario. Location cannot be recovered from coordinates in general. To be re-examined on the full data. |

## Facts that change the design

**Time base.** 20 s segments have 195-200 steps (mostly 198 or 199) and last about 19.75 s;
`current_time_index` is not set in them. Timestamps jitter by a few milliseconds, and 2.5% of segments
(1.5% of windows) contain a dropped frame (a 0.2 s step). Derivatives must use the real timestamps.

**Velocity is measured differently for the SDC.** The SDC's reported velocity agrees with the
finite difference of its position to 0.004 m/s (median). For other vehicles, half of the samples equal
the finite difference exactly, the 90th percentile differs by 0.22 m/s and 0.8% by more than 1 m/s:
their velocity is derived from perceived positions. Speeds and accelerations of all vehicles will be
recomputed from positions with one common filter.

**Validity gaps.** 39% of vehicle tracks in 20 s segments have at least one gap; 88% of gaps are
3 frames or shorter, 97% are 5 frames or shorter, none exceeds 10.

**Mined pairs.** Every 20 s segment lists exactly two `objects_of_interest`; the SDC is one of them
in 24.6% of segments. In 9.1 s windows the list is empty in 58% of cases. `tracks_to_predict` is empty
in 20 s segments and has 1-8 entries in windows.

**Road types.** By count, 93.7% of lanes are surface streets, 4.9% bike lanes, 0.8% undefined and
0.6% freeway (2.6% by length). All surface-street and freeway lanes carry a speed limit; the most common
values are 15, 45, 25, 35 and 40 mph. 76% of surface-street lanes have at least one same-direction
neighbour. 6.5% of surface-street lanes have no boundary on either side and 37% are flagged
`interpolating`, so "no boundaries" alone does not identify intersection lanes.

**Vertical gate.** The bottom of a vehicle box is within 0.3 m of the nearest lane point in 98% of
cases (extremes of +-10 m exist at overpasses), so a gate of +-1.5 m separates levels safely.

**Signals.** 73% of segments contain traffic-signal states; every signal lane exists in the map.

**The conference scenario filter.** It passes 62% of 20 s segments but only 39.5% of 9.1 s windows.

## Consequences

1. De-duplicate events by segment (SDC fingerprint) plus position, not by object id.
2. Use the real timestamps everywhere; resample or flag the 2.5% of segments with dropped frames.
3. Recompute kinematics for all vehicles identically; never mix reported SDC velocity with
   perception-derived velocity.
4. Use the per-track median box size; keep per-frame size for sensitivity checks.
5. Identify intersection lanes from several cues (no boundaries, `interpolating`, entry/exit fan-out),
   not from one.
6. Download about 140 shards of the 9.1 s `training` set (instead of 100) so that the replication
   covers the same number of usable scenarios as the conference paper.
