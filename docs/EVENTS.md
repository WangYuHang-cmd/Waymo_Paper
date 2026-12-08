# Map-based lane-change events

`scripts/s20_events.py` turns the compact store into an event table: every lane change of every vehicle,
with its timing, the follower and leader in the target lane, and their gaps.

## Pipeline (one scenario)

| Step | Module | What it does |
|---|---|---|
| 1 | `kinematics.smooth` | position, velocity, acceleration, heading of every track from one local quadratic fit on the real timestamps, the SDC included |
| 2 | `lanegraph.build` | drivable lanes, successors, same-direction neighbours, projection of positions on lanes |
| 3 | `laneassoc.associate` | lane of each vehicle at each step: a hidden Markov model per track, offline (Viterbi) and causal |
| 4 | `lanechange.detect` | every switch to a lateral neighbour, with t_on, t_touch, t_x, t_full, t_complete and censoring flags |
| 5 | `gaps.measure` | follower F and leader L in the target lane at t_x; five gap definitions, speeds, headway at each anchor |
| 6 | `events.scenario_events` | one row per lane change, one row per scenario (exposure) |

Scenarios whose states are misaligned with their timestamps (`FLAG_LEN_MISMATCH`, 0.19%) are skipped.

## Definitions

- **t_x**: the box centre crosses the midline of the two lane centrelines. **t_touch / t_full**: the leading /
  trailing box corner crosses it. **t_on / t_complete**: the lateral velocity towards the target lane rises
  above / falls below 0.15 m/s. All are interpolated between steps.
- **Follower F / leader L**: nearest vehicle behind / ahead of the cutter in the target lane at t_x, by distance
  along the lane and up to four successor or predecessor links (150 m).
- **Gap (main)**: bumper to bumper along the lane, boxes projected on the lane direction. Also kept: centre gap
  minus half lengths, the straight-line gap of map-free detectors, centre distance, box-to-box distance.
- **Closing speed**: follower speed minus cutter speed along the lane; positive when the gap shrinks.
- **valid**: t_x found, at least 1 s in each lane around the switch, at least 2 m of lateral displacement,
  not reversing. Events on junction lanes and events whose onset was not observed are flagged, not dropped.

Checks against synthetic scenes with analytic ground truth: t_x within 0.05 s, corner crossings within 0.1 s,
followers and leaders identical in all scenes, gaps within 5 cm on straight roads (8–12 cm on a 150 m curve).

## The 20 s segments (`training_20s`, all 70,541 scenarios)

| Quantity | Value |
|---|---|
| Scenarios used / skipped | 70,406 / 135 |
| Vehicle time | 12,452 h, 52% of it on a mapped lane |
| Distance travelled by moving vehicles | 123,504 km (SDC: 7,788 km) |
| Switches to a neighbouring lane | 178,684 |
| Valid lane changes | 130,839 (1.06 per vehicle-km); by the SDC itself 3,997 (0.51 per km) |
| Valid, cutter not the SDC, with a follower, outside junctions | 66,414 |
| ... with a follower gap of 0–25 m at t_x | 26,587, of which 4,581 in front of the SDC |

## First look on the development subset (exploratory)

Development subset = 15% of the shards (`womdcut/splits.py`); numbers from `scripts/s41_dev_first_look.py`,
stored in `results/dev/first_look.json`. View: valid lane change by a non-SDC vehicle, outside junctions,
follower gap at t_x in (0, 25] m.

| Follower | n | Median gap (m) | Quartiles (m) | Share in 5–9 m | Median headway (s) |
|---|---|---|---|---|---|
| SDC | 724 | 7.99 | 6.49 – 15.16 | 49% | 0.75 |
| Other vehicle | 3,314 | 12.86 | 7.41 – 18.85 | 25% | 1.18 |

The raw contrast of the conference paper (7.58 m against 9.57 m) therefore reappears with an independent,
map-based detector. In this subset it does not survive a split by **mining status**. WOMD scenarios were
mined for interactions, and many list the two `objects_of_interest` they were mined for:

| Follower | Mining status of (cutter, follower) | n | Median gap (m) | Quartiles (m) | t_x within 1.5 s of second 10.5 |
|---|---|---|---|---|---|
| SDC | both are the mined pair | 393 | 6.84 | 5.70 – 7.66 | 96% |
| Other vehicle | both are the mined pair | 810 | 6.77 | 5.33 – 8.04 | 73% |
| SDC | one of them mined | 169 | 14.54 | 9.86 – 19.58 | 23% |
| Other vehicle | one of them mined | 715 | 15.97 | 11.05 – 20.21 | 21% |
| SDC | neither mined | 162 | 16.86 | 10.68 – 21.18 | 12% |
| Other vehicle | neither mined | 1,789 | 15.50 | 10.37 – 20.08 | 15% |

- Mined pairs have a gap near 6.8 m with a very narrow spread, at every follower speed, whoever the follower
  is, and they sit at the centre of the segment (second 10.5). This is the pattern expected when scenarios
  are selected on the outcome, i.e. kept because a close interaction happened. Waymo does not publish the
  mining rule, so this reading is an inference from the data.
- 54% of the cut-ins in front of the SDC are mined pairs, against 24% of those in front of other vehicles.
  The pooled difference between the two groups comes from this mix.
- Among lane changes that were not mined, gaps in front of the SDC are not shorter (16.9 against 15.5 m;
  with followers moving at 5 m/s or more: 14.5 against 14.4 m).

These numbers come from 15% of the data and were not pre-specified; they shape the analysis plan and will be
re-estimated on the remaining 85% and on the validation split after that plan is frozen.
