# Do human drivers follow the SDC more closely?

Exploratory analysis on the development subset (15% of the `training_20s` shards). The design was committed
before any comparison was run (commits a2fefff, 94d14ac); the confirmatory run on the other 85% and on the
validation split follows the frozen analysis plan. Numbers: `results/dev/tailgating.json`, produced by
`scripts/s42_dev_tailgating.py` from the episodes of `scripts/s21_following.py`.

## Definitions

Car-following episodes are extracted with the standard criteria of car-following studies on Waymo data
(Wen et al., ITSC 2022 and IEEE T-IV 2024; FollowNet, 2023; Zhang et al., arXiv:2509.03515), on the map-based
lane association of `womdcut/laneassoc.py` (`womdcut/following.py`):

- same lane, the same leader throughout, neither vehicle changes lanes, short track gaps (up to 0.3 s) bridged;
- spacing at most 85 m, both vehicles at 5 m/s or faster, at least 10 s (primary); 3 s, 15 s, 45 m and 3 m/s as
  variants;
- gap bumper to bumper along the lanes, time headway = gap / follower speed.

Groups: **SDC-led** (the leader is the SDC) and **HDV-led** (neither vehicle is the SDC).

## Quality checks

- Gaps agree with an independent straight-line computation for aligned pairs (median difference −0.014 m).
- The leader agrees with a simple geometric rule (nearest vehicle ahead within 1.8 m of the follower's axis) at
  82% of sampled steps; most disagreements are curves, where the geometric rule is the weaker one.
- Measurement is not symmetric. Episodes led by other vehicles end because the leader or follower is lost by
  perception far more often (25% against 3% at 10 s or more), so the analysis also reports time-weighted
  measures over all episodes of 3 s or more. The SDC's fixed 5.29 m box extends about 0.30–0.46 m behind the real
  car, which makes gaps behind the SDC look shorter than they are; the correction is reported as a check.

## Results (development subset)

| Measure | SDC-led | HDV-led | Difference [95%] |
|---|---|---|---|
| Episodes of 10 s or more | 1,597 | 7,574 | |
| Median time headway (s) | 1.66 | 1.50 | +0.16 [0.12, 0.20] |
| Minimum time headway (s) | 1.32 | 1.20 | +0.12 [0.08, 0.15] |
| Share of following time below 1 s | 13.0% | 18.0% | |
| Share of following time below 0.5 s | 0.7% | 1.8% | |
| Time-weighted, all episodes of 3 s or more: time below 1 s | 12.3% | 14.9% | −2.7 points [−3.5, −1.8] |
| Within the same segment: headway ratio | | | 1.11 [1.07, 1.14] |
| Regression (speed, closing speed, road, junction, limit, mining, leader speed vs limit): headway ratio | | | 1.16 [1.14, 1.19] |

The difference has the same sign in every stratum and variant: by follower speed (+0.07, +0.23, +0.22,
+0.03 s for 5–10, 10–15, 15–20, 20+ m/s), by mining status (mined pair +0.42 s, one mined +0.04 s, neither
+0.28 s), by the leader's speed relative to the limit, for HDV pairs within 40 m of the SDC (+0.19 s), with
minimum durations of 3 s (+0.22 s) and 15 s (+0.17 s), a 45 m spacing cap (+0.10 s), a 3 m/s speed floor
(+0.16 s), and with the SDC's box corrected by 0.30 or 0.46 m (+0.19, +0.20 s). The SDC itself follows other
vehicles at a median headway of 1.91 s.

**What followers do next.** Raw rates suggest that followers of the SDC change lanes within 5 s of the
episode's end more often (9.7% against 5.1%) and later cut in directly in front of it more often (28 of 5,278
against 26 of 66,614 episodes). Both rates are confounded by tracking: the SDC is always tracked, other leaders
often are not. Where the follower can be observed afterwards, the lane-change rates are 19.2% against 18.2%,
and 10.3% against 15.6% when neither vehicle is one of the scenario's mined objects. 26 of the 28 cut-ins in
front of the SDC are in mined interactions.

## Reading

In this subset there is no sign that drivers follow the SDC more closely. They keep about 10–16% longer
headways behind it than behind other vehicles, with the same sign in every check, and the measurement bias of
the SDC's box works against this result. The pattern of overtaking the SDC and cutting back in front of it
appears in the scenarios Waymo mined for interactions, not in ordinary driving. Earlier studies on Waymo data
reported shorter headways behind automated vehicles from a few hundred episodes; this result rests on 1,597
SDC-led episodes in 15% of WOMD and is to be confirmed on the rest.
