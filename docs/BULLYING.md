# Do human drivers bully the SDC? Inventory of behaviours

The journal paper asks whether human drivers treat the Waymo data-collection vehicle (SDC) in ways that would
count as bullying. Each candidate behaviour below is defined before its comparison is run, analysed with the same
controls (scenario mining, measurement asymmetry, traffic conditions, clustering by segment), and reported
whatever it shows, first on the development subset (exploratory). The frozen plan (`prereg/ANALYSIS_PLAN.md`)
then tests B1, B2 and B4 once on the other 85% as the family H1-H5 with Holm's correction; B3 is run there as a
secondary analysis without correction; B0 and B5 stay development-only unless they get their own frozen plan; the
validation split replicates only the confirmed hypotheses.

| | Behaviour | Measure | Bullying would show as | Script | State |
|---|---|---|---|---|---|
| B0 | Tailgating the SDC | time headway of followers, car-following episodes | shorter headways behind the SDC | `s42_dev_tailgating.py` | done on dev: longer headways behind the SDC (`docs/TAILGATING.md`) |
| B1 | Cutting in front of the SDC more readily | hazard of a cut-in per opportunity, given the offered gaps (risk-set table) | a higher cut-in hazard when the follower is the SDC | `s45`, `s46`, `s47` | dev: OR 2.38 over all rows, but detection falls with distance from the SDC and mined pairs carry much of it; within segment, cutter within 60 m of the SDC, neither participant mined: 1.37 [1.09, 1.72] (H1 of the frozen plan; full risk set, one row per opportunity and one credit per lane change, unweighted Mantel-Haenszel; the earlier 1.10 came from a weighted estimator biased toward 1, found in the pre-freeze review); by lag-gap band (neither mined) the odds ratios are 1.04-1.92, each interval including 1 **Confirmation (H1): 1.67 [1.52, 1.83], Holm p 3e-26; by gap 1.50-2.33, largest at 0-5 m (secondary).** **Validation split: 1.74 [1.44, 2.11], replicated (`docs/VALIDATION.md`).** **Between followers recorded alike, outside junctions (post hoc): 1.33 [1.04, 1.69], validation split 1.04 [0.63, 1.72]; some or all of it may be due to the SDC's lane (`docs/LIKE_FOR_LIKE.md`).** |
| B2 | Not letting the SDC change lanes | speed change of the target-lane follower between onset and crossing when the SDC is the cutter | followers speeding up (closing the gap) more for the SDC | `s43`, `s44` | dev: raw speed change +0.72 m/s, but with a before-period +0.12 m/s² [-0.02, 0.29]; only in mined pairs **Confirmation (H5): +0.149 m/s² [0.036, 0.262], Holm p 0.010.** **Validation: +0.140 [-0.088, 0.368], replicated.** |
| B3 | More aggressive cut-ins | closing speed, lateral speed, cut-in followed by braking of the cutter | faster, sharper cut-ins in front of the SDC at equal gaps | `s44` (braking after cutting in) | dev: not seen (signs differ by mining status) **Confirmation (secondary): +0.02 [-0.04, 0.07] over all events; signs differ by mining status.** |
| B4 | Making the SDC brake | the follower's yielding before the crossing and its deceleration after, SDC versus human followers | the SDC yielding or braking more for the same cut-in | `s43`, `s44`, `s48` | dev: the SDC yields more (acceleration change -0.26 m/s² [-0.33, -0.18]), brakes harder after the crossing (-0.25 [-0.33, -0.17]; neither-mined -0.19 [-0.35, -0.02]) and drops back further: +0.61 vs +0.27 s of headway in the 3 s after the crossing (difference +0.34 [0.26, 0.42], adjusted +0.23; neither-mined +0.24 [0.01, 0.44]) **Confirmation: H2 -0.106 m/s² [-0.162, -0.050], H3 -0.090 [-0.149, -0.032], H4 +0.137 s [0.073, 0.201]; all Holm p < 0.01; small for H2/H3 (about the 0.1 m/s² floor).** **Validation: H2 -0.161 [-0.294, -0.027], H3 -0.095 [-0.206, 0.016], H4 +0.125 s [0.024, 0.227]; each replicated.** |
| B5 | Taking the SDC's right of way at intersections | post-encroachment time of crossing conflicts | smaller post-encroachment times in front of the SDC | later | not in the frozen family; if explored, its own plan and tag |

Mining. WOMD scenarios were mined for interactions and list two objects of interest; interactions between those
two are selected on their outcome. Every behaviour is reported for all events and by mining status (both
participants mined / one / neither); conclusions about driver behaviour rest on events the selection did not
touch.
