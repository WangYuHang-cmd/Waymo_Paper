# Do human drivers bully the SDC? Inventory of behaviours

The journal paper asks whether human drivers treat the Waymo data-collection vehicle (SDC) in ways that would
count as bullying. Each candidate behaviour below is defined before its comparison is run, analysed with the same
controls (scenario mining, measurement asymmetry, traffic conditions, clustering by segment), and reported
whatever it shows: first on the development subset (exploratory), then once on the other 85% and on the
validation split under the frozen analysis plan, with a correction for the number of behaviours tested.

| | Behaviour | Measure | Bullying would show as | Script | State |
|---|---|---|---|---|---|
| B0 | Tailgating the SDC | time headway of followers, car-following episodes | shorter headways behind the SDC | `s42_dev_tailgating.py` | done on dev: longer headways behind the SDC (`docs/TAILGATING.md`) |
| B1 | Cutting in front of the SDC more readily | hazard of a cut-in per opportunity, given the offered gaps (risk-set table) | a higher cut-in hazard when the follower is the SDC | to write | |
| B2 | Not letting the SDC change lanes | speed change of the target-lane follower between onset and crossing when the SDC is the cutter | followers speeding up (closing the gap) more for the SDC | `s43_dev_interactions.py` | |
| B3 | More aggressive cut-ins | closing speed, lateral speed, cut-in followed by braking of the cutter | faster, sharper cut-ins in front of the SDC at equal gaps | to write | |
| B4 | Making the SDC brake | the follower's yielding before the crossing and its deceleration after, SDC versus human followers | the SDC yielding or braking more for the same cut-in | `s43_dev_interactions.py` (yielding); deceleration to write | |
| B5 | Taking the SDC's right of way at intersections | post-encroachment time of crossing conflicts | smaller post-encroachment times in front of the SDC | later | |

Mining. WOMD scenarios were mined for interactions and list two objects of interest; interactions between those
two are selected on their outcome. Every behaviour is reported for all events and by mining status (both
participants mined / one / neither); conclusions about driver behaviour rest on events the selection did not
touch.
