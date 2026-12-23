# Manual review of the lane-change detector

The detector was tested on synthetic scenes and against slow reference code. How often it is right on recorded traffic, and whether it is
as good ahead of the SDC as ahead of human followers, needs eyes. `qc/review_packet.py` prepares a blinded sample of the **development
subset** as one local page, and `qc/review_score.py` scores the labels. Neither changes any result of H1 to H5.

**Sample.** Rows of H1 (neither vehicle mined, cutter within 60 m of the SDC, follower fully behind), drawn at random within class and kind
of follower, the same number for the SDC and for human followers and at most one item per segment: 60 completed cut-ins, 30 attempts that
returned, 25 that crossed the line without counting as a valid lane change, and 25 rows without any attempt, each for both kinds of
follower. The page shows the vehicles as recorded, 3 s before to 10 s after a mark, with cutter and follower coloured. It does not say
what the program found, nor which vehicle is the SDC.

**Questions.** What does the car do after the mark (changes lanes, starts and returns, neither)? Is the marked follower the next vehicle
behind it in the target lane? Does the sideways motion start at the mark?

**How to.**
```
python qc/review_packet.py                       # writes review.html and key.csv to $WOMD_DATA_ROOT/derived/review (never into the repository)
#   open review.html in a browser, label (the page keeps the labels while it is closed), download them as CSV; leave key.csv unread
python qc/review_score.py --packet DIR labels_A.csv [labels_B.csv]        # results/dev/review.json: shares with intervals, kappa of two raters
```
The score is given for all items, for those outside junctions, and for those in one: in a junction the lanes are turning paths drawn on
the map, most cut-ins counted there are none (`qc/junction_cut_ins.py`), and the paper's main comparison leaves junctions out. The key does
not say which items these are; the flag is looked up in the stored opportunities when the labels are scored.

The page holds positions from WOMD, whose licence forbids passing them on: it stays on the machine where it was made.
