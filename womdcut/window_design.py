"""The windows of the measurement bench: every car once at random, and once more for every cut-in ahead of it, with
weights that make the sample as good as one drawn at random (prereg/EXTERNAL_PLAN.md, section 4).

A window is a scene of womdcut/tgsim.py: STEPS steps of a run around one human-driven car, the reference. Lane changes
directly ahead of one given car are rare, so windows drawn at random hold few of them; the odds of one, ahead of the
reference against ahead of others, are what the bench is about.

    entries(run) -> lane changes that enter a lane directly ahead of a vehicle
    draw_site(candidates, entries, max_cars, seed) -> windows with their weights

For a car c, S is the set of its admissible starts (tgsim.candidate_windows), n their number.
D1  One start is drawn uniformly from S.
D2  For every entry j ahead of c with a bumper gap of at most GAP_M: S_j holds the starts of S whose window contains the
    time from BEFORE_S before the change of the lane number to AFTER_S after it; one start is drawn uniformly from S_j
    (n_j starts; none is drawn if n_j = 0).
D3  A window with start w gets the weight (1 / n) / (1 / n + sum over j of [w in S_j] / n_j). The denominator is the
    expected number of draws D1 and D2 that give w. So for any quantity f of a window the expectation of the sum of
    weight x f over the draws of a car is the mean of f over S: every car counts once, whatever the entries are, and no
    estimate is biased by windows being drawn around cut-ins (balance heuristic of multiple importance sampling).
D4  Two draws of the same start are one window with the weights added. `random` marks the starts drawn by D1: they
    alone, with weight 1, are a plain random sample of the same cars.
D5  At most max_cars cars of a site, drawn at random; all draws of a car are made.

Entry: a human-driven vehicle whose lane number (flicker removed, R5 of womdcut/tgsim.py) changes between two
consecutive steps; c is the first vehicle behind it in the new lane at the first step with the new number. The gap is
the distance along the road minus the half lengths of both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from womdcut import tgsim

BEFORE_S, AFTER_S = 4.0, 2.0      # s about the change of the lane number
GAP_M = 60.0
COLUMNS = ["site", "run", "vehicle", "step0", "weight", "random"]


def entries(r: tgsim.Run) -> pd.DataFrame:
    """One row per entry of the run (module docstring): step, cutter, follower, gap_m."""
    row = r.rows
    order = np.lexsort((row["step"], row["vehicle"]))
    a, b = order[:-1], order[1:]
    mapped = [q.lane for q in r.road.lanes]
    at = b[(row["vehicle"][a] == row["vehicle"][b]) & (row["step"][b] == row["step"][a] + 1)
           & (row["lane"][a] != row["lane"][b]) & np.isin(row["lane"][b], mapped) & ~row["automated"][b]]
    out = []
    for i in at[np.lexsort((row["vehicle"][at], row["step"][at]))]:
        sl = r.between(int(row["step"][i]), int(row["step"][i]) + 1)
        behind = np.flatnonzero((row["lane"][sl] == row["lane"][i]) & (row["s"][sl] < row["s"][i])) + sl.start
        if behind.size:
            f = behind[np.argmax(row["s"][behind])]
            out.append({
                "step": int(row["step"][i]), "cutter": int(row["vehicle"][i]), "follower": int(row["vehicle"][f]),
                "gap_m": float(row["s"][i] - row["s"][f] - 0.5 * (row["length"][i] + row["length"][f]))})
    return pd.DataFrame(out, columns=["step", "cutter", "follower", "gap_m"])


def starts_around(starts: np.ndarray, step: int) -> np.ndarray:
    """S_j (D2) of an entry at `step` among the admissible starts."""
    before, after = round(BEFORE_S / tgsim.STEP_S), round(AFTER_S / tgsim.STEP_S)
    return starts[(starts <= step - before) & (starts + tgsim.STEPS - 1 >= step + after)]


def weights(starts: np.ndarray, around: list[np.ndarray], drawn: np.ndarray) -> np.ndarray:
    """D3 for the starts `drawn`; around: the S_j of the car."""
    one = 1.0 / starts.size
    return one / (one + sum((np.isin(drawn, q) / q.size for q in around), np.zeros(drawn.size)))


def draw_car(starts: np.ndarray, steps: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """The windows of one car with the admissible starts `starts`, ahead of which vehicles enter at `steps`: step0,
    weight, random (D1-D4)."""
    around = [q for q in (starts_around(starts, int(k)) for k in steps) if q.size]
    drawn = np.array([q[rng.integers(q.size)] for q in (starts, *around)])
    d = pd.DataFrame({"step0": drawn, "weight": weights(starts, around, drawn), "random": np.arange(drawn.size) == 0})
    return d.groupby("step0", as_index=False, sort=True).agg(weight=("weight", "sum"), random=("random", "any"))


def draw_site(candidates: pd.DataFrame, entered: pd.DataFrame, max_cars: int, seed: int) -> pd.DataFrame:
    """The windows of one site (COLUMNS), car by car in the order drawn (D5). candidates: tgsim.candidate_windows of its
    runs; entered: entries() of its runs with the column run."""
    rng = np.random.default_rng(seed)
    near = entered[entered["gap_m"] <= GAP_M]
    ahead = {key: g["step"].to_numpy() for key, g in near.groupby(["run", "follower"])}
    cars = [(key, np.concatenate([np.arange(a, b + 1) for a, b in zip(g["first_step"], g["last_step"], strict=True)]))
            for key, g in candidates.sort_values(["run", "vehicle", "first_step"]).groupby(["run", "vehicle"])]
    out = []
    for c in rng.permutation(len(cars))[:max_cars]:
        (run, vehicle), starts = cars[c]
        d = draw_car(starts, ahead.get((run, vehicle), np.zeros(0, int)), rng)
        out.append(d.assign(site=candidates["site"].iloc[0], run=int(run), vehicle=int(vehicle)))
    return pd.concat(out, ignore_index=True)[COLUMNS]
