"""Stage 66: does it take out what a slower SDC does to its odds ratio, if the speeds and the room ahead of the followers are held constant? Simulated
traffic, no data.

    python scripts/s66_slower_simulation.py [--replicates 1000] [--seeds 11 21 31]            # results/dev/slower_simulation.json

Post hoc, for what is read from the comparisons at equal speeds (womdcut.beside, HELD), on nuPlan and in deviation D6. The traffic is that of s56, in which nobody
knows the SDC (but in the case `sought_after`, in which drivers change to the gap ahead of it 1.33 times as often). It is not fitted to WOMD, so the
numbers show directions, not sizes.

sets of rows  `added`, the SDC and the vehicles beside it, as in D4's main comparison; `by_place`, all followers, with their place along the road and the two
              indicators of the SDC's own lane; `lane` and `beyond_the_lane`, the ratios of D5's model, and `sdc_vs_beside`, their product.
held          nothing; `speeds`, the follower's less the cutter's with one slope above 0 and one below, and the cutter's; `room`, the distance from the follower
              to the vehicle ahead of it, its log, and whether there is none within FAR; and both.
estimates     as in s56: every row counts with its own probability of a lane change within the next 0.5 s; means over the seeds, errors over the replicates.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import beside, clogit, paths, sample

CASES = ("ordinary", "sought_after", "10_percent_slower", "20_percent_slower", "longer_headway")
HELD = {"nothing": (), "speeds": beside.PACE, "room": beside.ROOM, "speeds_and_room": beside.HELD["speeds_and_room"]}
PLACE = (-45.0, -30.0, -15.0, 15.0, 30.0)                                 # m along the road, between the places of a follower
OUT = paths.CODE / "results" / "dev" / "slower_simulation.json"


def _s56():
    spec = importlib.util.spec_from_file_location("s56_lane_simulation", Path(__file__).with_name("s56_lane_simulation.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rows(s56, ring, rates: list, now: int) -> pd.DataFrame:
    """The rows of s56 at one instant, with the speeds of the follower and of the cutter and the room ahead of the follower."""
    d, (_, ahead, *_) = ring.rows(rates, now), ring.neighbours(ring.lane, own=True)
    at = np.flatnonzero(ring.sdc)
    place = (ring.x - ring.x[at][ring.rep] + s56.LENGTH / 2) % s56.LENGTH - s56.LENGTH / 2
    near = (np.abs(place + (ring.v - ring.v[at][ring.rep]) * 3.5) <= 60) & (np.abs(place) <= 60)
    pairs = []
    for _, back, behind in rates:                                                              # the cutters of the rows, in the order of s56
        c = np.flatnonzero((back >= 0) & (behind > s56.CAR) & (behind <= 60) & near & ~ring.sdc & (ring.since >= s56.COOL) & (ring.v >= 3))
        pairs.append(np.column_stack([c, back[c]]))
    c, f = np.concatenate(pairs).T
    if not np.array_equal(place[f], d[:, 2]):
        raise ValueError("the rows are not those of s56")
    names = ["now", "replicate", "place", "own", "neighbour", "sdc", "band", "p"]
    return pd.DataFrame(d, columns=names).assign(speed=ring.v[f], v_c=ring.v[c], gap=np.minimum(ahead[f] - s56.CAR, beside.FAR))


def estimates(d: pd.DataFrame) -> dict:
    """set of rows -> held -> (log odds ratio, variance)"""
    place, own, sdc = d["place"].to_numpy(), d["own"].to_numpy() == 1, d["sdc"].to_numpy() == 1
    d = d.assign(**beside.driven(d))
    beside_it, far = ~own & (np.abs(place) <= 15), (place > 15) & (place <= 60)
    bands = [d["band"].to_numpy() == k for k in range(1, int(d["band"].max()) + 1)]
    at = np.where(sdc | beside_it, -1, np.where(np.abs(place) <= 15, len(PLACE) + 1, np.digitize(place, PLACE)))
    where = [at == k for k in range(len(PLACE) + 2)]
    third = far & ~own & (d["neighbour"].to_numpy() != 1)
    sets = {"added": (sdc | beside_it, [sdc], {"sdc": [0]}),
            "by_place": (np.ones(len(d), dtype=bool), [sdc, own & ~sdc & (place > 15), own & ~sdc & (place < -15), *where], {"sdc": [0]}),
            "lane": (sdc | beside_it | far, [sdc, sdc | (own & far), third, far & (place <= 30), far & (place > 30)], {"lane": [1], "beyond_the_lane": [0], "sdc_vs_beside": [0, 1]})}
    out: dict = {}
    for name, (keep, columns, of) in sets.items():
        for held, more in HELD.items():
            x = [np.asarray(c, dtype=float)[keep] for c in (*columns, *(d[k] for k in more), *bands)]
            x = np.column_stack([c for j, c in enumerate(x) if j < 2 or np.ptp(c) > 0])
            r = clogit.fit(x, np.ones(len(x)), d["p"].to_numpy(float)[keep], d["now"].to_numpy(np.int64)[keep], d["replicate"].to_numpy(np.int64)[keep])
            for k, j in of.items():
                out.setdefault(name if k == "sdc" else k, {})[held] = (float(r["beta"][j].sum()), float(r["cov"][np.ix_(j, j)].sum()))
    return out


def simulate(s56, n: int, seed: int, case: dict) -> dict:
    ring, got = s56.Ring(np.random.default_rng(seed), n, **case), []
    for k in range(int((s56.WARM + s56.RUN) / s56.DT)):
        rates = ring.rates()
        if k * s56.DT >= s56.WARM and k % s56.EVERY == 0:
            got.append(rows(s56, ring, rates, k // s56.EVERY).astype(np.float32))
        ring.step(rates)
    return estimates(pd.concat(got, ignore_index=True).astype(float))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    a = ap.parse_args(argv)
    s56 = _s56()
    seeds = a.seeds or list(s56.SEEDS)
    res: dict = {"note": "simulated traffic; directions, not sizes", "replicates": a.replicates, "seeds": seeds, "cases": {}}
    for name in CASES:
        runs = [simulate(s56, a.replicates, seed, s56.CASES[name]) for seed in seeds]
        out = res["cases"][name] = {}
        for k, by in runs[0].items():
            out[k] = {}
            for held in by:
                log, se = float(np.mean([r[k][held][0] for r in runs])), float(np.sqrt(sum(r[k][held][1] for r in runs)) / len(runs))
                out[k][held] = {"odds_ratio": round(float(np.exp(log)), 3), "se_of_log": round(se, 4)}
        print(name, json.dumps(out), flush=True)
    if a.replicates == 1000 and seeds == list(s56.SEEDS):
        with open(OUT, "w") as fh:
            json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
