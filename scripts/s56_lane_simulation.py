"""Stage 56: what do D4's comparisons and the lane model of D5 give in traffic where nobody knows the SDC? Simulated traffic, no data.

    python scripts/s56_lane_simulation.py [--replicates 1000]            # results/dev/lane_simulation.json

Post hoc, for the reading of deviation D5. The numbers show directions, not sizes: the traffic is not fitted to WOMD.

traffic    A ring of three lanes, LENGTH m round, with VEHICLES vehicles, one of them the SDC. They follow each other by the intelligent driver
           model (Treiber, Hennecke and Helbing, 2000), each with its own desired speed and headway. A vehicle changes lanes at a rate that rises with
           what it gains in acceleration (as in MOBIL, politeness 0.2; Kesting, Treiber and Helbing, 2007), and at a low rate for its route, which
           differs between the lanes; only into a gap that is safe for both. No driver knows which vehicle is the SDC, but in one case.
cases      The SDC is an ordinary vehicle; wants to drive 10% or 20% slower; keeps a longer headway; never changes lanes; keeps to the lane that drivers
           enter most; and combinations. `sought_after`: drivers do change to the gap ahead of it 1.33 times as often.
estimates  Those of womdcut.like_for_like and womdcut.lane_match, as conditional logits within the instant with bands of the lag gap: `main` (the
           SDC against the vehicles beside it), `control` (vehicles 15 to 40 m ahead: its lane against all others) and `lane`, `beyond_the_lane` and their
           product from the followers beside it and 15 to 60 m `ahead`, and with those 15 to 45 m behind it as well (`ahead_and_behind`). Every row
           counts with its own probability of a lane change within the next 0.5 s, so the estimates are those of very many events. Means over
           SEEDS, with standard errors over the replicates.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from womdcut import clogit, paths, sample

LENGTH, LANES, VEHICLES, DT, CAR = 600.0, 3, 45, 0.25, 4.8
ACCEL, BRAKE, STANDSTILL, SAFE = 1.2, 2.0, 2.0, 3.0          # m/s2, m/s2, m, m/s2: car following; the hardest braking a lane change may cause
SPEED, HEADWAY = (14.0, 1.8, 9.0, 20.0), (1.2, 0.25, 0.7, 2.0)   # desired speed (m/s) and headway (s) of the drivers: mean, sd, lowest, highest
FOR_SPEED, FOR_ROUTE, ROUTE_SD, COOL = 0.10, 0.004, 0.3, 3.5     # 1/s, 1/s, sd of the log rate between lanes, s without a change after one
WARM, RUN, EVERY = 90.0, 180.0, 10                           # s, s, steps between two instants with rows
CUTS = np.array([5.0, 10.0, 20.0, 40.0])                     # m, bands of the lag gap
SEEDS = (11, 21, 31)
CASES: dict[str, dict] = {
    "ordinary": {}, "sought_after": {"wanted": 1.33}, "10_percent_slower": {"slow": 0.9}, "20_percent_slower": {"slow": 0.8}, "longer_headway": {"headway": 2.0},
    "never_changes_lanes": {"stays": True}, "slower_longer_headway_never_changes_lanes": {"slow": 0.9, "headway": 2.0, "stays": True},
    "in_the_lane_most_entered": {"stays": True, "route_sd": 0.6, "best_lane": True}}
OUT = paths.CODE / "results" / "dev" / "lane_simulation.json"


def follow(v: np.ndarray, v0: np.ndarray, headway: np.ndarray, gap: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """Acceleration of the intelligent driver model."""
    want = STANDSTILL + np.maximum(0.0, v * headway + v * closing / (2 * np.sqrt(ACCEL * BRAKE)))
    return np.clip(ACCEL * (1 - (v / v0) ** 4 - (want / np.maximum(gap, 0.5)) ** 2), -8.0, ACCEL)


class Ring:
    """`n` replicates of the ring, side by side; one vehicle of each, drawn at random, is the SDC."""

    def __init__(self, rng: np.random.Generator, n: int, slow: float = 1.0, headway: float | None = None, stays: bool = False, wanted: float = 1.0,
                 route_sd: float = ROUTE_SD, best_lane: bool = False) -> None:
        self.rng, self.n, self.stays, self.wanted = rng, n, stays, wanted
        self.rep, i = np.repeat(np.arange(n), VEHICLES), np.tile(np.arange(VEHICLES), n)
        m, who = n * VEHICLES, rng.integers(0, VEHICLES, n)
        self.sdc, self.lane = i == who[self.rep], i % LANES
        self.x = (i // LANES * (LENGTH / (VEHICLES // LANES)) + rng.uniform(0, 20, m)) % LENGTH
        self.v0, self.headway = (np.clip(rng.normal(mean, sd, m), low, high) for mean, sd, low, high in (SPEED, HEADWAY))
        self.v0[self.sdc] *= slow
        if headway is not None:
            self.headway[self.sdc] = headway
        self.route = rng.normal(0, route_sd, (n, LANES))
        if best_lane:                                             # it starts in the lane that drivers enter most, in the place of the vehicle there
            best, at = self.route.argmax(1), np.flatnonzero(self.sdc)
            there = at - who % LANES + best
            self.lane[there], self.lane[at] = self.lane[at].copy(), best
        self.v, self.since = np.full(m, 10.0), np.full(m, 99.0)

    def neighbours(self, lane: np.ndarray, own: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The vehicle ahead and the distance to it, the vehicle behind and the distance, of every vehicle in the lane `lane`; -1 where the
        lane is empty or none."""
        good = (lane >= 0) & (lane < LANES)
        g = self.rep * LANES + np.clip(lane, 0, LANES - 1)
        p, s, e = np.searchsorted(self.keys, g * 1e4 + self.x, side="right"), self.start[g], self.end[g]
        good &= e - s > (1 if own else 0)
        up, down = np.where(p < e, p, s), p - (2 if own else 1)
        down = np.where(down >= s, down, down + (e - s))
        up, down = (self.order[np.clip(k, 0, len(self.order) - 1)] for k in (up, down))
        return np.where(good, up, -1), np.where(good, (self.x[up] - self.x) % LENGTH, 1e3), np.where(good, down, -1), np.where(good, (self.x - self.x[down]) % LENGTH, 1e3)

    def sort(self) -> None:
        key = (self.rep * LANES + self.lane) * 1e4 + self.x
        self.order = np.argsort(key)
        self.keys = key[self.order]
        edge = np.searchsorted(self.keys, np.arange(self.n * LANES + 1) * 1e4)
        self.start, self.end = edge[:-1], edge[1:]

    def behind(self, leader: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """Acceleration of every vehicle behind `leader` (-1: none)."""
        free = follow(self.v, self.v0, self.headway, np.full(len(self.v), 1e3), np.zeros(len(self.v)))
        return np.where(leader >= 0, follow(self.v, self.v0, self.headway, distance - CAR, self.v - self.v[leader]), free)

    def rates(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For the lane to either side: the rate (1/s) at which each vehicle changes to it, its follower there and the distance to that one."""
        self.sort()
        up, ahead, *_ = self.neighbours(self.lane, own=True)
        now, out = self.behind(up, ahead), []
        for side in (-1, 1):
            to = self.lane + side
            lead, ahead, back, behind = self.neighbours(to)
            then = self.behind(lead, ahead)
            theirs = np.where(back >= 0, follow(self.v[back], self.v0[back], self.headway[back], behind - CAR, self.v[back] - self.v), 0.0)
            room = (to >= 0) & (to < LANES) & ((lead < 0) | (ahead > CAR + 1.5)) & ((back < 0) | (behind > CAR + 1.5)) & (theirs > -SAFE) & (then > -SAFE)
            gain = then - now + 0.2 * np.where(back >= 0, theirs - now[back], 0.0)
            rate = FOR_SPEED * np.clip((gain - 0.05) / 0.5, 0, 1) + FOR_ROUTE * np.exp(self.route[self.rep, np.clip(to, 0, LANES - 1)])
            rate = np.where(room & (self.since >= COOL) & ~(self.sdc & self.stays), rate, 0.0) * np.where((back >= 0) & self.sdc[back], self.wanted, 1.0)
            out.append((rate, back, behind))
        return out

    def step(self, rates: list) -> None:
        go = np.zeros(len(self.x), int)
        for side, (rate, *_) in zip((-1, 1), rates, strict=True):
            go[(self.rng.random(len(rate)) < rate * DT) & (go == 0)] = side
        self.lane += go
        self.since = np.where(go != 0, 0.0, self.since + DT)
        self.sort()
        up, ahead, *_ = self.neighbours(self.lane, own=True)
        self.v = np.maximum(self.v + self.behind(up, ahead) * DT, 0.0)
        self.x = (self.x + self.v * DT) % LENGTH

    def rows(self, rates: list, now: int) -> np.ndarray:
        """stratum, replicate, place of the follower along the road from the SDC, whether its lane is the SDC's, whether that lane holds a vehicle beside
        the SDC, whether it is the SDC, band of the lag gap, probability of the lane change within 0.5 s."""
        at = np.flatnonzero(self.sdc)
        place = (self.x - self.x[at][self.rep] + LENGTH / 2) % LENGTH - LENGTH / 2
        near = (np.abs(place + (self.v - self.v[at][self.rep]) * 3.5) <= 60) & (np.abs(place) <= 60)
        beside = np.zeros((self.n, LANES), bool)
        b = (np.abs(place) <= 15) & (self.lane != self.lane[at][self.rep])
        beside[self.rep[b], self.lane[b]] = True
        out = []
        for side, (rate, back, behind) in zip((-1, 1), rates, strict=True):
            c = np.flatnonzero((back >= 0) & (behind > CAR) & (behind <= 60) & near & ~self.sdc & (self.since >= COOL) & (self.v >= 3))
            f, to = back[c], self.lane[c] + side
            out.append(np.column_stack([self.rep[c] * 10_000 + now, self.rep[c], place[f], to == self.lane[at][self.rep[c]], beside[self.rep[c], to], self.sdc[f],
                                        np.digitize(behind[c] - CAR, CUTS), rate[c] * 0.5]))
        return np.concatenate(out)


def estimates(d: np.ndarray) -> dict:
    """name -> (log odds ratio, variance)"""
    place, own, neighbour, sdc = d[:, 2], d[:, 3] == 1, d[:, 4] == 1, d[:, 5] == 1
    bands = [d[:, 6] == k for k in range(1, len(CUTS) + 1)]
    beside, ahead, behind = ~own & (np.abs(place) <= 15), (place > 15) & (place <= 60), (place < -15) & (place >= -45)

    def fit(keep: np.ndarray, *columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = [c[keep] for c in (*columns, *bands)]
        r = clogit.fit(np.column_stack([c for c in x if c.any()]).astype(float), np.ones(int(keep.sum())), d[keep, 7], d[keep, 0], d[keep, 1])
        return r["beta"], r["cov"]

    out = {}
    for name, (b, v) in {"main": fit(sdc | beside, sdc), "control": fit((place > 15) & (place <= 40), own)}.items():
        out[name] = (b[0], v[0, 0])
    for name, far in (("ahead", ahead), ("ahead_and_behind", ahead | behind)):
        b, v = fit(sdc | beside | far, sdc, sdc | (own & far), far & ~own & ~neighbour, *(far & (place > low) & (place <= high) for low, high in ((15, 30), (30, 60), (-30, -15), (-45, -30))))
        out[f"{name}.lane"], out[f"{name}.beyond_the_lane"] = (b[1], v[1, 1]), (b[0], v[0, 0])
        out[f"{name}.sdc_vs_beside"] = (b[0] + b[1], v[0, 0] + v[1, 1] + 2 * v[0, 1])
    return out


def simulate(n: int, seed: int, **case: float) -> tuple[dict, np.ndarray]:
    """The estimates of one run and the mean speeds of the SDC and of all vehicles."""
    ring, got, speed = Ring(np.random.default_rng(seed), n, **case), [], []
    for k in range(int((WARM + RUN) / DT)):
        rates = ring.rates()
        if k * DT >= WARM and k % EVERY == 0:
            got.append(ring.rows(rates, k // EVERY))
            speed.append([ring.v[ring.sdc].mean(), ring.v.mean()])
        ring.step(rates)
    return estimates(np.concatenate(got)), np.mean(speed, 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replicates", type=int, default=1000)
    a = ap.parse_args(argv)
    res: dict = {"note": "simulated traffic; directions, not sizes", "replicates": a.replicates, "seeds": SEEDS, "cases": {}}
    for name, case in CASES.items():
        runs = [simulate(a.replicates, seed, **case) for seed in SEEDS]
        out = res["cases"][name] = {"speed_m_s": dict(zip(("sdc", "all"), np.round(np.mean([s for _, s in runs], 0), 2).tolist(), strict=True))}
        for k in runs[0][0]:
            log, se = float(np.mean([r[k][0] for r, _ in runs])), float(np.sqrt(sum(r[k][1] for r, _ in runs)) / len(runs))
            out[k] = {"odds_ratio": round(float(np.exp(log)), 3), "se_of_log": round(se, 4)}
        print(name, json.dumps(out), flush=True)
    if a.replicates == 1000:
        with open(OUT, "w") as fh:
            json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
