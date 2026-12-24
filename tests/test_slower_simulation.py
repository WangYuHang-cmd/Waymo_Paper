"""scripts/s66_slower_simulation.py: what a slower SDC does to its odds ratio in simulated traffic goes with the speeds and the room, and not with the speeds alone;
but with the room held, a lane that drivers like makes an excess of its own."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from womdcut import paths

SPEC = importlib.util.spec_from_file_location("s66", Path(__file__).resolve().parents[1] / "scripts" / "s66_slower_simulation.py")
s66 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s66)


def test_the_rows_are_those_of_s56_with_the_speeds_and_the_room() -> None:
    s56 = s66._s56()
    ring = s56.Ring(np.random.default_rng(2), 20)
    for _ in range(60):
        ring.step(ring.rates())
    rates = ring.rates()
    d, old = s66.rows(s56, ring, rates, 5), ring.rows(rates, 5)
    assert np.array_equal(d.iloc[:, :8].to_numpy(float), old) and len(d) > 100
    assert d["speed"].between(0, 21).all() and (d["v_c"] >= 3).all() and d["gap"].between(0, 100).all()
    s = d[d["sdc"] == 1].iloc[0]                                                                  # the SDC's own speed and room
    i = np.flatnonzero(ring.sdc & (ring.rep == s["replicate"]))[0]
    lane = np.flatnonzero((ring.rep == s["replicate"]) & (ring.lane == ring.lane[i]) & (np.arange(len(ring.x)) != i))
    assert s["speed"] == ring.v[i] and s["gap"] == pytest.approx(min(((ring.x[lane] - ring.x[i]) % s56.LENGTH).min() - s56.CAR, 100.0))


def test_the_model_without_anything_held_is_that_of_s56_and_the_room_takes_out_what_a_slower_vehicle_does() -> None:
    s56 = s66._s56()
    kept, s56.WARM, s56.RUN = (s56.WARM, s56.RUN), 60.0, 80.0
    r, old = s66.simulate(s56, 150, 3, s56.CASES["20_percent_slower"]), s56.simulate(150, 3, **s56.CASES["20_percent_slower"])[0]
    s56.WARM, s56.RUN = kept
    for name, k in (("added", "main"), ("lane", "ahead.lane"), ("beyond_the_lane", "ahead.beyond_the_lane"), ("sdc_vs_beside", "ahead.sdc_vs_beside")):
        assert r[name]["nothing"][0] == pytest.approx(old[k][0], abs=2e-3), name                    # its rows are kept with less precision
    for rows in ("added", "by_place"):
        assert r[rows]["nothing"][0] > r[rows]["speeds"][0] + 0.1 > r[rows]["speeds_and_room"][0] + 0.3, (rows, r[rows])


def test_the_result_on_file() -> None:
    d = json.loads((paths.CODE / "results" / "dev" / "slower_simulation.json").read_text())["cases"]
    old = json.loads((paths.CODE / "results" / "dev" / "lane_simulation.json").read_text())["cases"]
    assert list(d) == list(s66._s56().CASES)
    for name, r in d.items():
        assert r["added"]["nothing"]["odds_ratio"] == pytest.approx(old[name]["main"]["odds_ratio"], abs=3e-3)
        for rows in ("added", "by_place"):                                                        # nobody knows the SDC: nowhere is an excess left in both ways
            assert name == "sought_after" or min(r[rows][held]["odds_ratio"] for held in ("speeds", "speeds_and_room")) < 1.1, (name, rows)
    slow, sought, liked = d["10_percent_slower"], d["sought_after"], d["in_the_lane_most_entered"]
    assert min(liked[k]["speeds_and_room"]["odds_ratio"] for k in ("added", "by_place")) > 1.15 > 1.1 > max(liked[k]["nothing"]["odds_ratio"] for k in ("added", "by_place"))
    assert slow["added"]["speeds"]["odds_ratio"] > 1.25 and slow["added"]["speeds_and_room"]["odds_ratio"] < 1.1 and slow["by_place"]["speeds_and_room"]["odds_ratio"] < 1.1
    assert sought["added"]["speeds_and_room"]["odds_ratio"] > d["ordinary"]["added"]["speeds_and_room"]["odds_ratio"] * 1.15              # what drivers do seek stays
