"""scripts/s56_lane_simulation.py: the traffic behaves, and an ordinary vehicle gets no excess of its own."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("s56", Path(__file__).resolve().parents[1] / "scripts" / "s56_lane_simulation.py")
s56 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s56)


def test_vehicles_neither_collide_nor_leave_the_road() -> None:
    ring = s56.Ring(np.random.default_rng(1), 20)
    changes = 0
    for _ in range(400):
        rates = ring.rates()
        before = ring.lane.copy()
        ring.step(rates)
        changes += int((ring.lane != before).sum())
        assert ((ring.lane >= 0) & (ring.lane < s56.LANES)).all()
    up, ahead, back, behind = ring.neighbours(ring.lane, own=True)
    assert (ahead > s56.CAR * 0.8).all() and (back[up] == np.arange(len(up))).all() and np.allclose(ahead, behind[up]) and 20 < changes < 4000
    assert 5 < ring.v.mean() < 16


def test_only_the_gap_ahead_of_the_sdc_is_sought_after() -> None:
    ring = s56.Ring(np.random.default_rng(4), 30)
    assert (np.bincount(ring.rep, weights=ring.sdc) == 1).all() and set(ring.lane[ring.sdc]) == {0, 1, 2}
    for _ in range(60):
        ring.step(ring.rates())
    plain = ring.rates()
    ring.wanted = 2.0
    for (rate, back, _), (more, *_) in zip(plain, ring.rates(), strict=True):
        ahead_of_it = (back >= 0) & ring.sdc[back]
        assert rate[ahead_of_it].sum() > 0 and np.allclose(more[ahead_of_it], 2 * rate[ahead_of_it]) and (more[~ahead_of_it] == rate[~ahead_of_it]).all()


def test_the_estimates_and_an_sdc_that_stays_in_its_lane() -> None:
    kept, s56.WARM, s56.RUN = (s56.WARM, s56.RUN), 40.0, 60.0
    try:
        est = s56.simulate(150, 3)[0]
    finally:
        s56.WARM, s56.RUN = kept
    assert abs(est["main"][0]) < 4 * np.sqrt(est["main"][1])
    for name in ("ahead", "ahead_and_behind"):
        assert np.isclose(est[f"{name}.sdc_vs_beside"][0], est[f"{name}.lane"][0] + est[f"{name}.beyond_the_lane"][0])
    ring = s56.Ring(np.random.default_rng(2), 10, stays=True, best_lane=True)
    first = ring.lane[ring.sdc].copy()
    assert (first == ring.route.argmax(1)).all() and (np.bincount(ring.rep * s56.LANES + ring.lane) == s56.VEHICLES // s56.LANES).all()
    for _ in range(100):
        ring.step(ring.rates())
    assert (ring.lane[ring.sdc] == first).all()
