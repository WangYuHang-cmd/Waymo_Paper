"""womdcut.window_design: the weights make every car count once whatever is drawn around, by enumeration of all starts
and by many draws; entries ahead of the right follower; the limits of the design."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_tgsim as mini  # noqa: E402

from womdcut import tgsim  # noqa: E402
from womdcut import window_design as wd  # noqa: E402

BEFORE, AFTER, LAST = 40, 20, tgsim.STEPS - 1                                   # steps


def around_of(starts: np.ndarray, steps: list[int]) -> list[np.ndarray]:
    return [q for q in (wd.starts_around(starts, k) for k in steps) if q.size]


@pytest.mark.parametrize("steps", [[], [230], [230, 260], [230, 230, 231], [90, 600]])
def test_the_expected_weighted_sum_over_the_draws_is_the_mean_over_all_starts(steps) -> None:
    """All starts of a car in two stretches, any quantity f of a window: the sum over the draws D1 and D2, each start
    with its probability, of weight x f is the mean of f."""
    starts = np.concatenate([np.arange(20, 75), np.arange(110, 300)])
    around, f = around_of(starts, steps), np.random.default_rng(1).normal(size=300)
    expected = sum(np.sum(wd.weights(starts, around, q) * f[q]) / q.size for q in (starts, *around))
    assert expected == pytest.approx(f[starts].mean(), rel=1e-12)
    drawn = wd.weights(starts, around, starts)
    assert (drawn > 0).all() and (drawn <= 1).all() and (len(around) > 0) == (drawn < 1).any()


def test_many_draws_of_a_car_have_the_mean_of_all_its_starts() -> None:
    """Through draw_car, with the merging of equal starts: what depends on a cut-in is estimated without bias and more
    precisely."""
    starts, steps, rng = np.arange(0, 400), np.array([230, 390]), np.random.default_rng(2)
    f = np.isin(np.arange(400), wd.starts_around(starts, 230)) + 0.2 * np.sin(np.arange(400) / 30)
    designed, plain = [], []
    for _ in range(4000):
        d = wd.draw_car(starts, steps, rng)
        assert d["step0"].is_unique and d["random"].sum() == 1 and 1 <= len(d) <= 3
        designed.append((d["weight"] * f[d["step0"]]).sum())
        plain.append(f[d.loc[d["random"], "step0"]].sum())
    for x in (designed, plain):
        assert np.mean(x) == pytest.approx(f.mean(), abs=4 * np.std(x) / np.sqrt(4000))
    assert np.std(designed) < 0.7 * np.std(plain)


def test_two_draws_of_one_start_are_one_window_with_both_weights() -> None:
    d = wd.draw_car(np.array([50]), np.array([100, 110]), np.random.default_rng(0))
    assert d.to_dict("records") == [{"step0": 50, "weight": pytest.approx(1.0), "random": True}]      # one start: it counts once


def test_a_window_around_an_entry_holds_the_time_from_4_s_before_to_2_s_after_it() -> None:
    starts = np.arange(0, 1000)
    got = wd.starts_around(starts, 500)
    assert got[0] == 500 + AFTER - LAST and got[-1] == 500 - BEFORE
    assert wd.starts_around(starts, BEFORE - 1).size == 0 and wd.starts_around(starts, BEFORE).tolist() == [0]


def candidates(cars: dict[int, list[tuple[int, int]]], run: int = 1) -> pd.DataFrame:
    return pd.DataFrame([("mini", run, v, a, b, b - a + 1) for v, q in cars.items() for a, b in q],
                        columns=["site", "run", "vehicle", "first_step", "last_step", "starts"])


def test_a_site_draws_every_car_once_at_random_and_once_per_entry_close_ahead_of_it() -> None:
    c = pd.concat([candidates({v: [(0, 300)] for v in range(10)}), candidates({3: [(0, 50), (200, 260)]}, run=2)])
    entered = pd.DataFrame([(1, 150, 77, 4, 20.0), (1, 220, 78, 4, wd.GAP_M), (1, 150, 77, 5, wd.GAP_M + 0.1), (2, 150, 79, 3, 5.0), (1, 150, 77, 99, 5.0)],
                           columns=["run", "step", "cutter", "follower", "gap_m"])
    assert wd.GAP_M == 60.0
    w = wd.draw_site(c, entered, 100, 7)
    assert list(w.columns) == wd.COLUMNS and w.equals(wd.draw_site(c, entered, 100, 7)) and not w.equals(wd.draw_site(c, entered, 100, 8))
    per = w.groupby(["run", "vehicle"])
    assert len(per) == 11 and (per["random"].sum() == 1).all()
    extra = per.size()[per.size() > 1].index.tolist()
    assert set(extra) <= {(1, 4), (2, 3)} and extra                                       # 5's entry is too far, 99 cannot be a reference
    assert w.loc[(w["run"] == 2), "step0"].map(lambda k: k <= 50 or 200 <= k <= 260).all()
    assert (w.loc[~w["vehicle"].isin([4]) & (w["run"] == 1), "weight"] == 1.0).all()
    few = wd.draw_site(c, entered, 4, 7)
    assert few.groupby(["run", "vehicle"]).ngroups == 4 and few.equals(w[: len(few)])        # the first cars of the same order, all their draws
    drawn = [wd.draw_site(c, entered, 4, seed) for seed in range(40)]
    assert {car for q in drawn for car in zip(q["run"], q["vehicle"], strict=True)} == set(per.groups)      # any car can be among them


def test_entries_name_the_vehicle_directly_behind(tmp_path) -> None:
    """88 enters lane 2 ahead of 77, behind which 66 follows; an automated car's lane change is none."""
    cars = [*mini.traffic(3, n=75), mini.Car(77, 2, 103.0, 24.0, length=4.0), mini.Car(66, 2, 95.0, 24.0), mini.Car(88, 1, 122.0, 24.0, changes=((9.0, 4.0, +1),)),
            mini.Car(99, 3, 140.0, 24.0, changes=((9.0, 4.0, -1),), automated=True)]
    table, roads, _ = mini.site([c for c in cars if c.vehicle < 1000 or not 80 < c.s0 < 150], tmp_path)
    e = wd.entries(tgsim.Run.from_frame(table, roads[0]))
    assert e["cutter"].tolist() == [88] and e["follower"].tolist() == [77]
    assert e["step"].iloc[0] == pytest.approx(110, abs=2) and e["gap_m"].iloc[0] == pytest.approx(19.0 - 4.5, abs=0.3)
