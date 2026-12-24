"""scripts/s57_nuplan_design.py: nothing of the ego's outcomes is read, and a simulated study has the cut-ins it is told to have."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import beside
from womdcut import nuplan_h1 as nh

_spec = importlib.util.spec_from_file_location("s57", Path(__file__).resolve().parents[1] / "scripts" / "s57_nuplan_design.py")
s57 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s57)


def test_the_outcomes_of_the_ego_are_blanked() -> None:
    alike = pd.DataFrame({"sdc": [1, 0], "y": [1, 1], "inside": [1, 1], **{k: [1.0, 2.0] for k in ("touch", "reach", "need", "line")}})
    p = s57.blank(nh.Part(**{f: None for f in nh.Part._fields} | {"alike": alike, "h1": pd.DataFrame({"y": [1, 1]})}))
    ego, other = p.alike.iloc[0], p.alike.iloc[1]
    assert ego["y"] == 0 and ego["inside"] == 0 and ego[["touch", "reach", "need", "line"]].isna().all() and p.h1["y"].tolist() == [0, 1]
    assert other[["y", "inside", "touch", "reach", "need", "line"]].tolist() == [1, 1, 2.0, 2.0, 2.0, 2.0]


N = 4000                                                             # instants with the ego (row 0) and three human followers, 20 drives, 10 stretches of road


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    d = pd.DataFrame({"now": np.repeat(np.arange(N), 4), "sdc": np.tile([1, 0, 0, 0], N), "kerb": np.tile(np.arange(4) % beside.KERB, N)})
    return d.assign(unit=d["now"] % 20, street=d["now"] // 20 % 10, smaller=d["now"] // 20 % 30, square=d["now"] // 10 % 20, lane=lambda x: x["street"] * 4 + x["kerb"], day=d["now"] % 5)


@pytest.fixture(scope="module")
def drives() -> pd.DataFrame:
    return pd.DataFrame({"hours": np.linspace(0.5, 1.5, 30), "shift": np.arange(30) // 3, "date": np.arange(30) // 12})


@pytest.mark.parametrize("case", [s57.Case(2.0), s57.Case(over_days=0.5), s57.Case(of_a_square=0.75), s57.Case(1.5, of_a_lane=0.9)])
def test_a_study_has_the_cut_ins_that_its_case_asks_for(d, drives, case) -> None:
    rng, start = np.random.default_rng(1), np.arange(0, 4 * N + 1, 4)
    x = pd.concat([s57.study(d, start, np.ones(len(d)), 0.01, 5.5, drives, case, rng).assign(run=k) for k in range(20)])
    cut_ins = x[x["event"]].groupby("sdc").size() / 20
    assert cut_ins[0] == pytest.approx(3 * N * 0.01 * 5.5, rel=0.15) and cut_ins[1] == pytest.approx(N * 0.01 * 5.5 * case.ratio, rel=0.2)
    assert x.groupby(["run", "now"])["event"].any().all() and set(x["unit"]) == set(range(10)) and set(x["day"]) == {0, 1, 2}
    assert (x["unit"] // 4 == x["day"]).all() and x.groupby(["run", "now"])["unit"].nunique().max() == 1            # the days of a vehicle are those of its drives


def test_single_lanes_have_odds_of_their_own_and_as_many_cut_ins(d) -> None:
    odds, rng = np.random.default_rng(2).uniform(0.5, 2.0, len(d)), np.random.default_rng(3)
    assert s57.liked(d, odds, ["lane"], 0.0, rng) is odds
    new = s57.liked(d, odds, ["street", "kerb"], 0.9, rng)
    factor = pd.Series(new / odds).groupby(d["lane"].to_numpy())
    assert new.sum() == pytest.approx(odds.sum()) and factor.std().max() < 1e-9 and 0.6 < np.log(factor.first()).std() < 1.2


def test_the_errors_of_the_planned_estimator_go_by_the_stretches_of_road(d) -> None:
    rng = np.random.default_rng(4)
    like = np.exp(rng.normal(0, 0.8, 10))[d["street"]] ** (d["sdc"] == 1)                                 # drivers like the ego's place in some stretches
    x = d.assign(band=0, group=np.tile([0, 1, 1, 2], N), lat=np.tile([0.0, 3.5, -3.5, 3.5], N), lon=np.tile([0.0, 5.0, -5.0, 30.0], N),
                 kerb=rng.integers(0, beside.KERB, len(d))).assign(lane=lambda x: x["street"] * beside.KERB + x["kerb"])
    event = rng.random(len(x)) < 0.04 * like
    got = s57.estimate(x, event, np.ones(len(x)))
    planned, days, smaller = (got[k] for k in (nh.PRIMARY, s57.BY_DAY, s57.SMALLER))
    assert planned["log_odds_ratio"] == days["log_odds_ratio"] == pytest.approx(smaller["log_odds_ratio"]) and "df" not in days
    assert planned["se"] > 1.3 * days["se"] and planned["df"] <= 9 and planned["se"] != smaller["se"] and set(got) == {*beside.ESTIMATORS, s57.BY_DAY, s57.SMALLER}
    s = s57.summary([got, got], 1.0)
    assert s[nh.PRIMARY]["mean_df"] == round(planned["df"], 1) and "mean_df" not in s[s57.BY_DAY]


def test_how_far_lanes_reach_over_the_stretches() -> None:
    x = pd.DataFrame({"lane": [0, 0, 0, 0, 1, 1, 2], "street": [0, 0, 0, 1, 1, 2, 5]})
    assert s57.outside(x, "street") == round(2 / 7, 4)


def test_the_square_of_an_instant(monkeypatch) -> None:
    class Segment:
        sdc_track_index = 0

        def __init__(self, uid: int, x: list[float], heading: float) -> None:
            self.uid, self.x, self.heading = uid, x, np.full((1, len(x)), heading)

        def global_xy(self, track: int) -> np.ndarray:
            return np.column_stack([self.x, np.zeros(len(self.x))])

    parts = {0: [Segment(5, [0.0, 31.0, 32.0], 0.1), Segment(6, [33.0, -31.0], -0.1)], 1: [Segment(7, [0.0], np.pi), Segment(8, [0.0], -3.1)]}
    monkeypatch.setattr(s57.store, "list_parts", lambda split, root: list(parts))
    monkeypatch.setattr(s57.store, "read_part", lambda split, part, root, with_map: parts[part])
    got = s57.squares(Path("nowhere"))
    assert got[5].tolist() == [0, 0, 1] and got[6].tolist() == [1, 0] and got[7].tolist() == got[8].tolist() == [2]


def test_the_drives_of_a_city(monkeypatch) -> None:
    links = pd.DataFrame({"uid": range(6), "drive": ["a", "a", "b", "c", "c", "d"], "vehicle": [1, 1, 1, 2, 2, 1], "city": ["las_vegas"] * 5 + ["boston"], "duration_s": 1800.0,
                          "start_us": 1_622_570_000_000_000})
    monkeypatch.setattr(s57.s62, "segments", lambda root: (links, links[:0]))
    got = s57.fleet()
    assert got["hours"].tolist() == [1.0, 0.5, 1.0] and got["shift"].tolist() == [0, 0, 1] and got["date"].tolist() == [0, 0, 0]
