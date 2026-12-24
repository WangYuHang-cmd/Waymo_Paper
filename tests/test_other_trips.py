"""womdcut.other_trips: the SDC against those beside it at equal habit of the lane and at equal speeds (deviations D6 and V4)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from test_beside import count, near

from womdcut import beside, clogit
from womdcut import like_for_like as lfl
from womdcut import other_trips as ot
from womdcut import record_loss as rl

LANES, INSTANTS = 4, 8


def world(sdc: float, n_seg: int, seed: int, liked: float = 0.0, draws_in: float = 1.0, slower: float = 0.0, n_street: int = 60):
    """Opportunity rows, the same as record_loss.columns() gives them, vehicle records, the table of lanes and the drive of each segment. Every street has LANES
    lanes; at each of INSTANTS instants there are the SDC, a human in the lane to its left or right, one 30 m ahead in the SDC's lane and one 30 m ahead
    in another. The SDC takes some lanes of a street more often than others: with a log odds z of the lane. The odds of a cut-in are `sdc` times as high
    ahead of the SDC, exp(liked z) times in every lane, whoever drives in it, `draws_in` times ahead of the human in the SDC's lane now, and exp(slower) times
    as high for each m/s that a follower is slower than the cutter; the SDC drives at 8 m/s, the humans at 10 +- 2."""
    rng = np.random.default_rng(seed)
    z = np.random.default_rng(99).normal(0.0, 1.2, (n_street, LANES))
    street = rng.integers(0, n_street, n_seg)
    p = np.exp(z[street])
    own = (p.cumsum(1) < rng.random(n_seg)[:, None] * p.sum(1, keepdims=True)).sum(1)
    n, m = n_seg * INSTANTS * 4, 4
    seg, who, t = np.repeat(np.arange(n_seg), INSTANTS * m), np.tile(np.arange(m), n_seg * INSTANTS), np.tile(np.repeat(np.arange(INSTANTS) * 0.5, m), n_seg)
    now = np.repeat(np.arange(n_seg * INSTANTS), m)
    side = np.where(own[seg] == 0, 1, np.where(own[seg] == LANES - 1, -1, np.where(rng.random(n_seg * INSTANTS)[now] < 0.5, 1, -1)))
    other = (own[seg] + rng.integers(1, LANES, n)) % LANES
    lane = np.select([who == 0, who == 1, who == 2], [own[seg], own[seg] + side, own[seg]], other)
    speed, cutter = np.where(who == 0, 8.0, rng.normal(10.0, 2.0, n)), rng.uniform(6.0, 12.0, n)
    gb, vb = rng.integers(0, lfl.GAPS, n), np.repeat(rng.integers(0, lfl.SPEEDS, n_seg), INSTANTS * m)
    log = np.repeat(rng.uniform(-4.6, -3.4, n_seg), INSTANTS * m) + (who == 0) * math.log(sdc) + liked * z[street[seg], lane] + (who == 2) * math.log(draws_in)
    log = log + slower * (cutter - speed) + np.log([0.6, 1.0, 1.2, 1.0, 0.8])[gb]
    y = rng.random(n) < 1 / (1 + np.exp(-log))
    group, line, need, seg_left = np.array([0, 1, 2, 2])[who], rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    x = pd.DataFrame({"uid": seg, "t": t, "cutter_id": 1000 + who, "gb": gb, "vb": vb, "junction": 0, "sdc": (who == 0).astype(int), "y": y.astype(int), "group": group,
                      "lon": np.array([0.0, 5.0, 30.0, 32.0])[who], "lat": np.array([0.0, 3.6, 0.3, 3.6])[who], "near": True, "cell": group * len(rl.DISTANCES), "left": seg_left,
                      "seg_left": seg_left, "need": np.where(y, need, np.nan), "line": np.where(y, line, np.nan), "touch": np.where(y, line, np.nan), "reach": np.where(y, 0.5, np.nan),
                      "inside": False, "lost": False, **{k: rng.normal(size=n) for k in lfl.COVARIATES}}).assign(v_c=cutter, lag_gap=10.0)
    rows = pd.DataFrame({"uid": seg, "t": t, "cutter_id": x["cutter_id"], "follower_id": 100 + who, "lane_b": 7000 + street[seg] % 7 * 10 + lane, "has_lead": 0, "lag_gap": 10.0,
                         "lead_gap": np.nan, "v_f": speed})                                 # two segments give one lane two numbers, and one number to two lanes
    ids = np.r_[100 + np.arange(m), 1000 + np.arange(m)]
    records = pd.DataFrame({"uid": np.repeat(np.arange(n_seg), len(ids)), "object_id": np.tile(ids, n_seg), "length": 4.5, "t_last": 20.0})
    records = records.assign(run_start=[np.zeros(1)] * len(records), run_end=[np.full(1, 20.0)] * len(records))
    lanes = pd.DataFrame({"uid": np.repeat(np.arange(n_seg), LANES), "lane": np.repeat(7000 + street % 7 * 10, LANES) + np.tile(np.arange(LANES), n_seg),
                          "road_lane": np.repeat(street * LANES, LANES) + np.tile(np.arange(LANES), n_seg)})
    return rows, x, records, lanes, pd.Series(np.arange(n_seg) // 2, index=np.arange(n_seg))


def trips(w, cluster: pd.Series | None = None, parts: int = 1) -> ot.Trips:
    rows, x, records, lanes, drive = w
    by_beside, acc = {}, {}
    for part in range(parts):
        i = (x["uid"] % parts == part).to_numpy()
        beside.collect(by_beside, rows[i], x[i], records[records["uid"] % parts == part], count)
        ot.collect(acc, rows[i], x[i])
    return ot.Trips(by_beside, acc, lanes, drive, cluster)


@pytest.fixture(scope="module")
def liked():
    return trips(world(1.0, 6000, seed=1, liked=0.5))


def test_the_habit_takes_out_a_liking_for_the_lanes_that_the_sdc_takes(liked) -> None:
    for rows, most in (("added", 0.25), ("by_place", 0.15)):
        r = liked.models(rows, "completed")
        assert r["nothing"]["sdc"]["log_odds_ratio"] > 0.35 and near(r["habit"]["sdc"], 1.0, most), (rows, r["nothing"], r["habit"])
        assert r["by_habit"]["sdc"]["log"] < -5 * r["by_habit"]["sdc"]["se"] and r["habit"]["habit"]["log_odds_ratio"] > 5 * r["habit"]["habit"]["se"]
    assert r["own_lane"]["own_lane"]["log_odds_ratio"] > 0.3 and near(r["habit"]["own_lane"], 1.0, 0.15) and r["by_habit"]["own_lane"]["log"] < -0.25
    assert ot.case([r, r], "habit") == "b" and ot.case([r, r], "speeds") == "a"


def test_an_effect_of_the_sdc_is_not_taken_for_its_lane() -> None:
    r = trips(world(1.4, 6000, seed=2, draws_in=1.6)).models("by_place", "completed")
    assert near(r["nothing"]["sdc"], 1.4) and near(r["habit"]["sdc"], 1.4, 0.15) and near(r["habit"]["own_lane"], 1.6, 0.15) and near(r["habit"]["habit"], 1.0, 0.15)
    assert ot.case([r, r], "habit") == "a"


def test_the_speeds_and_both() -> None:
    c = trips(world(1.0, 6000, seed=3, liked=0.4, slower=0.15))
    r = c.models("by_place", "completed")
    assert near(r["habit_and_speeds"]["sdc"], 1.0, 0.15) and r["habit"]["sdc"]["log_odds_ratio"] > 0.15 and r["speeds"]["sdc"]["log_odds_ratio"] > 0.2
    assert near(r["habit_and_speeds"]["follower_faster"], math.exp(-0.15), 0.1) and near(r["habit_and_speeds"]["cutter"], 1.0, 0.1)
    # the speeds are those of womdcut.beside, whose model has no own_lane
    for rows, name in (("added", "beside"), ("by_place", "along_the_road")):
        old, x = c.comparison.at_equal_speeds(name), c.among(rows, "completed")
        r = [ot.fit(x[0], x[2], held)[0] for held in (beside.PACE, ())]
        got = lfl.coefficient(r[0])
        assert got["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and got["se"] == pytest.approx(old["se"], rel=1e-6)
        assert ot.change(*r, 0, 0) == pytest.approx({k: old["above_the_one_without"][k] for k in ("log", "se")}, rel=1e-5)
        assert lfl.coefficient(r[1])["log_odds_ratio"] == pytest.approx(c.comparison.odds(name)["log_odds_ratio"], abs=1e-8)


def test_the_habit_by_hand(liked) -> None:
    x, p, rng = liked.rows, liked.places, np.random.default_rng(4)
    for k in rng.choice(len(x), 30, replace=False):
        r = x.iloc[k]
        there = p[(p["road"] == r["road"]) & (p["drive"] != r["drive"])]
        s, h = (there.loc[there["sdc"] == v, "uid"].nunique() for v in (1, 0))
        assert (r["sdc_there"], r["human_there"]) == (s, h) and r["habit"] == pytest.approx(math.log((s + 1) / (h + 1)))
    q = liked.habits()
    assert q["rows_whose_lane_has_no_number"] == 0 and q["sdc"]["habit_mean"] > q["human_beside_sdc"]["habit_mean"] + 0.3 and q["sdc"]["other_segments_median"] > 20


def test_parts_units_and_lanes_without_a_number() -> None:
    w = world(1.0, 400, seed=5, liked=0.5)
    whole = trips(w).models("by_place", "attempts")
    same = trips(w, parts=3).models("by_place", "attempts")
    assert same["habit"]["sdc"]["log_odds_ratio"] == pytest.approx(whole["habit"]["sdc"]["log_odds_ratio"], abs=1e-9) and same["events"] == whole["events"]
    pairs = trips(w, cluster=pd.Series(np.arange(400) // 4, index=np.arange(400))).models("by_place", "attempts")
    assert pairs["habit"]["sdc"]["log_odds_ratio"] == pytest.approx(whole["habit"]["sdc"]["log_odds_ratio"], abs=1e-9) and pairs["habit"]["sdc"]["se"] != whole["habit"]["sdc"]["se"]
    none = trips((*w[:3], w[3].iloc[:0], w[4]))                                    # no lane has a number: nothing is known of other trips
    assert (none.rows["habit"] == 0).all() and none.habits()["rows_whose_lane_has_no_number"] == 1 and none.habits()["sdc"]["without_any"] == 1
    r = none.models("by_place", "attempts")
    assert r["by_habit"]["sdc"] is None or r["by_habit"]["sdc"]["log"] == pytest.approx(0.0, abs=1e-9)


def test_the_change_between_two_models_has_the_error_of_complete_refits() -> None:
    c = trips(world(1.0, 500, seed=6, liked=0.5))
    x, _, w = c.among("by_place", "attempts")
    got, unit = c.models("by_place", "attempts")["by_habit"]["sdc"], x["unit"].to_numpy()
    off = []
    for u in np.unique(unit[w > 0]):
        i = unit != u
        off.append(np.subtract(*(ot.fit(x[i], w[i], ot.MODELS[name])[0]["beta"][0] for name in ("habit", "own_lane"))) - got["log"])
    n = len(np.unique(unit))
    assert got["se"] == pytest.approx(math.sqrt((n - 1) / n * np.square(off).sum()), rel=0.05)


def test_what_a_liking_leaves_in_the_odds_ratio(liked) -> None:
    r = liked.remains(draws=20, single=0.3)
    assert r["draws"] == 20 and r["log_without_the_habit"] > 0.4 and 0 <= r["share_that_stays"] < 0.4 and r["se"]["habit"] < 0.03


def test_no_event_gives_no_number() -> None:
    rows, x, *more = world(1.0, 20, seed=7)
    c = trips((rows, x.assign(y=0, need=np.nan, line=np.nan), *more))                # attempts alone
    r = c.models("by_place", "completed")
    assert r["habit"]["sdc"]["log_odds_ratio"] is None and r["by_habit"]["sdc"] is None and ot.case([r, r], "habit") == "c"
    assert c.models("by_place", "attempts")["habit"]["sdc"]["log_odds_ratio"] is not None


def test_the_case_goes_by_the_larger_of_two_errors() -> None:
    def r(log: float, se: float, change: float, of: float) -> dict:
        return {m: {"sdc": {"log_odds_ratio": log, "se": se}} for m in ("habit", "habit_and_speeds")} | {k: {"sdc": {"log": change, "se": of}} for k in ("by_habit", "by_both")}

    for m in ("habit", "habit_and_speeds"):
        assert ot.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.12, -0.1, 0.03)], m) == "a"
        assert ot.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.16, -0.1, 0.03)], m) == "b" and ot.case([r(0.1, 0.1, -0.1, 0.02), r(0.1, 0.1, -0.1, 0.06)], m) == "c"


def test_the_rows_are_those_of_the_estimators_on_file(liked) -> None:
    for rows, name in ot.ROWS.items():
        for o in ("completed", "attempts"):
            old, r = liked.comparison.odds(name, o), liked.models(rows, o)
            assert r["nothing"]["sdc"]["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and r["nothing"]["sdc"]["se"] == pytest.approx(old["se"], rel=1e-6)
            assert r["events"] == old["events_in_those_strata"]
    assert clogit.fit is ot.clogit.fit
