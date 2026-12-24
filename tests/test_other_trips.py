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

LANES, INSTANTS, WIDE = 4, 8, 3.5


def world(sdc: float, n_seg: int, seed: int, liked: float = 0.0, draws_in: float = 1.0, slower: float = 0.0, n_street: int = 60) -> dict:
    """Opportunity rows, the same as record_loss.columns() gives them, vehicle records, and the paths of the SDC. Every street has LANES lanes, a direction and a
    place of its own; each segment passes one of them, for 160 m from a place in its first 50 m. At each of INSTANTS instants there are the SDC, a human in the lane to its
    left or right, one 30 m ahead in the SDC's lane and one 32 m ahead in another. The SDC takes some lanes of a street more often than others: with a log odds z of
    the lane. The odds of a cut-in are `sdc` times as high ahead of the SDC, exp(liked z) times in every lane, whoever drives in it, `draws_in` times ahead of the human
    in the SDC's lane now, and exp(slower) times as high for each m/s that a follower is slower than the cutter; the SDC drives at 8 m/s, the humans at 10 +- 2."""
    rng, of_street = np.random.default_rng(seed), np.random.default_rng(99)
    z, turn = of_street.normal(0.0, 1.2, (n_street, LANES)), of_street.uniform(-math.pi, math.pi, n_street)
    street, start = rng.integers(0, n_street, n_seg), rng.uniform(0.0, 50.0, n_seg)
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
                      "lon": np.array([0.0, 5.0, 30.0, 32.0])[who], "lat": (lane - own[seg]) * WIDE + np.where(who == 0, 0.0, rng.uniform(-0.4, 0.4, n)), "near": True,
                      "cell": group * len(rl.DISTANCES), "left": seg_left, "seg_left": seg_left, "need": np.where(y, need, np.nan), "line": np.where(y, line, np.nan),
                      "touch": np.where(y, line, np.nan), "reach": np.where(y, 0.5, np.nan), "inside": False, "lost": False, **{k: rng.normal(size=n) for k in lfl.COVARIATES}})
    x = x.assign(v_c=cutter, lag_gap=10.0)
    rows = pd.DataFrame({"uid": seg, "t": t, "cutter_id": x["cutter_id"], "follower_id": 100 + who, "lane_b": lane, "has_lead": 0, "lag_gap": 10.0, "lead_gap": np.nan, "v_f": speed})
    ids = np.r_[100 + np.arange(m), 1000 + np.arange(m)]
    records = pd.DataFrame({"uid": np.repeat(np.arange(n_seg), len(ids)), "object_id": np.tile(ids, n_seg), "length": 4.5, "t_last": 20.0})
    records = records.assign(run_start=[np.zeros(1)] * len(records), run_end=[np.full(1, 20.0)] * len(records))
    s, u = np.repeat(np.arange(n_seg), 41), np.tile(np.arange(41), n_seg)                       # along the street, and to the left of its first lane
    forward, left, h = start[s] + 4.0 * u, own[s] * WIDE + rng.uniform(-0.3, 0.3, n_seg)[s], turn[street[s]]
    path = pd.DataFrame({"uid": s, "step": u * 5, "x_cm": np.rint(100 * (forward * np.cos(h) - left * np.sin(h))).astype(int),
                         "y_cm": np.rint(100 * (street[s] // 3 * 1000.0 + forward * np.sin(h) + left * np.cos(h))).astype(int), "heading": h})
    return {"rows": rows, "x": x, "records": records, "path": path, "table": pd.DataFrame({"uid": np.arange(n_seg), "frame": street % 3}),
            "drive": pd.Series(np.arange(n_seg) // 2, index=np.arange(n_seg)), "lane": lane, "street": street, "start": start, "own": own}


def trips(w: dict, parts: int = 1) -> ot.Trips:
    by_beside, uid = {}, w["x"]["uid"].to_numpy()
    for part in range(parts):
        i = uid % parts == part
        beside.collect(by_beside, w["rows"][i], w["x"][i], w["records"][w["records"]["uid"] % parts == part], count)
    return ot.Trips(by_beside, w["path"], w["table"], w["drive"])


@pytest.fixture(scope="module")
def liked() -> ot.Trips:
    return trips(world(1.0, 6000, seed=1, liked=0.5))


def test_the_habit_takes_out_a_liking_for_the_lanes_that_the_sdc_takes(liked) -> None:
    for rows, most in (("added", 0.25), ("by_place", 0.15)):
        r = liked.models(rows, "completed")
        assert r["nothing"]["sdc"]["log_odds_ratio"] > 0.35 and near(r["habit"]["sdc"], 1.0, most), (rows, r["nothing"], r["habit"])
        assert r["by_habit"]["sdc"]["log"] < -5 * r["by_habit"]["sdc"]["se"] and near(r["habit"]["habit"], math.exp(0.5), most)
        odds = [r["habit_in_classes"][k]["log_odds_ratio"] for k in ot.CLASSES]                    # four classes do nearly as much as the slope
        assert near(r["habit_in_classes"]["sdc"], 1.0, 0.25) and 0.1 < odds[0] < odds[1] < odds[2] and r["by_classes"]["sdc"]["log"] < 0.7 * r["by_habit"]["sdc"]["log"]
    assert r["own_lane"]["own_ahead"]["log_odds_ratio"] > 0.3 and near(r["habit"]["own_ahead"], 1.0, 0.15) and r["by_habit"]["own_ahead"]["log"] < -0.25
    assert ot.case([r, r], "habit") == ot.case([r, r], "habit", "own_ahead") == "b" and ot.case([r, r], "speeds") == ot.case([r, r], "speeds", "own_ahead") == "a"
    assert ot.case([r, r], "habit", "own_behind") == "c"                                          # nobody is there


def test_an_effect_of_the_sdc_is_not_taken_for_its_lane() -> None:
    r = trips(world(1.4, 6000, seed=2, draws_in=1.6)).models("by_place", "completed")
    assert near(r["nothing"]["sdc"], 1.4) and near(r["habit"]["sdc"], 1.4, 0.15) and near(r["habit"]["own_ahead"], 1.6, 0.15) and near(r["habit"]["habit"], 1.0, 0.15)
    assert ot.case([r, r], "habit") == ot.case([r, r], "habit", "own_ahead") == "a"


def test_the_speeds_and_both() -> None:
    c = trips(world(1.0, 6000, seed=3, liked=0.4, slower=0.15))
    r = c.models("by_place", "completed")
    assert near(r["habit_and_speeds"]["sdc"], 1.0, 0.15) and r["habit"]["sdc"]["log_odds_ratio"] > 0.15 and r["speeds"]["sdc"]["log_odds_ratio"] > 0.2
    assert near(r["habit_and_speeds"]["follower_faster"], math.exp(-0.15), 0.1) and near(r["habit_and_speeds"]["cutter"], 1.0, 0.1)
    # the speeds are those of womdcut.beside, whose model does not have OWN
    for rows, name in (("added", "beside"), ("by_place", "along_the_road")):
        old, x = c.comparison.at_equal_speeds(name), c.among(rows, "completed")
        r = [ot.fit(x[0], x[2], held)[0] for held in (beside.PACE, ())]
        got = lfl.coefficient(r[0])
        assert got["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and got["se"] == pytest.approx(old["se"], rel=1e-6)
        assert ot.change(*r, 0, 0) == pytest.approx({k: old["above_the_one_without"][k] for k in ("log", "se")}, rel=1e-5)
        assert lfl.coefficient(r[1])["log_odds_ratio"] == pytest.approx(c.comparison.odds(name)["log_odds_ratio"], abs=1e-8)


def test_the_habit_by_hand() -> None:
    w = world(1.0, 900, seed=4)
    c = trips(w)
    x = c.rows.merge(w["x"].assign(lane=w["lane"], step=(w["x"]["t"] * 10).round().astype(int), follower=w["rows"]["follower_id"])[["uid", "step", "follower", "lane"]],
                     on=["uid", "step", "follower"], suffixes=("_code", ""))
    seen = 0
    for k in np.random.default_rng(4).choice(len(x), 60, replace=False):
        r = x.iloc[k]
        u = int(r["uid"])
        place = w["start"][u] + 0.8 * r["step"] + r["lon"]
        there = (w["street"] == w["street"][u]) & (np.arange(900) // 2 != u // 2)
        if (np.abs(place - w["start"][there]) < 8).any() or (np.abs(place - w["start"][there] - 160) < 8).any():
            continue                                                                             # a path that begins or ends right here
        there &= (w["start"] < place) & (place < w["start"] + 160)
        s, t = (there & (w["own"] == r["lane"])).sum(), there.sum()
        assert (r["in_lane"], r["on_road"]) == (s, t) and r["habit"] == pytest.approx(math.log((s + 1) / (t + 3)))
        seen += t > 0
    assert seen > 15
    q = c.habits()
    assert q["sdc"]["habit_mean"] > q["human_beside_sdc"]["habit_mean"] + 0.3 and q["sdc"]["other_trips_median"] > 5 and q["sdc"]["share_in_the_lane"] > 0.3


def test_which_trips_count() -> None:
    def line(uid: int, x0: float, y0: float, turn: float, step_m: float, n: int = 40) -> pd.DataFrame:
        d = np.arange(n) * step_m
        return pd.DataFrame({"uid": uid, "step": np.arange(n) * 5, "x_cm": 100 * (x0 + d * math.cos(turn)), "y_cm": 100 * (y0 + d * math.sin(turn)), "heading": turn})

    at = pd.DataFrame({"x": [100.0, 100.0], "y": [0.0, 3.5], "heading": 0.0, "frame": 0, "drive": 0})
    trip = {"in the lane": line(1, 0, 0.5, 0.0, 5), "next to it": line(2, 0, 3.4, 0.0, 5), "fast, points 15 m apart": line(3, 3, -0.5, 0.0, 15), "the other way": line(4, 200, 0, math.pi, 5),
            "across": line(5, 100, -50, math.pi / 2, 5), "ends before it": line(6, 0, 0, 0.0, 2, 40), "of the same drive": line(7, 0, 0, 0.0, 5), "in another frame": line(8, 0, 0, 0.0, 5),
            "on another road": line(9, 0, 20, 0.0, 5), "at an angle of 20 degrees": line(10, 0, -100 * math.tan(0.35), 0.35, 5),
            "waits there": pd.concat([line(11, 0, 0, 0.0, 5, 21), line(11, 100, 0, 0.0, 0.02, 200).assign(step=lambda d: d["step"] + 105)])}
    want = {1: (1, 0), 2: (0, 1), 3: (1, 0), 10: (1, 0), 11: (1, 0)}                            # in the lane of the first and of the second follower
    for name, p in trip.items():
        uid = int(p["uid"].iloc[0])
        points = ot.along(p).assign(frame=int(uid == 8), drive=0 if uid == 7 else uid)
        got = ot.on_other_trips(at, points, pd.Series(1, index=range(12)))
        assert got[:, 1, 0].tolist() == list(want.get(uid, (0, 0))) and got[:, 1, 1].tolist() == [float(uid in want)] * 2 and not got[:, 0].any(), name
    every = pd.concat([ot.along(p).assign(frame=int(k == 7), drive=0 if k == 6 else k + 1) for k, p in enumerate(trip.values())])
    assert ot.on_other_trips(at, every, pd.Series(np.arange(12) % 2, index=range(12))).sum(1).tolist() == [[4, 5], [1, 5]]
    assert not ot.on_other_trips(at, every.iloc[:0], pd.Series(dtype=int)).any()


def test_parts_units_and_places_that_no_other_trip_passes() -> None:
    w = world(1.0, 400, seed=5, liked=0.5)
    c = trips(w)
    whole = c.models("by_place", "attempts")
    same = trips(w, parts=3).models("by_place", "attempts")
    assert same["habit"]["sdc"]["log_odds_ratio"] == pytest.approx(whole["habit"]["sdc"]["log_odds_ratio"], abs=1e-9) and same["events"] == whole["events"]
    pairs = c.models("by_place", "attempts", pd.Series(np.arange(400) // 4, index=np.arange(400)))
    assert pairs["habit"]["sdc"]["log_odds_ratio"] == pytest.approx(whole["habit"]["sdc"]["log_odds_ratio"], abs=1e-9) and pairs["habit"]["sdc"]["se"] != whole["habit"]["sdc"]["se"]
    turned = trips({**w, "x": w["x"].assign(lon=lambda d: np.where(d["lon"] > 20, d["lon"] - 65, d["lon"]))}).models("by_place", "attempts")  # the same followers, but behind the SDC
    assert turned["own_lane"]["own_behind"] == whole["own_lane"]["own_ahead"] and "own_ahead" not in turned["own_lane"] and "own_behind" not in whole["own_lane"]
    assert set(whole["by_habit"]) == {"sdc", "own_ahead"} and set(turned["by_both"]) == {"sdc", "own_behind"}
    alone = trips({**w, "table": w["table"].assign(frame=np.arange(400))})                         # every segment has coordinates of its own
    assert np.allclose(alone.rows["habit"], math.log(1 / 3)) and alone.habits()["sdc"]["without_another_trip"] == 1
    r = alone.models("by_place", "attempts")
    assert r["by_habit"]["sdc"] is None or r["by_habit"]["sdc"]["log"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="has no unit"):
        c.models("by_place", "attempts", pd.Series(0, index=np.arange(200, 400)))
    with pytest.raises(ValueError, match="rows without a point"):
        trips({**w, "path": w["path"][w["path"]["uid"] != 7]})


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


def test_the_habit_tells_the_lane_of_the_sdc(liked) -> None:
    r = liked.tells()
    share = r["share_of_the_sdc_by_class"]
    assert near(r["slope"], math.e, 0.2) and r["slope"]["se"] < 0.05 and share == sorted(share) and share[0] < 0.25 and share[-1] > 0.7       # a log odds of 1
    blind = trips({**world(1.0, 400, seed=5), "table": pd.DataFrame({"uid": np.arange(400), "frame": np.arange(400)})}).tells()          # no other trip anywhere
    assert blind["slope"]["log_odds_ratio"] is None and blind["share_of_the_sdc_by_class"][0] is None


def test_what_a_liking_leaves_in_the_odds_ratio(liked) -> None:
    r = liked.remains(draws=20)
    assert r["draws"] == 20 and r["log_without_the_habit"] > 0.4 and -0.1 < r["share_that_stays"] < 0.2 and r["se"]["habit"] < 0.03


def test_no_event_gives_no_number() -> None:
    w = world(1.0, 20, seed=7)
    c = trips({**w, "x": w["x"].assign(y=0, need=np.nan, line=np.nan)})               # attempts alone
    r = c.models("by_place", "completed")
    assert r["habit"]["sdc"]["log_odds_ratio"] is None and r["by_habit"]["sdc"] is None and ot.case([r, r], "habit") == "c"
    assert c.models("by_place", "attempts")["habit"]["sdc"]["log_odds_ratio"] is not None


def test_the_case_goes_by_the_larger_of_two_errors() -> None:
    def r(log: float, se: float, change: float, of: float) -> dict:
        return {m: {"sdc": {"log_odds_ratio": log, "se": se}} for m in ("habit", "habit_and_speeds")} | {k: {"sdc": {"log": change, "se": of}} for k in ("by_habit", "by_both")}

    for m in ("habit", "habit_and_speeds"):
        assert ot.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.12, -0.1, 0.03)], m) == "a"
        assert ot.case([r(0.27, 0.12, -0.05, 0.02)], m) == "a" and ot.case([r(0.27, 0.12, -0.1, 0.02)], m) == "b"      # 0.27 - 0.235 = 0.035: more than half of 0.05, not of 0.1
        assert ot.case([r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.16, -0.1, 0.03)], m) == "b" and ot.case([r(0.1, 0.1, -0.1, 0.02), r(0.1, 0.1, -0.1, 0.06)], m) == "c"


def test_the_rows_are_those_of_the_estimators_on_file(liked) -> None:
    for rows, name in ot.ROWS.items():
        for o in ("completed", "attempts"):
            old, r = liked.comparison.odds(name, o), liked.models(rows, o)
            assert r["nothing"]["sdc"]["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and r["nothing"]["sdc"]["se"] == pytest.approx(old["se"], rel=1e-6)
            assert r["events"] == old["events_in_those_strata"]
    assert clogit.fit is ot.clogit.fit
