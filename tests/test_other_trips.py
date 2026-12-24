"""womdcut.other_trips: the SDC against those beside it at equal habit of the lane and at equal speeds (deviations D6 and V4)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from test_beside import count, near

from womdcut import beside, clogit
from womdcut import lane_match as lm
from womdcut import like_for_like as lfl
from womdcut import other_trips as ot
from womdcut import record_loss as rl

LANES, INSTANTS, WIDE = 4, 8, 3.5


def world(sdc: float, n_seg: int, seed: int, liked: float = 0.0, draws_in: float = 1.0, slower: float = 0.0, n_street: int = 60, room: float = 0.0) -> dict:
    """Opportunity rows, the same as record_loss.columns() gives them, vehicle records, and the paths of the SDC. Every street has LANES lanes, a direction and a
    place of its own; each segment passes one of them, for 160 m from a place in its first 50 m. At each of INSTANTS instants there are the SDC, a human in the lane to its
    left or right, one 30 m ahead in the SDC's lane and one 32 m ahead in another. The SDC takes some lanes of a street more often than others: with a log odds z of
    the lane. The odds of a cut-in are `sdc` times as high ahead of the SDC, exp(liked z) times in every lane, whoever drives in it, `draws_in` times ahead of the human
    in the SDC's lane now, and exp(slower) times as high for each m/s that a follower is slower than the cutter; the SDC drives at 8 m/s, the humans at 10 +- 2.
    With `room` there is a vehicle ahead of every follower, 45 to 95 m ahead of the SDC and 15 to 65 m ahead of a human, and the odds are exp(room) times as high for each 10 m of it."""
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
    free = np.where(who == 0, 30.0, 0.0) + np.random.default_rng(seed + 1000).uniform(15.0, 65.0, n)
    log = log + slower * (cutter - speed) + np.log([0.6, 1.0, 1.2, 1.0, 0.8])[gb] + room * (free - 40) / 10
    y = rng.random(n) < 1 / (1 + np.exp(-log))
    group, line, need, seg_left = np.array([0, 1, 2, 2])[who], rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    x = pd.DataFrame({"uid": seg, "t": t, "cutter_id": 1000 + who, "gb": gb, "vb": vb, "junction": 0, "sdc": (who == 0).astype(int), "y": y.astype(int), "group": group,
                      "lon": np.array([0.0, 5.0, 30.0, 32.0])[who], "lat": (lane - own[seg]) * WIDE + np.where(who == 0, 0.0, rng.uniform(-0.4, 0.4, n)), "near": True,
                      "cell": group * len(rl.DISTANCES), "left": seg_left, "seg_left": seg_left, "need": np.where(y, need, np.nan), "line": np.where(y, line, np.nan),
                      "touch": np.where(y, line, np.nan), "reach": np.where(y, 0.5, np.nan), "inside": False, "lost": False, **{k: rng.normal(size=n) for k in lfl.COVARIATES}})
    x = x.assign(v_c=cutter, lag_gap=10.0)
    rows = pd.DataFrame({"uid": seg, "t": t, "cutter_id": x["cutter_id"], "follower_id": 100 + who, "lane_b": lane, "has_lead": int(room != 0), "lag_gap": 10.0,
                         "lead_gap": free - 10.0 - 4.5 if room else np.nan, "v_f": speed})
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


def letter(r: dict, model: str, of: str = "sdc") -> str:
    return ot.case([r, r], of, (model,))["case"]


@pytest.fixture(scope="module")
def liked() -> ot.Trips:
    return trips(world(1.0, 6000, seed=1, liked=0.5))


def in_d5(w: dict, c: ot.Trips) -> tuple[pd.DataFrame, dict]:
    """The rows of D5's model of the lane with what is held, and their curves: of the two followers farther ahead (both at 30 m here, so that the place does not
    tell the lane) one is in the SDC's lane, the other in that of the human beside the SDC or in a third."""
    x = w["x"].assign(follower_id=w["rows"]["follower_id"], speed=w["rows"]["v_f"], gap=beside.room_ahead(w["rows"], w["records"]), lane=w["lane"], step=(w["x"]["t"] * 10).round().astype(int), lon=w["x"]["lon"].clip(upper=30.0))
    beside_it = x[x["follower_id"] == 101].set_index(["uid", "step"])["lane"]
    code = x.assign(code=np.where(x["follower_id"] == 102, 0, np.where(x["lane"] == beside_it.reindex(pd.MultiIndex.from_frame(x[["uid", "step"]])).to_numpy(), 1, 2)))
    code = code.set_index(["uid", "step", "follower_id"])["code"]
    g = x[x["follower_id"].isin((100, 101))].groupby(["uid", "follower_id"])
    records = pd.DataFrame({"grid_t": g["t"].agg(list), "place_lon": g["lon"].agg(list), "place_lat": g["lat"].agg(list)}).reset_index().rename(columns={"follower_id": "object_id"})
    records = records.assign(is_sdc=records["object_id"] == 100, with_sdc=[np.ones(INSTANTS, int)] * len(records))
    acc: dict = {}
    lm.collect(acc, x, records, lambda rows, _: code.reindex(pd.MultiIndex.from_frame(rows[["uid", "step", "follower_id"]])).to_numpy())
    return c.held(lm.frames(acc)["together"]), {k: lm.curves(acc["records"], k) for k in lm.SOURCES}


def test_the_habit_and_the_speeds_in_the_model_of_the_lane(liked) -> None:
    rows, weigh = in_d5(world(1.0, 6000, seed=1, liked=0.5), liked)
    r, old = ot.lane_models(rows, weigh, "completed"), lm.together(rows, weigh, lm.ALONG["ahead"], "map", "completed")
    for k in ot.RATIOS:                                                                          # nothing held: D5's own numbers
        assert r["nothing"][k]["log_odds_ratio"] == pytest.approx(old[k]["log_odds_ratio"], abs=1e-8) and r["nothing"][k]["se"] == pytest.approx(old[k]["se"], rel=1e-6)
        assert near(r["habit"][k], 1.0, 0.15)
    assert r["nothing"]["lane"]["log_odds_ratio"] > 0.3 and letter(r, "habit", "lane") == "b" and letter(r, "speeds", "lane") == "a"
    left = liked.remains_in_the_lane(rows, weigh, draws=1)
    assert set(left) == set(ot.RATIOS) and left["lane"]["habit_from_half_of_them"]["log_without_the_habit"] > 0.3 and abs(left["lane"]["habit_from_half_of_them"]["share_that_stays"]) < 0.2

    w = world(1.4, 6000, seed=2, draws_in=1.6, slower=0.1)
    r = ot.lane_models(*in_d5(w, trips(w)), "completed")
    assert near(r["all"]["lane"], 1.6, 0.15) and near(r["all"]["sdc_vs_beside"], 1.4, 0.15) and near(r["all"]["beyond_the_lane"], 1.4 / 1.6, 0.15)
    assert letter(r, "habit", "lane") == "a" and r["by_speeds"]["sdc_vs_beside"]["log"] < -0.1 and abs(r["by_speeds"]["lane"]["log"]) < 0.05


def test_the_change_of_a_ratio_of_the_lane_has_the_error_of_complete_refits() -> None:
    w = world(1.0, 400, seed=6, liked=0.5)
    rows, weigh = in_d5(w, trips(w))
    got, unit = ot.lane_models(rows, weigh, "attempts"), rows["unit"].to_numpy()
    kept = rows.loc[lm.together(rows, weigh, lm.ALONG["ahead"], "map", "attempts", models={"nothing": ()})["fits"]["nothing"]["rows"], "unit"].to_numpy()
    logs = [ot.lane_models(rows[unit != u], weigh, "attempts") for u in np.unique(kept)]
    n = len(logs)
    for k in ot.RATIOS:
        off = np.array([r["habit"][k]["log_odds_ratio"] - r["nothing"][k]["log_odds_ratio"] for r in logs]) - got["by_habit"][k]["log"]
        assert got["by_habit"][k]["se"] == pytest.approx(math.sqrt((n - 1) / n * np.square(off).sum()), rel=0.06), k


def test_where_nobody_is_beside_the_sdc() -> None:
    w = world(1.5, 6000, seed=9, liked=0.3)
    x = w["x"]
    i = ~((x["group"] == 1) & (x["uid"] % 2 == 0)).to_numpy()                                   # in half of the segments
    r = trips({**w, "x": x[i], "rows": w["rows"][i]}).models("by_place", "attempts")
    for name in ("apart", "all_apart"):
        assert (near(r[name]["sdc"], 1.5, 0.15) and near(r[name]["sdc_where_nobody_is_beside_it"], 1.5, 0.15)) == (name != "apart"), name             # the lanes are liked
        a, b = r[name]["sdc"]["log_odds_ratio"], r[name]["sdc_where_nobody_is_beside_it"]["log_odds_ratio"]
        assert b - a == pytest.approx(r[name]["sdc_alone"]["log_odds_ratio"], abs=1e-9)
    assert "sdc_alone" not in trips(w).models("added", "attempts")["apart"]                      # somebody is beside it at every instant that counts there


def test_the_habit_takes_out_a_liking_for_the_lanes_that_the_sdc_takes(liked) -> None:
    for rows, most in (("added", 0.25), ("by_place", 0.15)):
        r = liked.models(rows, "completed")
        assert r["nothing"]["sdc"]["log_odds_ratio"] > 0.35 and near(r["habit"]["sdc"], 1.0, most), (rows, r["nothing"], r["habit"])
        assert r["by_habit"]["sdc"]["log"] < -5 * r["by_habit"]["sdc"]["se"] and near(r["habit"]["habit"], math.exp(0.5), most)
        odds = [r["habit_in_classes"][k]["log_odds_ratio"] for k in ot.CLASSES]                    # four classes do nearly as much as the slope
        assert near(r["habit_in_classes"]["sdc"], 1.0, 0.25) and 0.1 < odds[0] < odds[1] < odds[2] and r["by_classes"]["sdc"]["log"] < 0.7 * r["by_habit"]["sdc"]["log"]
    assert r["own_lane"]["own_ahead"]["log_odds_ratio"] > 0.3 and near(r["habit"]["own_ahead"], 1.0, 0.15) and r["by_habit"]["own_ahead"]["log"] < -0.25
    assert letter(r, "habit") == letter(r, "habit", "own_ahead") == "b" and letter(r, "speeds") == letter(r, "speeds", "own_ahead") == "a"
    assert letter(r, "habit", "own_behind") == "c"                                                # nobody is there


def test_an_effect_of_the_sdc_is_not_taken_for_its_lane() -> None:
    r = trips(world(1.4, 6000, seed=2, draws_in=1.6)).models("by_place", "completed")
    assert near(r["nothing"]["sdc"], 1.4) and near(r["habit"]["sdc"], 1.4, 0.15) and near(r["habit"]["own_ahead"], 1.6, 0.15) and near(r["habit"]["habit"], 1.0, 0.15)
    assert letter(r, "habit") == letter(r, "habit", "own_ahead") == "a"


def test_the_speeds_and_both() -> None:
    c = trips(world(1.0, 6000, seed=3, liked=0.4, slower=0.15))
    r = c.models("by_place", "completed")
    assert near(r["all"]["sdc"], 1.0, 0.15) and r["habit"]["sdc"]["log_odds_ratio"] > 0.15 and r["speeds"]["sdc"]["log_odds_ratio"] > 0.2
    assert near(r["all"]["follower_faster"], math.exp(-0.15), 0.1) and near(r["all"]["cutter"], 1.0, 0.1)
    # the speeds are those of womdcut.beside, whose model does not have OWN
    for rows, name in (("added", "beside"), ("by_place", "along_the_road")):
        old, x = c.comparison.at_equal_speeds(name), c.among(rows, "completed")
        r = [ot.fit(x[0], x[2], held)[0] for held in (beside.PACE, ())]
        got = lfl.coefficient(r[0])
        assert got["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and got["se"] == pytest.approx(old["se"], rel=1e-6)
        assert ot.change(*r, 0, 0) == pytest.approx({k: old["above_the_one_without"][k] for k in ("log", "se")}, rel=1e-5)
        assert lfl.coefficient(r[1])["log_odds_ratio"] == pytest.approx(c.comparison.odds(name)["log_odds_ratio"], abs=1e-8)


def test_the_room_ahead() -> None:
    w = world(1.0, 6000, seed=12, slower=0.1, room=0.12)
    c = trips(w)
    r = c.models("by_place", "completed")
    assert r["speeds"]["sdc"]["log_odds_ratio"] > 0.25 and r["room"]["sdc"]["log_odds_ratio"] > 0.1 and near(r["speeds_and_room"]["sdc"], 1.0, 0.15) and near(r["all"]["sdc"], 1.0, 0.15)
    assert letter(r, "speeds_and_room") == letter(r, "all") == ot.case([r, r])["case"] == "b" and r["by_all"]["sdc"]["log"] < r["by_room"]["sdc"]["log"] < -0.2
    lane, weigh = in_d5(w, c)
    q = ot.lane_models(lane, weigh, "completed")
    assert q["nothing"]["sdc_vs_beside"]["log_odds_ratio"] > 0.3 and near(q["all"]["sdc_vs_beside"], 1.0, 0.15) and near(q["all_in_curves"]["sdc_vs_beside"], 1.0, 0.15)
    assert c.rows["gap"].between(15.0, 95.0).all() and c.rows["gap"].nunique() > 1000 and np.array_equal(c.rows["room"], np.rint(c.rows["gap"]) / 10)


def test_the_curves_are_cubic_between_the_knots_and_straight_outside() -> None:
    at = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])
    v = np.linspace(-12.0, 14.0, 2601)
    c = ot.curve(v, at)
    assert np.array_equal(c[:, 0], v) and np.linalg.matrix_rank(np.column_stack([np.ones(len(v)), c])) == 5
    second = np.diff(c, 2, axis=0) / 0.01 ** 2                                                    # continuous, and 0 outside
    outside = (v[1:-1] < at[0] - 0.02) | (v[1:-1] > at[-1] + 0.02)
    assert np.abs(second[outside]).max() < 1e-6 and np.abs(np.diff(second, axis=0)).max() < 0.02 and np.abs(second[~outside][:, 1:]).max(0).min() > 0.05
    assert not ot.curve(v, at[:2])[:, 1:].any() and np.array_equal(ot.curve(v, at[:3])[:, 2:], np.zeros((len(v), 2)))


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
        got = ot.passes(at, ot.along(p).assign(frame=int(uid == 8), drive=0 if uid == 7 else uid))
        assert ot.trips_of(got, 2).tolist() == [[s, float(uid in want)] for s in want.get(uid, (0, 0))] and set(got["drive"]) == ({uid} if uid in want else set()), name
    every = pd.concat([ot.along(p).assign(frame=int(k == 7), drive=0 if k == 6 else k + 1) for k, p in enumerate(trip.values())])
    got = ot.passes(at, every)
    assert ot.trips_of(got, 2).tolist() == [[4, 5], [1, 5]] and ot.trips_of(got, 2, got["drive"].to_numpy() != 2).tolist() == [[4, 4], [0, 4]]
    assert ot.trips_of(ot.passes(at, every.iloc[:0]), 2).tolist() == [[0, 0], [0, 0]]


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
    assert set(whole["by_habit"]) == {"sdc", "own_ahead"} and set(turned["by_all"]) == {"sdc", "own_behind"}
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


def test_the_change_of_a_later_coefficient_where_an_earlier_one_has_no_variance() -> None:
    w = world(1.0, 900, seed=11, liked=0.5)                                                     # nobody cuts in ahead of the follower that is ahead in the SDC's lane; the
    x = w["x"].assign(y=np.where(w["x"]["cutter_id"] == 1002, 0, w["x"]["y"]), touch=np.where(w["x"]["cutter_id"] == 1002, np.nan, w["x"]["touch"]))       # last one is
    last, third = (x["cutter_id"] == 1003).to_numpy(), x["uid"].to_numpy() % 3                    # ahead in another lane, behind in the SDC's or behind in another, by segment
    x = x.assign(lon=np.where(last & (third > 0), -30.0, x["lon"]), lat=np.where(last & (third == 1), 0.2, x["lat"]))
    c = trips({**w, "x": x})
    q, _, weight = c.among("by_place", "attempts")
    (a, names), (b, _) = (ot.fit(q, weight, ot.MODELS[m]) for m in ("habit", "own_lane"))
    k = names.index("own_behind")
    assert names[1] == "own_ahead" and np.isnan(a["cov"][1, 1]) and np.isfinite(a["cov"][k, k])
    got = c.models("by_place", "attempts")
    assert got["habit"]["own_ahead"] == {"log_odds_ratio": None} and got["by_habit"]["own_ahead"] is None
    off = [clogit.moves(r["score"], r["information"], np.arange(len(r["score"])))[0][:, k - 1] for r in (a, b)]      # the columns of the coefficients with a variance
    assert got["by_habit"]["own_behind"]["se"] == pytest.approx(ot.jackknife(off[0] - off[1]))


def test_the_habit_tells_the_lane_of_the_sdc(liked) -> None:
    r = liked.tells()
    share = r["share_of_the_sdc_by_class"]
    assert near(r["slope"], math.e, 0.2) and r["slope"]["se"] < 0.05 and share == sorted(share) and share[0] < 0.25 and share[-1] > 0.7       # a log odds of 1
    blind = trips({**world(1.0, 400, seed=5), "table": pd.DataFrame({"uid": np.arange(400), "frame": np.arange(400)})}).tells()          # no other trip anywhere
    assert blind["slope"]["log_odds_ratio"] is None and blind["share_of_the_sdc_by_class"][0] is None


def test_what_a_liking_leaves_in_the_odds_ratio(liked) -> None:
    most, half, few = (liked.remains(draws=1)[k] for k in ot.PARTS.values())
    assert all(r["draws"] == 50 and r["se"] < 0.1 for r in (most, half, few)) and -0.1 < most["share_that_stays"] < 0.2 and -0.1 < half["share_that_stays"] < 0.2
    assert 0.2 < most["log_without_the_habit"] < half["log_without_the_habit"] < few["log_without_the_habit"]       # the few trips of the liking tell less of the lanes


def test_no_event_gives_no_number() -> None:
    w = world(1.0, 20, seed=7)
    c = trips({**w, "x": w["x"].assign(y=0, need=np.nan, line=np.nan)})               # attempts alone
    r = c.models("by_place", "completed")
    assert r["habit"]["sdc"]["log_odds_ratio"] is None and r["by_habit"]["sdc"] is None and ot.case([r, r], models=("habit",)) == ot.case([r, r]) == {"case": "c", "by_model": None}
    assert c.models("by_place", "attempts")["habit"]["sdc"]["log_odds_ratio"] is not None


def test_the_case_goes_by_the_larger_of_two_errors_and_a_needs_both_models() -> None:
    def r(log: float, se: float, change: float, of: float) -> dict:
        held = ("habit", *ot.READ)
        return {m: {"sdc": {"log_odds_ratio": log, "se": se, "se_jackknife": se * 0.9}} for m in held} | {ot.OF[m]: {"sdc": {"log": change, "se": of}} for m in held}

    def read(models: tuple[str, ...], *over: dict) -> tuple[str, bool]:
        q = ot.case(list(over), models=models)
        return q["case"], all(m["above_1_as_it_is"] for m in q["by_model"].values())

    for ms in (("habit",), ot.READ):
        assert read(ms, r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.12, -0.1, 0.03)) == ("a", True) and read(ms, r(0.3, 0.1, 0.1, 0.02)) == ("a", True)
        assert read(ms, r(0.27, 0.12, -0.05, 0.02)) == ("a", True) and read(ms, r(0.27, 0.12, -0.1, 0.02)) == ("b", True)      # 0.27 - 0.235 = 0.035: more than half of 0.05, not of 0.1
        assert read(ms, r(0.3, 0.1, -0.1, 0.02), r(0.3, 0.16, -0.1, 0.03)) == ("b", False) and read(ms, r(0.1, 0.1, -0.1, 0.02), r(0.1, 0.1, -0.1, 0.06)) == ("c", False)
        wide = r(0.3, 0.1, -0.1, 0.02)
        wide[ms[-1]]["sdc"]["se_jackknife"] = 0.16                                                  # or that of the jackknife
        assert read(ms, wide, r(0.3, 0.1, -0.1, 0.02)) == ("b", False)
    for m in ot.READ:                                                                               # an excess that is left with the room held alone, or without it alone
        one = r(0.3, 0.1, 0.1, 0.02)
        one[m]["sdc"]["log_odds_ratio"] = 0.1
        assert read(ot.READ, one) == ("c", False)
        one[ot.OF[m]]["sdc"]["log"] = -0.1
        assert read(ot.READ, one) == ("b", False)
        assert {k: v["change_below_0"] for k, v in ot.case([one])["by_model"].items()} == {k: k == m for k in ot.READ}


def test_the_rows_are_those_of_the_estimators_on_file(liked) -> None:
    for rows, name in ot.ROWS.items():
        for o in ("completed", "attempts"):
            old, r = liked.comparison.odds(name, o), liked.models(rows, o)
            assert r["nothing"]["sdc"]["log_odds_ratio"] == pytest.approx(old["log_odds_ratio"], abs=1e-8) and r["nothing"]["sdc"]["se"] == pytest.approx(old["se"], rel=1e-6)
            assert r["events"] == old["events_in_those_strata"]
    assert clogit.fit is ot.clogit.fit
