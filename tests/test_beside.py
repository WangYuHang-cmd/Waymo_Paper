"""womdcut.beside: the main comparison of D4 with the lane of each follower held constant (deviation D5, the external plan)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import beside, clogit, sample
from womdcut import lane_match as lm
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ODDS = (3.0, 1.5, 1.0, 2.0)                                          # of a cut-in by the number of lanes to the kerb: none, one, two, three
SDC_LANES, HUMAN_LANES = (0.3, 0.5, 0.2, 0.0), (0.1, 0.2, 0.4, 0.3)     # where the reference vehicle and the vehicles beside it drive


def world(sdc: float, n_seg: int, seed: int, elsewhere: tuple[float, ...] = ODDS, spread: tuple[tuple[float, ...], ...] = (SDC_LANES, HUMAN_LANES), uid0: int = 0,
          street: np.ndarray | None = None, sd: float = 0.0):
    """Opportunity rows, the same as record_loss.columns() gives them, and vehicle records: 8 instants per segment, each with the reference vehicle,
    two humans beside it and two 30 m ahead. The odds of a cut-in are ODDS by the lane (`elsewhere` for those ahead, halved there), and `sdc` times as
    high in front of the reference vehicle. Records end early in front of those ahead. street: that of each segment (else all are on one), where the
    reference vehicle keeps to the same lane in every segment; sd: that of the log odds that every single lane of a street has on top of these."""
    rng = np.random.default_rng(seed)
    m, n = 5, 5 * 8 * n_seg
    who, uid, t = np.tile(np.arange(m), 8 * n_seg), np.repeat(np.arange(n_seg), 8 * m), np.tile(np.repeat(np.arange(8) * 0.5, m), n_seg)
    group = np.array([0, 1, 1, 2, 2])[who]
    lanes = np.where(who == 0, rng.choice(4, n, p=spread[0]), rng.choice(4, n, p=spread[1]))
    lanes = np.where(lanes == 3, 3 + rng.integers(0, 3, n), lanes)                               # three, four or five count alike
    if street is not None:
        lanes = np.where(who == 0, rng.choice(4, street.max() + 1, p=spread[0])[np.repeat(street, 8 * m)], lanes)
    street = np.zeros(n, dtype=int) if street is None else np.repeat(street, 8 * m)
    gb, vb = rng.integers(0, lfl.GAPS, n), np.repeat(rng.integers(0, lfl.SPEEDS, n_seg), 8 * m)
    here = np.where(group == 2, np.array(elsewhere)[np.minimum(lanes, 3)] * 0.5, np.array(ODDS)[np.minimum(lanes, 3)])
    odds = np.repeat(rng.uniform(0.005, 0.03, n_seg), 8 * m) * here * np.where(who == 0, sdc, 1.0) * np.array([0.6, 1.0, 1.2, 1.0, 0.8])[gb]
    if sd:
        odds = odds * np.exp(np.random.default_rng(seed + 1).normal(0, sd, (street.max() + 1, 6)))[street, lanes]
    move, line, need, seg_left = rng.random(n) < odds / (1 + odds), rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n), rng.uniform(6.0, 20.0, n)
    left = np.minimum(rng.exponential(np.where(group == 2, 15.0, 80.0)), seg_left)
    y, tried = move & (left >= need), move & (left >= line)
    x = pd.DataFrame({"uid": uid + uid0, "t": t, "cutter_id": 1000 + who, "gb": gb, "vb": vb, "junction": 0, "sdc": (who == 0).astype(int), "y": y.astype(int), "group": group,
                      "lon": np.array([0.0, 5.0, -6.0, 30.0, 31.0])[who], "lat": np.array([0.0, 3.6, 7.0, 3.6, 0.2])[who], "near": True,
                      "cell": group * len(rl.DISTANCES) + rng.integers(0, 4, n), "left": left, "seg_left": seg_left, "need": np.where(y, need, np.nan),
                      "line": np.where(y, line, np.nan), "touch": np.where(tried, line, np.nan), "reach": np.where(tried, 0.5, np.nan), "inside": False,
                      **{k: rng.normal(size=n) for k in lfl.COVARIATES}})
    x = x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S)
    rows = pd.DataFrame({"uid": x["uid"], "t": t, "cutter_id": x["cutter_id"], "follower_id": 100 + who, "lane_b": street * 10 + lanes, "has_lead": who % 2, "lag_gap": 10.0,
                         "lead_gap": np.where(who % 2, 6.0, np.nan), "v_f": np.where(who == 0, 8.0, 10.0)})
    ids = np.r_[100 + np.arange(m), 1000 + np.arange(m)]
    records = pd.DataFrame({"uid": np.repeat(np.arange(n_seg) + uid0, len(ids)), "object_id": np.tile(ids, n_seg), "length": np.tile(np.where(ids < 1000, 4.5, 4.0), n_seg), "t_last": 20.0})
    return rows, x, records.assign(run_start=[np.zeros(1)] * len(records), run_end=[np.full(1, 20.0)] * len(records))


def count(rows: pd.DataFrame) -> np.ndarray:
    """In place of the map: the last digit of a lane is its number of lanes to the kerb."""
    return rows["lane_b"].to_numpy() % 10


def comparison(*parts, cluster: pd.Series | None = None, stretch: pd.Series | None = None, days: pd.DataFrame | None = None) -> beside.Comparison:
    acc: dict = {}
    for rows, x, records in parts:
        beside.collect(acc, rows, x, records, count)
    return beside.Comparison(acc, cluster, stretch, days)


def near(r: dict, want: float, most: float = 0.12) -> bool:
    return abs(r["log_odds_ratio"] - math.log(want)) < 3 * r["se"] and r["se"] < most


@pytest.mark.parametrize("sdc", [1.0, 1.4])
def test_the_lane_no_longer_counts_for_the_reference_vehicle(sdc: float) -> None:
    c = comparison(world(sdc, 3000, seed=3))
    for outcome in ("completed", "attempts"):
        r = {name: c.odds(name, outcome) for name in beside.ESTIMATORS}
        for name in ("beside, lanes", "along_the_road, lanes", "along_the_road, lanes by place"):
            assert near(r[name], sdc), (outcome, name, r[name])
        for name in ("beside", "along_the_road"):                                             # the reference vehicle's lanes have 1.85 times the odds of the others' 1.6
            assert r[name]["log_odds_ratio"] > math.log(sdc) + 0.08
        assert r["along_the_road, lanes by place"]["se"] < r["beside, lanes"]["se"]
        lanes = r["along_the_road, lanes by place"]["lanes_to_the_kerb"]
        for where in ("beside", "elsewhere"):
            for name, want in (("none", 3.0), ("one", 1.5), ("three_or_more", 2.0)):
                assert near(lanes[where][name], want, 0.25), (where, name, lanes[where][name])


def test_lanes_that_count_differently_farther_along_the_road() -> None:
    c = comparison(world(1.0, 5000, seed=5, elsewhere=(1.0, 1.0, 1.0, 3.0)))
    assert near(c.odds("beside, lanes"), 1.0) and near(c.odds("along_the_road, lanes by place"), 1.0)
    assert c.odds("along_the_road, lanes")["log_odds_ratio"] > 0.1                             # it takes the lanes to count alike
    where = c.odds("along_the_road, lanes by place")["lanes_to_the_kerb"]
    assert near(where["beside"]["none"], 3.0, 0.25) and near(where["elsewhere"]["none"], 1.0, 0.25)


BY_PLACE, OTHER_DAYS = "along_the_road, lanes by place", "along_the_road, lanes by place and other days"


@pytest.fixture(scope="module")
def streets() -> dict:
    """Segments of 40 drives on 8 days that pass the same 40 streets, whose single lanes are liked more or less."""
    uid, street = np.arange(2400), np.random.default_rng(1).integers(0, 40, 2400)
    return {"parts": world(1.4, 2400, seed=21, street=street, sd=0.9), "cluster": pd.Series(uid % 40, index=uid), "stretch": pd.Series(street, index=uid),
            "days": pd.DataFrame({"city": "x", "date": uid % 8}, index=uid)}


def test_lanes_that_drivers_like_for_themselves(streets) -> None:
    c = comparison(streets["parts"], **{k: v for k, v in streets.items() if k != "parts"})
    for outcome in ("completed", "attempts"):
        without, r = c.odds(BY_PLACE, outcome), c.odds(OTHER_DAYS, outcome)
        assert near(r, 1.4) and r["se"] < 0.75 * without["se"] and r["other_days"]["gain"] > 50 and 0.8 < r["other_days"]["power"] < 1.3, (outcome, without, r)
        assert set(r["lanes_to_the_kerb"]) == {"beside", "elsewhere"} and "other_days" not in without and r["events_in_those_strata"] == without["events_in_those_strata"]
    ends = c.without_one_unit(OTHER_DAYS, stretch=True)
    r = c.odds(OTHER_DAYS)
    assert ends["units"] == 40 and ends["smallest"]["log_odds_ratio"] < r["log_odds_ratio"] < ends["largest"]["log_odds_ratio"]
    assert ends["se_by_refits"] == pytest.approx(r["se_over_stretches"], rel=0.1) and max(r["se_over_stretches"], r["se_over_days"]) <= r["se"]
    # with all on one day, or with a map of its own for every segment or day, nobody else tells of a lane
    uid = streets["cluster"].index
    for days in (None, streets["days"].assign(date=0), streets["days"].assign(city=streets["days"]["date"])):
        r, without = (comparison(streets["parts"], cluster=streets["cluster"], days=days).odds(name) for name in (OTHER_DAYS, BY_PLACE))
        assert r["log_odds_ratio"] == pytest.approx(without["log_odds_ratio"], abs=1e-9) and r["se"] == pytest.approx(without["se"], rel=1e-6) and r["other_days"] == {"power": 0.0, "gain": 0.0}
    with pytest.raises(ValueError, match="no unit"):
        comparison(streets["parts"], days=streets["days"].loc[uid[1:]])


def test_the_ratio_of_other_days_by_hand(streets) -> None:
    t, rng = comparison(streets["parts"], days=streets["days"]).counted(OTHER_DAYS, "completed"), np.random.default_rng(5)
    odds, human, foretold = rng.uniform(0.5, 2.0, len(t["n"])), t["kind"] >= beside.KERB * lfl.BANDS, np.zeros(len(t["n"]))
    for s in np.unique(t["stratum"]):
        i = human & (t["stratum"] == s)
        foretold[i] = t["n"][i] * odds[i] / (t["n"][i] * odds[i]).sum() * t["d"][i].sum()
    got = beside.entered(t, odds)
    for k in rng.choice(len(odds), 40, replace=False):
        others = human & (t["lane"] == t["lane"][k]) & (t["day"] != t["day"][k])
        assert got[k] == pytest.approx(math.log((t["d"][others].sum() + 1) / (foretold[others].sum() + 1))) and others.any()


def test_a_unit_that_is_left_out_is_left_out_of_the_covariate_as_well(streets, monkeypatch) -> None:
    """How far the estimate moves without a drive, a street or the segments of a drive on a street, against the model fitted again, covariate and all."""
    c, seen, plain, rng = comparison(streets["parts"], **{k: v for k, v in streets.items() if k != "parts"}), [], clogit.two_ways, np.random.default_rng(2)
    monkeypatch.setattr(clogit, "two_ways", lambda *a: seen.append(a) or plain(*a))
    t = c.counted(OTHER_DAYS, "completed")
    whole, cluster = beside.fit(t, "other_days", c.roads), np.unique(t["unit"], return_inverse=True)[1]
    (r, drive, street, more), = seen
    for unit, elsewhere in ((drive, True), (street, False), (np.arange(len(drive)), True)):    # a street holds its lanes: without it, no covariate of the others changes much
        code = np.unique(unit, return_inverse=True)[1]
        some = rng.choice(np.unique(code[np.unique(cluster[t["d"] > 0])]), 12, replace=False)
        exact = np.array([whole["log_odds_ratio"] - beside.fit({k: v[code[cluster] != u] for k, v in t.items()}, "other_days")["log_odds_ratio"] for u in some])
        got, fixed = (clogit.moves(r["score"], r["information"], unit, m)[0][some, 0] for m in (more, None))
        off, off_fixed = (np.sqrt(np.mean((v - exact) ** 2)) for v in (got, fixed))
        assert off < 0.15 * np.sqrt(np.mean(exact ** 2)) and (off < 0.3 * off_fixed or not elsewhere), (exact, got, fixed)
    without = plain(r, drive, street)["cov"][0, 0] ** 0.5
    assert whole["se"] > 1.03 * without, (whole["se"], without)


def test_without_lanes_it_is_d4s_main_comparison_and_its_odds_by_place() -> None:
    rows, x, records = world(1.3, 900, seed=7)
    here = ((x["sdc"] == 0) | (np.arange(len(x)) // 5 % 3 > 0)).to_numpy()                    # at every third instant the reference vehicle has no cutter
    rows, x, same = rows[here].reset_index(drop=True), x[here].reset_index(drop=True), {}
    lfl.collect(same, x)
    r = lfl.result(same, 20)
    c = comparison((rows, x, records))
    for outcome in ("completed", "attempts"):
        for name, want in (("beside", r["designs"]["outside_junctions"]["beside_sdc"][outcome]["conditional_logit"]), ("along_the_road", r["by_place"]["outside_junctions"][outcome]["sdc"])):
            got = c.odds(name, outcome)
            assert got["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"], abs=1e-7) and got["se"] == pytest.approx(want["se"], rel=1e-6), (outcome, name)
    held = r["designs"]["outside_junctions"]["beside_sdc"]["completed"]["conditional_logit"]["events_in_those_strata"]
    assert c.odds("beside")["events_in_those_strata"] == {"sdc": held["sdc"], "human_beside_sdc": held["hdv"], "human_elsewhere": 0}
    more = c.odds("beside, lanes")["events_in_those_strata"]                                  # with the lanes also the instants of two humans beside it alone
    assert more["sdc"] == held["sdc"] and more["human_beside_sdc"] > 1.2 * held["hdv"]


def test_parts_units_and_rows_without_a_lane() -> None:
    rows, x, records = world(1.2, 600, seed=9)
    half = (x["uid"] < 250).to_numpy()
    parts = [(rows[i].reset_index(drop=True), x[i].reset_index(drop=True), records[(records["uid"] < 250) == v]) for v, i in ((True, half), (False, ~half))]
    one, two = comparison((rows, x, records)), comparison(*parts)
    name = "along_the_road, lanes by place"
    assert two.odds(name)["log_odds_ratio"] == pytest.approx(one.odds(name)["log_odds_ratio"], abs=1e-9)
    # segments drawn twice are no new evidence: over drives the standard error is that of the single sample
    again = (rows.assign(uid=rows["uid"] + 10_000), x.assign(uid=x["uid"] + 10_000), records.assign(uid=records["uid"] + 10_000))
    uids = pd.Series(np.r_[np.arange(600), np.arange(600)], index=np.r_[np.arange(600), 10_000 + np.arange(600)])
    twice = comparison((rows, x, records), again, cluster=uids)
    assert twice.odds(name)["se"] == pytest.approx(one.odds(name)["se"], rel=1e-5) and twice.odds(name)["units_with_one"] == one.odds(name)["units_with_one"]
    with pytest.raises(ValueError, match="no unit"):
        comparison((rows, x, records), cluster=uids.iloc[:100])
    acc: dict = {}
    beside.collect(acc, rows, x, records, lambda r: np.where(np.arange(len(r)) % 7 == 0, -1, r["lane_b"]))
    assert (acc["rows"][0]["lanes"] >= 0).all() and 0.84 < len(acc["rows"][0]) / len(one.rows) < 0.88


def by_refits(c: beside.Comparison, name: str, cluster: pd.Series) -> float:
    """The standard error of at_equal_speeds()'s difference by leaving out one cluster after the other."""
    of, whole = c.rows["uid"].map(cluster).to_numpy(), np.ones(len(c.rows), dtype=bool)

    def off(keep: np.ndarray) -> float:
        with_speeds, without = (beside.fit(c.counted(name, "completed", among=keep, held=s), beside.ESTIMATORS[name][1])["log_odds_ratio"] for s in ("speeds", ""))
        return with_speeds - without

    d = np.array([off(of != u) for u in cluster.unique()]) - off(whole)
    return math.sqrt((len(d) - 1) / len(d) * np.square(d).sum())


def test_the_speeds_of_the_follower_and_the_cutter_held() -> None:
    """The reference vehicle is slower than the others, and drivers move in more readily ahead of a slower vehicle, whoever drives it."""
    rows, x, records = world(1.0, 4000, seed=8)
    rng, n = np.random.default_rng(9), len(x)
    v_c, v_f = rng.uniform(8.0, 15.0, n), rng.uniform(7.0, 16.0, n) - 2.0 * (x["sdc"] == 1).to_numpy()
    odds = np.exp(-0.30 * (v_f - v_c).clip(min=0.0) - 0.10 * (v_f - v_c).clip(max=0.0) + 0.05 * v_c)
    stays = rng.random(n) < odds / odds.max()                                                 # the other cut-ins and attempts of world() never happen
    x = x.assign(v_c=v_c, y=np.where(stays, x["y"], 0), **{k: np.where(stays, x[k], np.nan) for k in ("need", "line", "touch", "reach")})
    drive = pd.Series(np.arange(4000) % 40, index=np.arange(4000))
    c = comparison((rows.assign(v_f=v_f), x, records), cluster=drive)
    for name in ("beside, lanes", BY_PLACE):
        without, r = c.odds(name), c.at_equal_speeds(name)
        assert without["log_odds_ratio"] > 0.2 and near(r, 1.0, 0.2), (name, without, r)
        assert r["events_in_those_strata"] == without["events_in_those_strata"] and "held" not in without and list(r["held"]) == list(beside.PACE)
        for k, want in zip(beside.PACE, (-0.30, -0.10, 0.05), strict=True):
            assert abs(r["held"][k]["log_odds_ratio"] - want) < 3 * r["held"][k]["se"] < 0.2, (k, r["held"][k])
        change = r["above_the_one_without"]
        assert change["log"] == pytest.approx(r["log_odds_ratio"] - without["log_odds_ratio"]) and 0 < change["se"] < 0.7 * r["se"] and change["log"] < -4 * change["se"]
        assert list(change["se_over"]) == ["cluster"] and change["se"] == pytest.approx(by_refits(c, name, drive), rel=0.1)
    # where the speeds have nothing to do with it nothing changes but by chance, and with stretches of road the larger of two errors is given
    c = comparison(world(1.4, 1500, seed=11), cluster=drive, stretch=pd.Series(np.arange(4000) // 7 % 30, index=np.arange(4000)))
    change = c.at_equal_speeds("beside, lanes")["above_the_one_without"]
    assert abs(change["log"]) < 3 * change["se"] and change["se"] == max(change["se_over"].values()) and list(change["se_over"]) == ["cluster", "stretches"]


def test_the_room_ahead_of_the_follower_held() -> None:
    """The reference vehicle is no slower, but has more room ahead of it, and drivers move in more readily where there is more, whoever drives there."""
    rows, x, records = world(1.0, 4000, seed=8)
    rng, n, drive = np.random.default_rng(10), len(x), pd.Series(np.arange(4000) % 40, index=np.arange(4000))
    v_c, v_f, free = rng.uniform(8.0, 15.0, n), rng.uniform(7.0, 16.0, n), rng.uniform(15.0, 60.0, n) + 30.0 * (x["sdc"] == 1).to_numpy()
    odds = np.exp(0.15 * free / 10)
    stays = rng.random(n) < odds / odds.max()                                                 # the other cut-ins and attempts of world() never happen
    x = x.assign(v_c=v_c, y=np.where(stays, x["y"], 0), **{k: np.where(stays, x[k], np.nan) for k in ("need", "line", "touch", "reach")})
    c = comparison((rows.assign(v_f=v_f, has_lead=1, lead_gap=free - rows["lag_gap"] - 4.0), x, records), cluster=drive)           # the cutters are 4 m long
    assert c.rows["gap"].between(15.0, 90.0).all() and c.rows["gap"].nunique() > 1000
    for name in ("beside, lanes", BY_PLACE):
        without, speeds, r = c.odds(name), c.at_equal_speeds(name), c.at_equal_speeds(name, room=True)
        assert min(without["log_odds_ratio"], speeds["log_odds_ratio"]) > 0.25 and near(r, 1.0, 0.25), (name, without, speeds, r)
        assert list(r["held"]) == [*beside.PACE, *beside.ROOM] and r["held"]["room_free"]["log_odds_ratio"] is None                     # nobody is free here
        change = r["above_the_one_without"]
        assert change["log"] == pytest.approx(r["log_odds_ratio"] - without["log_odds_ratio"]) and change["log"] < -3 * change["se"] < 0
    far = beside.driven(pd.DataFrame({"speed": [10.0, 40.0], "v_c": [12.2, 41.0], "gap": [0.4, 99.7]}))
    assert {k: v.tolist() for k, v in far.items()} == {"follower_faster": [0, 0], "follower_slower": [-2.0, -1.0], "cutter": [12, 35], "room": [0, 10], "room_log": [0, np.log(100.0)], "room_free": [0, 1]}


def test_by_band_and_without_one_unit() -> None:
    c = comparison(world(1.3, 1500, seed=11))
    name = "along_the_road, lanes by place"
    whole, bands = c.odds(name), c.by_band(name)
    assert bands["cutter_speed"].keys() == set(beside.SPEEDS) and bands["lag_gap"].keys() == set(beside.GAPS)
    for r in bands.values():
        assert sum(v["events_in_those_strata"]["sdc"] for v in r.values()) == whole["events_in_those_strata"]["sdc"]
        w = np.array([1 / v["se"] ** 2 for v in r.values()])
        assert abs(w @ [v["log_odds_ratio"] for v in r.values()] / w.sum() - whole["log_odds_ratio"]) < whole["se"]
    few = comparison(world(1.3, 60, seed=12))
    out = few.without_one_unit(name)
    assert out["units"] == few.odds(name)["units_with_one"] and out["smallest"]["log_odds_ratio"] <= few.odds(name)["log_odds_ratio"] <= out["largest"]["log_odds_ratio"]


def test_standard_errors_over_drives_and_stretches_of_road() -> None:
    """The estimates stay, the units are the drives; a stretch of road that is the same for all changes nothing, and stretches that are the drives neither."""
    w, uid, name = world(1.3, 600, seed=9), np.arange(600), "along_the_road, lanes by place"
    drive, road = pd.Series(uid // 10, index=uid), pd.Series([(u % 7, "north") for u in uid], index=uid)
    alone, both = comparison(w, cluster=drive), comparison(w, cluster=drive, stretch=road)
    a, b = alone.odds(name), both.odds(name)
    assert a["log_odds_ratio"] == b["log_odds_ratio"] and a["se"] <= b["se"] and a["units_with_one"] == b["units_with_one"] and both.roads == 7
    assert any(alone.odds(k, o)["se"] < both.odds(k, o)["se"] for k in beside.ESTIMATORS for o in ("completed", "attempts"))
    assert alone.how_it_drives() == both.how_it_drives() and alone.lanes() == both.lanes()
    one, two = alone.without_one_unit(name), both.without_one_unit(name)
    assert one["se_by_refits"] == pytest.approx(b["se_over_days"], rel=0.1) and "se_over_days" not in a
    assert one["units"] == two["units"] == a["units_with_one"] and one["largest"]["log_odds_ratio"] == pytest.approx(two["largest"]["log_odds_ratio"])
    for same, off in ((pd.Series(0, index=uid), 1e-6), (drive, 0.1)):                       # the second by the jackknife, a little larger than the sandwich
        c = comparison(w, cluster=drive, stretch=same)
        assert c.odds(name)["se"] == pytest.approx(a["se"], rel=off) and c.by_band(name)["lag_gap"]["5_to_10_m"]["se"] == pytest.approx(alone.by_band(name)["lag_gap"]["5_to_10_m"]["se"], rel=2 * off)
        assert c.odds(name)["se"] >= a["se"] * (1 - 1e-9)
    with pytest.raises(ValueError):
        comparison(w, cluster=drive, stretch=road[:-1])


def test_where_and_how_the_reference_vehicle_drives() -> None:
    c = comparison(world(1.0, 800, seed=13))
    share = c.lanes()
    assert np.allclose(list(share["sdc"].values()), SDC_LANES, atol=0.05) and np.allclose(list(share["hdv"].values()), HUMAN_LANES, atol=0.05)
    how = c.how_it_drives()
    assert how["speed_m_s"]["reference"] == 8.0 and how["speed_m_s"]["difference"] == -2.0
    # the reference vehicle has nobody ahead; of the two beside it one has: 10 + 6 + the cutter's 4 m
    assert how["gap_ahead_m"]["reference"] == beside.FAR and how["gap_ahead_m"]["beside_it"] == 60.0 and how["headway_s"]["beside_it"] == 6.0


def test_nothing_to_compare() -> None:
    rows, x, records = world(1.0, 40, seed=15)
    c = comparison((rows, x.assign(y=0, touch=np.nan), records), (rows.assign(uid=rows["uid"] + 100), x.assign(uid=x["uid"] + 100), records.assign(uid=records["uid"] + 100)))
    only = c.odds("beside", among=(c.rows["sdc"] == 1).to_numpy())
    assert only["log_odds_ratio"] is None and only["events_in_those_strata"] == {"sdc": 0, "human_beside_sdc": 0, "human_elsewhere": 0}
    assert c.odds("along_the_road, lanes", among=np.zeros(len(c.rows), dtype=bool))["log_odds_ratio"] is None
    assert beside.near_rows(rows, x.assign(y=0, touch=np.nan), records, count).empty
    assert len(beside.near_rows(rows, x.assign(y=0, touch=np.nan), records, count, every_instant=True)) == len(rows)


# ---- the scripts of D5 and V3 ----------------------------------------------------------------------------

def script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def as_on_file(log: float) -> dict:
    return {"conditional_logit": {"log_odds_ratio": log}}


def test_a_run_that_does_not_repeat_d4_shows_nothing(monkeypatch, tmp_path, capsys) -> None:
    s54 = script("s54_lane_match")
    main, control = ({o: {"log_odds_ratio": v} for o in lm.OUTCOMES} for v in (0.25, 0.5))
    res = {"main": main, "d4s_control": control}

    def file(a: float, b: float) -> dict:
        return {"designs": {"outside_junctions": {"beside_sdc": {o: as_on_file(a) for o in lm.OUTCOMES}}}, "lane_control": {"outside_junctions": {o: as_on_file(b) for o in lm.OUTCOMES}}}

    assert s54.differs(res, file(0.25 + 1e-8, 0.5)) == []
    assert len(s54.differs(res, file(0.26, 0.5))) == 3 and all("main" in v for v in s54.differs(res, file(0.26, 0.5)))
    assert all("control" in v for v in s54.differs(res, file(0.25, 0.51))) and len(s54.differs(res, file(0.25, 0.51))) == 3
    assert len(s54.differs({**res, "main": {o: {"log_odds_ratio": None} for o in lm.OUTCOMES}}, file(0.25, 0.5))) == 3

    class S45:
        _paths = staticmethod(lambda: ([], [("dev", "==", True)]))
        parts = staticmethod(lambda: iter(()))

    class S46:
        s45, NEAR = S45, 60.0

    (tmp_path / "results" / "dev").mkdir(parents=True)
    (tmp_path / "results" / "dev" / "cutin_checks.json").write_text(json.dumps({"post_hoc_h1_like_for_like": file(0.26, 0.5)}))
    for name, value in {"_script": lambda name: S46, "lanes_to_the_kerb": lambda acc: {}, "d4s_control": lambda acc: control}.items():
        monkeypatch.setattr(s54, name, value)
    monkeypatch.setattr(s54.store, "read_index", lambda split: None)
    monkeypatch.setattr(s54.lane_match, "estimates", lambda acc: res)
    monkeypatch.setattr(s54.lane_match, "main_checks", lambda acc, d: {})
    monkeypatch.setattr(s54.drives, "components", lambda split: None)
    monkeypatch.setattr(s54.paths, "CODE", tmp_path)
    monkeypatch.setattr(s54.sample, "output_file", lambda name: tmp_path / name)
    with pytest.raises(SystemExit, match="main comparison .*Nothing is shown"):
        s54.main([])
    assert capsys.readouterr().out == "" and not (tmp_path / "lane_match.json").exists()
    (tmp_path / "results" / "dev" / "cutin_checks.json").write_text(json.dumps({"post_hoc_h1_like_for_like": file(0.25, 0.5)}))
    monkeypatch.setattr(s54.sample, "stamp", lambda r: r)
    assert s54.main([]) == 0 and (tmp_path / "lane_match.json").exists() and '"main"' in capsys.readouterr().out


@pytest.mark.parametrize(("named", "to"), [("D5", "s54_lane_match"), ("V3", "s54_lane_match"), ("D6", "s65_street_errors"), ("V4", "s65_street_errors"), ("D4", None), ("", None)])
def test_s46_hands_over_what_the_tags_do_not_have(monkeypatch, named: str, to: str | None) -> None:
    s46 = script("s46_dev_cutin_checks")
    called = []

    class Other:
        main = staticmethod(lambda argv: called.append(argv) or 0)

    def stop(name: str):
        raise RuntimeError("s46 itself")

    monkeypatch.setattr(s46, "_script", lambda name: called.append(name) or Other)
    monkeypatch.setattr(sample, "output_file", stop)
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", named)
    if to:
        assert s46.main([]) == 0 and called == [to, []]
    else:
        with pytest.raises(RuntimeError, match="s46 itself"):
            s46.main([])
        assert called == []


def test_the_codes_of_the_rows_stay_within_64_bits() -> None:
    """counted() joins what tells the rows apart into one integer, which must not overflow: it numbers what occurs, whatever the lanes and days are called."""
    rows, instants = 100_000_000, 500_000
    assert rows * beside.KINDS * instants < 2 ** 63
    c = comparison(world(1.3, 300, seed=4))
    event, weight, _ = c.outcomes["attempts"]
    x, big = c.rows.assign(day=c.rows["uid"] % 5), 10 ** 15
    for held in beside.HELD:
        one, two = (beside.counted(d, event, weight, "other_days", held) for d in (x, x.assign(lane=x["lane"] * big + 7, day=x["day"] * big)))
        assert np.array_equal(one["lane"] * big + 7, two["lane"]) and np.array_equal(one["day"] * big, two["day"]) and len(one["n"]) > 500
        assert all(np.array_equal(one[k], two[k]) for k in one if k not in ("lane", "day")) and one["n"].sum() == two["n"].sum()
        assert set(one) - {"stratum", "kind", "unit", "n", "k", "d", "lane", "day"} == set(beside.HELD[held])
