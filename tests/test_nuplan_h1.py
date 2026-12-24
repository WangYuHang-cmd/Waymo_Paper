"""womdcut/nuplan_h1.py: the analysis of nuPlan by the frozen WOMD code (rows are synthetic)."""
from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy.stats import norm
from scipy.stats import t as student

from womdcut import events, paths, sample, store
from womdcut import nuplan_h1 as nh
from womdcut import record_loss as rl
from womdcut.scenario import TYPE_VEHICLE, ScenarioArrays, make_uid

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parents[1] / "scripts" / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s46 = s50.s46


def rows(n_seg: int = 400, odds: float = 2.0, seed: int = 1, per_drive: int = 8) -> tuple[pd.DataFrame, pd.Series]:
    """Opportunity rows of n_seg segments: per segment follower 0 (the ego) and four others, 12 rows each, base rate 6% with a segment
    effect; the ego's odds are `odds` times the others'. Returns the rows and uid -> drive."""
    rng = np.random.default_rng(seed)
    uid = np.repeat(np.arange(1000, 1000 + n_seg), 60)
    follower = np.tile(np.repeat(np.arange(5), 12), n_seg)
    base = np.repeat(rng.normal(math.log(0.06 / 0.94), 0.5, n_seg), 60)
    gap, v = rng.uniform(0.5, 50, uid.size), rng.uniform(3, 25, uid.size)
    p = 1 / (1 + np.exp(-(base + math.log(odds) * (follower == 0) - 0.01 * gap)))
    d = pd.DataFrame({"uid": uid, "follower_id": follower, "sdc": (follower == 0).astype(int), "y": (rng.random(uid.size) < p).astype(int),
                      "lag_gap": gap, "v_c": v, "weight": 1.0, "sdc_dist": rng.uniform(0, 80, uid.size),
                      "mining": np.where(rng.random(uid.size) < 0.1, "one", "neither"), "cutter_is_sdc": False})
    drive = pd.Series([f"d{(u - 1000) // per_drive}" for u in range(1000, 1000 + n_seg)], index=range(1000, 1000 + n_seg))
    return d, drive


def est(odds: float, se: float) -> dict:
    return {"log_odds_ratio": math.log(odds), "se": se}


WOMD = est(1.3252, 0.1236)                 # as the main comparison of deviation D4 on the confirmation part


@pytest.mark.parametrize(("nuplan", "decision", "row", "small"), [
    (est(1.25, 0.10), "difference", "also_by_hand", False),
    (est(1.10, 0.04), "difference", "also_by_hand", True),                      # different, and its 90% interval inside the bounds
    (est(0.78, 0.10), "difference", "below_one", False),
    (est(1.00, 0.10), "equivalent", "none_of_relevant_size", False),
    (est(0.90, 0.10), "inconclusive", "none_shown_womds_left_out", False),      # 95% interval 0.74 to 1.09
    (est(1.08, 0.10), "inconclusive", "none_shown_womds_left_out", False),      # to 1.314, just below WOMD's 1.325
    (est(1.10, 0.10), "inconclusive", "undecided", False),                      # to 1.338
    (est(1.00, 0.14), "inconclusive", "none_shown_womds_left_out", False),      # to 1.316, but the 90% interval is too wide for "equivalent"
    (est(1.00, 0.20), "inconclusive", "undecided", False)])
def test_decision_and_reading_of_the_first_question(nuplan, decision, row, small):
    f = nh.first_question(nuplan, WOMD)
    assert (f["N1"]["decision"], f["reading"]["row"], "adds" in f["reading"]) == (decision, row, small)
    assert f["reading"]["text"] == nh.READINGS[row] and f["over_both_womd_samples"] is None
    assert f["N1"]["p"] == pytest.approx(2 * norm.sf(abs(nuplan["log_odds_ratio"] / nuplan["se"])))


def test_the_first_question_by_the_t_distribution():
    """With degrees of freedom the p, both intervals and the row of the table go by them."""
    near = est(1.22, 0.10)                                                      # z 1.99: beyond 1.96, not beyond 2.03
    assert nh.first_question(near, WOMD)["N1"]["decision"] == "difference"
    n1 = nh.first_question({**near, "df": 35}, WOMD)["N1"]
    assert n1["decision"] == "inconclusive" and n1["p"] == pytest.approx(2 * student.sf(math.log(1.22) / 0.10, 35)) and n1["p"] > 0.05
    assert n1["ci90"] == pytest.approx([1.22 * math.exp(s * 1.6896 * 0.10) for s in (-1, 1)], abs=2e-4)
    assert nh.first_question(est(1.0, 0.134), WOMD)["N1"]["decision"] == "equivalent" and nh.first_question({**est(1.0, 0.134), "df": 35}, WOMD)["N1"]["decision"] == "inconclusive"
    edge = est(1.085, 0.10)                                                     # to 1.320 by the normal distribution, to 1.329 by the other
    assert nh.first_question(edge, WOMD)["reading"]["row"] == "none_shown_womds_left_out" and nh.first_question({**edge, "df": 35}, WOMD)["reading"]["row"] == "undecided"


def test_the_ratio_to_womd_is_an_estimate_and_decides_nothing():
    both = nh.mean_of(WOMD, est(1.0410, 0.2562))
    assert both["odds_ratio"] == pytest.approx(1.27, abs=0.005) and both["ci95"] == pytest.approx([1.02, 1.58], abs=0.01)
    f = nh.first_question(est(1.0, 0.10), WOMD, both)
    assert f["over_womd"]["ratio"] == pytest.approx(1 / 1.3252, abs=1e-4) and f["over_womd"]["womd"] is WOMD
    assert f["over_both_womd_samples"]["ratio"] == pytest.approx(1 / both["odds_ratio"], abs=1e-3)
    low, high = nh.first_question(est(0.9, 0.10), est(3.0, 0.05)), nh.first_question(est(0.9, 0.10), est(1.2, 0.05))
    assert low["over_womd"]["p"] < 1e-6 and low["N1"]["decision"] == high["N1"]["decision"] == "inconclusive"
    # it only tells which of the two inconclusive rows holds: whether the 95% interval leaves out WOMD's estimate
    assert nh.first_question(est(1.1, 0.10), est(1.40, 0.12))["reading"]["row"] == "none_shown_womds_left_out"


def test_an_excess_that_the_cut_ins_of_other_days_take_away_is_not_read_as_none():
    above, none = est(1.4, 0.13), est(1.2, 0.13)
    for n1, decision in ((est(1.0, 0.10), "equivalent"), (est(1.1, 0.12), "inconclusive"), (est(0.75, 0.10), "difference")):
        f, plain = nh.first_question(n1, WOMD, None, above), nh.first_question(n1, WOMD, None, none)
        assert f["reading"] == {"row": "lane_or_vehicle", "text": nh.READINGS["lane_or_vehicle"]} and f["N1"]["decision"] == decision
        assert plain == nh.first_question(n1, WOMD) and plain["reading"]["row"] != "lane_or_vehicle"
    assert nh.first_question(est(1.3, 0.10), WOMD, None, above)["reading"]["row"] == "also_by_hand"                                # both show one
    assert nh.first_question(est(1.0, 0.10), WOMD, None, est(0.6, 0.13))["reading"]["row"] == "none_of_relevant_size"              # the other way round it says nothing
    edge = est(1.30, 0.131)                                                     # z 2.003: a difference by the normal distribution only
    assert nh.first_question(est(1.0, 0.10), WOMD, None, edge)["reading"]["row"] == "lane_or_vehicle"
    assert nh.first_question(est(1.0, 0.10), WOMD, None, {**edge, "df": 35})["reading"]["row"] == "none_of_relevant_size"
    assert nh.first_question(est(1.0, 0.10), WOMD, None, {"log_odds_ratio": None})["reading"]["row"] == "none_of_relevant_size"


def test_a_main_fit_without_an_estimate_is_read_as_undecided():
    f = nh.first_question({"log_odds_ratio": None, "events_in_those_strata": {"sdc": 0, "hdv": 3}}, WOMD)
    assert f["N1"]["decision"] == "no estimate" and f["reading"]["row"] == "no_estimate" and f["over_womd"] is None


def resp(**k: tuple[float, float]) -> dict:
    return {h: {"estimate": b, "se": se} for h, (b, se) in k.items()}


WOMD_H = resp(H2=(-0.106, 0.02), H3=(-0.090, 0.02), H4=(0.137, 0.04), H5=(0.149, 0.06))


def test_second_question():
    r = nh.second_question(resp(H2=(-0.12, 0.03), H3=(0.09, 0.03), H4=(0.01, 0.03), H5=(9.0, 0.1)), WOMD_H)
    assert list(r) == ["H2", "H3", "H4"]
    assert [(v["decision"], v["row"]) for v in r.values()] == [("difference", "also_by_hand"), ("difference", "other_sign"), ("equivalent", "none_of_relevant_size")]
    p = [2 * norm.sf(z) for z in (4.0, 3.0, 1 / 3)]
    assert [v["p_holm"] for v in r.values()] == pytest.approx([3 * p[0], 2 * p[1], p[2]])
    r = nh.second_question(resp(H2=(-0.07, 0.03), H3=(-0.06, 0.03), H4=(0.12, 0.03)), WOMD_H)         # H2: p 0.0196, 0.039 after Holm; H3: 0.0455 beside it
    assert [(v["decision"], v["row"]) for v in r.values()] == [("difference", "also_by_hand"), ("difference", "also_by_hand"), ("difference", "also_by_hand")]
    r = nh.second_question(resp(H2=(-0.07, 0.035), H3=(-0.06, 0.03), H4=(-0.12, 0.03)), WOMD_H)
    assert [(v["decision"], v["row"]) for v in r.values()] == [("inconclusive", "undecided"), ("inconclusive", "undecided"), ("difference", "other_sign")]


def test_the_second_question_by_the_t_distribution():
    r = resp(H2=(-0.0600, 0.03), H3=(0.0, 0.0595), H4=(0.0, 0.03))
    r = {h: {**v, "df": 5 if h == "H3" else 67} for h, v in r.items()}
    out = nh.second_question(r, WOMD_H)
    assert out["H2"]["p_holm"] == pytest.approx(3 * 2 * student.sf(2.0, 67))
    assert out["H3"]["ci90"] == pytest.approx([-0.0595 * student.ppf(0.95, 5), 0.0595 * student.ppf(0.95, 5)], abs=1e-4) and out["H3"]["decision"] == "inconclusive"
    assert nh.second_question(resp(H2=(-0.06, 0.03), H3=(0.0, 0.0595), H4=(0.0, 0.03)), WOMD_H)["H3"]["decision"] == "equivalent"


def test_no_relevant_difference_tells_nothing_about_womds_where_the_interval_holds_it():
    # H3 of WOMD lies inside the bound of 0.10: an estimate can be "equivalent" and still agree with it
    r = nh.second_question(resp(H2=(-0.02, 0.03), H3=(-0.045, 0.025), H4=(0.01, 0.03)), WOMD_H)
    assert [(v["decision"], v["row"]) for v in r.values()] == [("equivalent", "none_of_relevant_size"), ("equivalent", "womds_not_left_out"), ("equivalent", "none_of_relevant_size")]
    assert nh.second_question(resp(H2=(-0.02, 0.03), H3=(-0.035, 0.025), H4=(0.01, 0.03)), WOMD_H)["H3"]["row"] == "none_of_relevant_size"       # it ends at -0.084


def test_h3_is_decided_with_the_ego_detected_like_the_others():
    r = resp(H2=(-0.12, 0.03), H3=(0.09, 0.03), H4=(0.01, 0.03))
    same = nh.second_question(r, WOMD_H, {"estimate": 0.08, "se": 0.03})["H3"]
    assert same["estimate"] == 0.08 and same["decision"] == "difference" and "adds" not in same and same["by_its_own_track"]["estimate"] == 0.09
    other = nh.second_question(r, WOMD_H, {"estimate": 0.02, "se": 0.03})["H3"]
    assert other["row"] == "none_of_relevant_size" and other["by_its_own_track"]["row"] == "other_sign" and other["adds"] == nh.OWN_TRACK
    assert "by_its_own_track" not in nh.second_question(r, WOMD_H)["H3"] and nh.second_question(r, WOMD_H)["H3"]["estimate"] == 0.09


def scenario(xyz: np.ndarray, valid: np.ndarray | None = None, vehicle: np.ndarray | None = None) -> ScenarioArrays:
    """The ego is track 0; xyz [N, T, 3]."""
    n, t, _ = xyz.shape
    s = object.__new__(ScenarioArrays)
    for f in dataclasses.fields(ScenarioArrays):
        object.__setattr__(s, f.name, None)
    kind = np.full(n, TYPE_VEHICLE, dtype=np.uint8) if vehicle is None else np.where(vehicle, TYPE_VEHICLE, TYPE_VEHICLE + 1).astype(np.uint8)
    for name, value in {"xyz": xyz.astype(np.float32), "valid": np.ones((n, t), bool) if valid is None else valid, "sdc_track_index": 0, "object_type": kind}.items():
        object.__setattr__(s, name, value)
    return s


def test_the_stretch_of_road_is_where_the_ego_is_in_the_middle(monkeypatch):
    xyz = np.zeros((1, 200, 3))
    xyz[0, :, 0] = np.linspace(-90.0, 109.0, 200)                               # 10 m at the middle step

    def at(uid: int, x: float, y: float, heading: float) -> ScenarioArrays:
        s = scenario(xyz)
        for name, value in {"uid": uid, "timestamps": np.arange(200) / 10, "origin": np.array([x, y, 0.0]), "heading": np.full((1, 200), heading)}.items():
            object.__setattr__(s, name, value)
        return s

    for heading, quarter in ((0.3, 0), (3.0, 2), (-3.1, 2), (-1.6, 3), (1.5, 1)):
        assert nh.stretch(at(1, 1000.0, 500.0, heading)) == (4, 2, quarter)
    monkeypatch.setattr(nh.store, "list_parts", lambda split, root: [0, 1])
    monkeypatch.setattr(nh.store, "read_part", lambda split, part, root, with_map: iter([at(7, 1000.0, 500.0, 0.3), at(8, 1100.0, 600.0, -0.2)] if part == 0
                                                                                        else [at(9, 1300.0, 600.0, 0.3)]))
    got = nh.stretches("nuplan_seg", None)
    assert got.index.tolist() == [7, 8, 9] and got[7] == got[8] != got[9]


def test_two_ways_is_that_of_statsmodels():
    rng = np.random.default_rng(0)
    n = 1500
    d = pd.DataFrame({"uid": np.arange(n), "drive": rng.integers(0, 30, n), "road": rng.integers(0, 25, n), "g": (rng.random(n) < 0.3).astype(int)})
    d = d.assign(y=0.2 * d["g"] + rng.normal(0, 0.5, 25)[d["road"]] * d["g"] + rng.normal(0, 0.3, 30)[d["drive"]] + rng.normal(0, 1, n))

    def estimates(unit):
        m = smf.ols("y ~ g", d).fit(cov_type="cluster", cov_kwds={"groups": d["uid"].map(unit).to_numpy()})
        return {"H2": {"estimate": float(m.params["g"]), "se": float(m.bse["g"]), "units": d["uid"].map(unit).nunique()}}

    drive, road = d.set_index("uid")["drive"].astype(str), d.set_index("uid")["road"]
    got = nh.two_ways(estimates, drive, road.sample(frac=1.0, random_state=1))["H2"]
    want = smf.ols("y ~ g", d).fit(cov_type="cluster", cov_kwds={"groups": d[["drive", "road"]].to_numpy()})
    assert got["se"] == pytest.approx(float(want.bse["g"]), rel=1e-6) and got["se"] > got["se_over_days"] == estimates(drive)["H2"]["se"] and got["df"] == 24
    assert nh.two_ways(estimates, drive, drive.map(hash))["H2"]["se"] == pytest.approx(got["se_over_days"])
    few = drive.map(lambda v: int(v) % 2)                                                                       # never less than over one kind alone, be it the first or the second
    for a, b in ((few, road), (road, few), (few, drive), (drive, few)):
        assert nh.two_ways(estimates, a, b)["H2"]["se"] >= max(estimates(a)["H2"]["se"], estimates(b)["H2"]["se"])


def test_least_squares_leaves_every_unit_out_in_turn():
    rng = np.random.default_rng(3)
    n, unit = 400, np.sort(rng.integers(0, 23, 400)) * 7
    x = np.column_stack([np.ones(n), np.zeros(n), rng.random(n) < 0.3, rng.normal(size=n), unit == 14])                      # nothing in one column; one of a single unit
    y = x @ [1.0, 0.0, 0.2, -0.5, 0.7] + rng.normal(0, 0.4, 170)[unit] + rng.normal(size=n)
    got = nh.least_squares(x, y, unit, 2)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    moved = [np.linalg.lstsq(x[unit != u], y[unit != u], rcond=None)[0][2] - b[2] for u in np.unique(unit)]
    assert got["estimate"] == pytest.approx(b[2]) and got["units"] == len(moved) == 23
    assert got["se"] == pytest.approx(math.sqrt(22 / 23 * np.square(moved).sum()), rel=1e-9)
    order = rng.permutation(n)
    assert nh.least_squares(x[order], y[order], unit[order], 2)["se"] == pytest.approx(got["se"])


def test_the_date_is_that_of_the_city_and_the_vehicles_day_goes_by_it():
    at = [int(pd.Timestamp(t, tz="UTC").timestamp() * 1e6) for t in ("2021-06-01 05:00", "2021-06-01 08:00", "2021-06-01 05:00", "2021-06-01 03:00")]
    links = pd.DataFrame({"uid": [40, 41, 42, 43], "vehicle": [7, 7, 7, 8], "city": ["las_vegas", "las_vegas", "singapore", "boston"], "start_us": at}, index=[3, 1, 9, 5])
    assert nh.dates(links).to_dict() == {3: "2021-05-31", 1: "2021-06-01", 9: "2021-06-01", 5: "2021-05-31"}
    assert nh.vehicle_days(links).to_dict() == {40: "7 2021-05-31", 41: "7 2021-06-01", 42: "7 2021-06-01", 43: "8 2021-05-31"}
    with pytest.raises(ValueError, match="time zone"):
        nh.dates(links.assign(city="paris"))


def test_the_texts_are_those_of_the_plan():
    """Every reading is a cell of the plan's tables, word for word."""
    plan = " ".join((Path(__file__).resolve().parents[1] / "prereg" / "EXTERNAL_PLAN.md").read_text().split())
    for text in (*nh.READINGS.values(), *nh.RESPONSE_READINGS.values(), nh.SMALL, nh.OWN_TRACK):
        assert text in plan, text


def test_holm():
    assert nh.holm([0.04, 0.03]) == [0.06, 0.06] and nh.holm([0.01, 0.04]) == [0.02, 0.04]
    assert nh.holm([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_ratio_of_two_independent_odds_ratios():
    r = nh.ratio(est(1.0, 0.03), est(2.0, 0.04))
    assert r["ratio"] == 0.5 and r["se"] == pytest.approx(0.05)
    assert r["ci95"] == [round(0.5 * math.exp(-1.96 * 0.05), 4), round(0.5 * math.exp(1.96 * 0.05), 4)]
    few = nh.ratio({**est(1.0, 0.03), "df": 8}, est(2.0, 0.04))                  # Welch and Satterthwaite: 0.05 ** 4 / (0.03 ** 4 / 8)
    assert few["se"] == r["se"] and few["p"] == pytest.approx(2 * student.sf(math.log(2) / 0.05, 8 * (0.05 / 0.03) ** 4)) and few["ci95"][0] < r["ci95"][0]
    assert nh.apart({"se": 0.1, "df": 35}, {"se": 0.0}) == (0.1, pytest.approx(35)) and nh.apart({"se": 0.1}, {"se": 0.1})[1] is None


def test_h1_rows_keep_the_sample_of_h1():
    d, _ = rows(30)
    x = nh.h1_rows(d, {1003, 1004})
    assert (x["mining"] == "neither").all() and x["sdc_dist"].max() <= 60 and not x["uid"].isin([1003, 1004]).any()
    assert len(x) == ((d["mining"] == "neither") & (d["sdc_dist"] <= 60) & ~d["uid"].isin([1003, 1004])).sum()


def test_scrambled_labels_show_nothing_about_the_ego():
    d, _ = rows(3000, 6.0, 7)
    x = nh.scramble(d, np.random.default_rng(0))
    assert not (x["follower_id"] == 0).any() and len(x) == (d["sdc"] == 0).sum()            # the ego's rows are gone
    marked = x[x["sdc"] == 1].groupby("uid")["follower_id"].nunique()
    assert (marked == 1).all() and len(marked) == 3000
    assert set(x.loc[x["sdc"] == 1, "follower_id"]) == {1, 2, 3, 4}
    assert s46.mantel_haenszel(d, 200)["ci"][0] > 3 and s46.mantel_haenszel(x, 200)["ci"][0] < 1.0 < s46.mantel_haenszel(x, 200)["ci"][1]
    y = nh.scramble(d.assign(y=np.where(d["sdc"] == 1, 1 - d["y"], d["y"])), np.random.default_rng(0))
    pd.testing.assert_frame_equal(x, y)                                                     # the ego's outcomes do not matter


def test_the_stand_in_of_a_dry_run_has_only_its_eligible_rows():
    d, _ = rows(400, 2.0, 8)
    ok = pd.Series(d["follower_id"].isin([2, 3]).to_numpy() | (d["follower_id"].eq(4) & (np.arange(len(d)) % 12 > 0)).to_numpy(), index=d.index)
    x = nh.scramble(d, np.random.default_rng(1), ok.to_numpy())
    stand_in = x["sdc"] == 1
    assert set(x.loc[stand_in, "follower_id"]) == {2, 3, 4} and ok[x.index[stand_in]].all() and (x["follower_id"] != 0).all()
    chosen = pd.MultiIndex.from_frame(x.loc[stand_in, ["uid", "follower_id"]])
    was = pd.MultiIndex.from_frame(d[["uid", "follower_id"]]).isin(chosen)
    assert sorted(x.index) == sorted(d.index[(d["sdc"] == 0) & (~was | ok)])                 # all others keep all their rows
    none = nh.scramble(d, np.random.default_rng(1), np.zeros(len(d), dtype=bool))
    assert len(none) == (d["sdc"] == 0).sum() and not none["sdc"].any()


def test_the_stand_in_of_a_dry_run_is_not_drawn_by_its_cut_ins():
    """A cut-in ends the rows of its follower here, and only the first ten of up to twenty steps are eligible."""
    rng, n = np.random.default_rng(5), 4000 * 3
    end = np.minimum(rng.geometric(0.05, n), 20)                                            # number of rows of each follower
    who = np.repeat(np.arange(n), end)
    step = np.arange(len(who)) - np.repeat(np.cumsum(end) - end, end)
    d = pd.DataFrame({"uid": who // 3, "follower_id": who % 3 + 1, "sdc": 0, "cutter_is_sdc": False,
                      "y": ((step == end[who] - 1) & (end[who] < 20)).astype(int), "step": step})
    x = nh.scramble(d, np.random.default_rng(6), (d["step"] < 10).to_numpy())
    x = x[x["step"] < 10]
    rate = x.groupby("sdc")["y"].mean()
    assert x.groupby("sdc")["y"].sum().min() > 1500 and abs(math.log(rate[1] / rate[0])) < 0.1


def test_a_dry_run_puts_a_follower_beside_the_reference_in_its_place():
    d, _ = rows(400, 2.0, 9)
    group = np.array([0, 1, 1, 2, 3])[d["follower_id"]]                     # followers 1 and 2 are beside the ego
    x = d.assign(group=group, cell=group * len(rl.DISTANCES) + np.arange(len(d)) % len(rl.DISTANCES), lon=0.0)
    e, z = nh.relabelled(d, x, np.random.default_rng(2))
    assert (e.index == z.index).all() and (e["sdc"] == z["sdc"]).all() and not (e["follower_id"] == 0).any()
    assert set(e.loc[e["sdc"] == 1, "follower_id"]) == {1, 2} and e.loc[e["sdc"] == 1, "uid"].nunique() == 400
    assert (z.loc[z["sdc"] == 1, "group"] == 0).all() and (z.loc[z["sdc"] == 0, "group"] == group[z.index[z["sdc"] == 0]]).all()
    assert (z["cell"] // len(rl.DISTANCES) == z["group"]).all() and (z["cell"] % len(rl.DISTANCES) == z.index % len(rl.DISTANCES)).all()


def test_dataset_switches_the_sample_and_restores_it(tmp_path):
    before = (sample.name, sample.keep, paths.STORE, paths.FAST_DERIVED)
    nup, womd = make_uid("nuplan_seg", 100, 3), make_uid("training_20s", 1, 3)
    with pytest.raises(RuntimeError, match="inside"), nh.dataset("nuplan_seg", tmp_path / "store", tmp_path / "derived"):
        assert sample.name() == sample.split() == "nuplan_seg" and sample.keep(np.array([False, True])).all()
        assert events.default_root().parent == tmp_path / "derived" and store.part_path("nuplan_seg", 1, "tracks").is_relative_to(tmp_path / "store")
        sample.check_split(np.array([nup]))
        with pytest.raises(ValueError, match="training_20s"):
            sample.check_split(np.array([nup, womd]))
        raise RuntimeError("inside")
    assert (sample.name, sample.keep, paths.STORE, paths.FAST_DERIVED) == before
