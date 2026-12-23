"""womdcut.like_for_like: H1 between followers that are recorded alike (deviations D4, V2)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import clogit
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

_spec = importlib.util.spec_from_file_location("s46", Path(__file__).resolve().parents[1] / "scripts" / "s46_dev_cutin_checks.py")
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)

LOGIT, ADJUSTED, MH = lfl.ESTIMATORS


def cells(group: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return group * len(rl.DISTANCES) + np.where(expected <= rl.NEAR, np.digitize(expected, rl.BANDS), len(rl.DISTANCES) - 1)


def noise(rng: np.random.Generator, n: int) -> dict:
    """Covariates that have nothing to do with anything."""
    return {"lag_gap": rng.uniform(1, 60, n), "lead_gap_f": rng.uniform(-5, 100, n), "has_lead": rng.integers(0, 2, n), "v_c": rng.uniform(3, 30, n),
            "own_thw_f": rng.uniform(0, 10, n), "has_own": rng.integers(0, 2, n), "lane_end_100": rng.integers(0, 2, n), "to_left": rng.integers(0, 2, n)}


# ---- worlds with a known truth ------------------------------------------------------------------------

LOSS = (0.01, 0.03, 0.05, 0.15)         # 1/s, by kind of follower, before the line
AFTER = (0.01, 0.12, 0.08, 0.20)        # and from the line on
SEEN = {"beside": 1.0, "behind": 0.6}   # share of the lane changes that are detected, by place


def world(true_or: float, n_seg: int, seed: int) -> pd.DataFrame:
    """Rows of `n_seg` segments as record_loss.columns() gives them: 10 instants with 4 cutters each, whose followers are the SDC, a human
    beside it, one behind it and one in another direction. Every cutter starts at the same rate, times `true_or` in front of the SDC,
    and slower or faster with the bands; behind the SDC part of the lane changes is not seen; records end at the rates LOSS and AFTER.
    Every row is a draw of its own."""
    rng = np.random.default_rng(seed)
    n = 40 * n_seg
    uid, t = np.repeat(np.arange(n_seg), 40), np.tile(np.repeat(np.arange(10) * 0.5, 4), n_seg)
    group = np.tile(np.arange(4), 10 * n_seg)
    gb, vb = rng.integers(0, 3, n), np.repeat(rng.integers(0, 2, n_seg), 40)
    odds = np.repeat(rng.uniform(0.01, 0.04, n_seg), 40) * np.array([0.7, 1.0, 1.4])[gb] * np.where(group == 0, true_or, 1.0)
    move = (rng.random(n) < odds / (1 + odds)) & (rng.random(n) < np.where(group == 2, SEEN["behind"], SEEN["beside"]))
    line, need = rng.uniform(0.8, 2.5, n), rng.uniform(2.6, 4.5, n)
    lost_at = rng.exponential(1 / np.array(LOSS)[group])
    lost_at = np.where(move & (lost_at > line), line + rng.exponential(1 / np.array(AFTER)[group]), lost_at)
    seg_left = rng.uniform(6.0, 20.0, n)
    left = np.minimum(lost_at, seg_left)
    y, tried = move & (left >= need), move & (left >= line)
    expected = rng.uniform(0.0, 60.0, n)
    lon = np.select([group == 0, group == 1, group == 2], [0.0, rng.uniform(-15, 15, n), rng.uniform(-60, -15.1, n)], rng.uniform(-60, 60, n))
    x = pd.DataFrame({"uid": uid, "t": t, "cutter_id": np.tile(rng.permutation(40), n_seg)[:n] % 7, "gb": gb, "vb": vb, "junction": np.repeat(rng.integers(0, 2, n_seg), 40),
                      "sdc": (group == 0).astype(int), "y": y.astype(int), "group": group, "lon": lon, "lat": np.where(group == 0, 0.0, rng.choice([-3.6, 3.6], n)),
                      "near": True, "cell": cells(group, expected), "left": left, "seg_left": seg_left, "need": np.where(y, need, np.nan), "line": np.where(y, line, np.nan),
                      "touch": np.where(tried, line, np.nan), "reach": np.where(tried, 0.5, np.nan), "inside": False, **noise(rng, n)})
    return x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S)


def chain(true_or: float, n_seg: int, seed: int) -> pd.DataFrame:
    """`n_seg` segments of 20 instants: one cutter in front of the SDC all the time, and five one after the other, 4 instants each, in
    front of a human beside it. Nobody is lost, but a cut-in ends the rows of its cutter."""
    rng, n = np.random.default_rng(seed), 40 * n_seg
    sdc, step = np.tile(np.repeat([1, 0], 20), n_seg), np.tile(np.arange(20), 2 * n_seg)
    y = rng.random(n) < 0.02 * np.where(sdc == 1, true_or, 1.0)
    x = pd.DataFrame({"uid": np.repeat(np.arange(n_seg), 40), "t": step * 0.5, "cutter_id": np.where(sdc == 1, 9, step // 4), "sdc": sdc, "y": y.astype(int)})
    before = x.groupby(["uid", "cutter_id"], sort=False)["y"].cumsum() - x["y"]
    x = x[before == 0].reset_index(drop=True)
    n, group, far = len(x), 1 - x["sdc"], 15.0
    on = np.where(x["y"] == 1, 1.0, np.nan)
    return x.assign(gb=rng.integers(0, 3, n), vb=0, junction=0, group=group, lon=5.0 * group, lat=3.6 * group, near=True, cell=group * len(rl.DISTANCES), left=far, seg_left=far,
                    need=3.0 * on, line=on, touch=on, reach=0.5 * on, inside=False, lost=False, **noise(rng, n))


def run(*parts: pd.DataFrame, n_boot: int = 300, **kw) -> dict:
    acc: dict = {}
    for p in parts:
        lfl.collect(acc, p)
    return lfl.result(acc, n_boot, **kw)


@pytest.mark.parametrize("true_or", [1.0, 1.6])
def test_the_followers_beside_the_sdc_give_the_true_odds_ratio_and_the_others_do_not(true_or: float) -> None:
    r = run(world(true_or, 9000, seed=1))
    d, truth = r["designs"]["all_rows"], math.log(true_or)
    for what in ("completed", "attempts"):
        for how in lfl.ESTIMATORS:
            o = d["beside_sdc"][what][how]
            assert abs(o["log_odds_ratio"] - truth) < 3.0 * o["se"] and o["se"] < 0.09, (what, how)
    for how in lfl.ESTIMATORS:
        done = d["beside_sdc"]["completed"][how]["log_odds_ratio"]
        lost = d["beside_sdc"]["completed_unweighted"][how]["log_odds_ratio"]     # the losses alone
        assert lost > truth + 0.15 and lost > done + 0.15 and done - d["beside_sdc"]["completed_lost_twice"][how]["log_odds_ratio"] > 0.15
        behind = d["with_sdc"]["completed"][how]                                    # the place of the others: not all seen
        assert behind["log_odds_ratio"] > truth + 0.12
    s = r["steps"]
    assert s["registered"]["all_rows"]["beside_sdc"]["log_odds_ratio"] == pytest.approx(d["beside_sdc"]["completed_unweighted"][MH]["log_odds_ratio"])
    assert s["registered"]["all_rows"]["all_followers"]["log_odds_ratio"] > truth + 0.3
    place = r["by_place"]["all_rows"]["attempts"]
    assert abs(place["sdc"]["log_odds_ratio"] - truth) < 3 * place["sdc"]["se"]
    assert abs(place["behind_30_45_m"]["log_odds_ratio"] - math.log(SEEN["behind"])) < 3 * place["behind_30_45_m"]["se"]
    w = r["weight"]["all_rows"]["completed"]
    assert w["sdc"]["mean"] < w["human_beside_sdc"]["mean"] < w["human_other_direction"]["mean"]


@pytest.mark.parametrize("true_or", [1.0, 1.6])
def test_a_cut_in_that_ends_its_cutters_rows_misleads_the_pooled_estimator_but_not_the_one_within_the_instant(true_or: float) -> None:
    d, truth = run(chain(true_or, 6000, seed=3), n_boot=200)["designs"]["outside_junctions"]["beside_sdc"]["completed"], math.log(true_or)
    for how in (LOGIT, ADJUSTED):
        assert abs(d[how]["log_odds_ratio"] - truth) < 3 * d[how]["se"] and d[how]["se"] < 0.05
    assert d[MH]["log_odds_ratio"] > truth + 0.15


def test_the_curves_after_the_line_show_the_losses_that_go_with_a_lane_change() -> None:
    r = run(world(1.0, 4000, seed=2), n_boot=20)
    for g, name in enumerate(rl.GROUPS):
        q, want = r["records"]["all_rows"]["after_touching_the_line"][name], r["after_touching_the_line_expected"]["all_rows"][name]
        assert q["attempts"] > 200 and np.allclose(q["still_on_record"][:3], np.exp(-AFTER[g] * np.arange(1, 4)), atol=0.05)
        assert np.allclose(want[:3], np.exp(-LOSS[g] * np.arange(1, 4)), atol=0.03)


def test_the_lane_control_finds_a_lane_that_is_entered_more() -> None:
    """No SDC among the followers: 20 m ahead of it, twice as many cut-ins in its lane as in the next one, where more records are lost."""
    x = world(2.0, 6000, seed=5)
    x = x[x["group"] <= 1].assign(lon=20.0, lat=lambda q: np.where(q["group"] == 0, 0.4, 3.6), sdc=0, group=2, cell=lambda q: 10 + q["cell"] % 5)
    r = run(x, n_boot=50)
    d = r["lane_control"]["all_rows"]
    assert r["designs"]["all_rows"]["with_sdc"]["completed"][LOGIT]["log_odds_ratio"] is None                    # no SDC, no comparison with it
    for how in (LOGIT, MH):
        assert abs(d["completed"][how]["log_odds_ratio"] - math.log(2)) < 3 * d["completed"][how]["se"], how
        assert d["completed_unweighted"][how]["log_odds_ratio"] > d["completed"][how]["log_odds_ratio"] + 0.15


# ---- the sums against plain loops ---------------------------------------------------------------------

def some(seed: int, n: int = 2500, n_seg: int = 60) -> pd.DataFrame:
    """Rows with every column at random, sorted by segment; many of them at the limits of the designs."""
    rng = np.random.default_rng(seed)
    sdc, along = rng.random(n) < 0.2, rng.random(n) < 0.7
    lon = np.where(sdc, 0.0, rng.choice([-50, -45, -30, -20, -15, -10, -3, 0, 7, 10, 15, 15.5, 20, 30, 40, 40.5, 45, 60], n))
    lat = np.where(sdc, 0.0, rng.choice([-7, -5.5, -3.6, -1.5, -1.4, 0, 0.7, 1.5, 3.6, 5.4, 5.5, 9], n))
    group = np.select([sdc, ~along, (np.abs(lon) <= 15) & (np.abs(lat) >= 1.5)], [0, 3, 1], 2)
    y, tried = rng.random(n) < 0.05, rng.random(n) < 0.08
    expected = rng.uniform(0, 80, n)
    x = pd.DataFrame({"uid": np.sort(rng.integers(0, n_seg, n)) * 11 + 5, "t": rng.integers(0, 6, n) * 0.5, "cutter_id": rng.integers(1, 6, n), "gb": rng.integers(0, 5, n),
                      "vb": rng.integers(0, 3, n), "junction": rng.integers(0, 2, n), "sdc": sdc.astype(int), "y": y.astype(int), "group": group, "lon": lon, "lat": lat,
                      "near": expected <= 60, "cell": cells(group, expected), "left": rng.uniform(7.0, 12.0, n), "seg_left": rng.uniform(12.0, 15.0, n),
                      "need": np.where(y, 5.0, np.nan), "line": np.where(y & (rng.random(n) < 0.9), 2.0, np.nan), "touch": np.where(tried, 2.5, np.nan),
                      "reach": np.where(tried, rng.choice([0.0, 0.29, 0.3, 0.7], n), np.nan), "inside": rng.random(n) < 0.1, **noise(rng, n)})
    return x.assign(lost=rng.random(n) < 0.7)


def slow_mh(x: pd.DataFrame, keys: list[str], event: np.ndarray, w: np.ndarray) -> tuple[float, dict]:
    num = den = 0.0
    n = {"sdc": 0, "hdv": 0}
    for _, g in x.assign(e=event, w=np.where(event, w, 0.0)).groupby(keys):
        a, b = g[g["sdc"] == 1], g[g["sdc"] == 0]
        if len(a) == 0 or len(b) == 0:
            continue
        num += a["w"].sum() * (len(b) - b["w"].sum()) / len(g)
        den += b["w"].sum() * (len(a) - a["w"].sum()) / len(g)
        n["sdc"] += int(a["e"].sum())
        n["hdv"] += int(b["e"].sum())
    return math.log(num / den) if num > 0 and den > 0 else math.inf, n


def slow_design(name: str, x: pd.DataFrame) -> pd.DataFrame:
    if name in ("same_cutter", "all_followers"):
        return x
    drives_with = x[x["group"] != 3]
    if name == "with_sdc":
        return drives_with
    limit = {"beside_10_m": 10, "beside_20_m": 20, "beside_30_m": 30}.get(name, 15)
    other_lane = (drives_with["lat"] >= 1.5) | (drives_with["lat"] <= -1.5)
    keep = (drives_with["lon"] >= -limit) & (drives_with["lon"] <= limit) & other_lane
    if name == "beside_not_from_the_sdcs_lane":
        lat, left = drives_with["lat"], drives_with["to_left"] == 1
        keep &= ~((lat > 0) & (lat < 5.5) & left) & ~((lat < 0) & (lat > -5.5) & ~left)
    return drives_with[(drives_with["sdc"] == 1) | keep]


def weighted(x: pd.DataFrame) -> pd.DataFrame:
    """x with its weights, from its own curves, and the outcomes."""
    acc: dict = {}
    rl.collect(acc, x)
    cut_in, attempt = rl.weights(x, *rl.curves(acc))
    return x.assign(cut_in=cut_in, attempt=attempt, one=1.0, twice=cut_in ** 2, done=x["y"] == 1, tried=x["touch"].notna(), far=x["touch"].notna() & (x["reach"] >= 0.3))


OUTCOMES = {"completed": ("done", "cut_in"), "completed_unweighted": ("done", "one"), "completed_lost_twice": ("done", "twice"), "attempts": ("tried", "attempt"),
            "attempts_reach_0.3_m": ("far", "attempt")}


def check(got: dict, q: pd.DataFrame, event: str, w: str, cutter: bool) -> None:
    """The three estimators of `got` against plain loops over the rows q."""
    now = ["uid", "cutter_id", "t"] if cutter else ["uid", "t"]
    want, n = slow_mh(q, now if cutter else ["uid", "gb", "vb"], q[event].to_numpy(), q[w].to_numpy())
    mh = got[MH]
    assert mh["events_in_those_strata"] == n and (mh["log_odds_ratio"] is None if math.isinf(want) else mh["log_odds_ratio"] == pytest.approx(want, abs=1e-5))
    strata = q.groupby(now)
    both = q[(strata[event].transform("any") & (strata["sdc"].transform("max") > strata["sdc"].transform("min"))).to_numpy(bool)]
    bands = [both["sdc"] == 1, *(both["gb"] == i for i in range(1, 5)), *(both["vb"] == i for i in range(1, 3))]
    for how, more in ((LOGIT, []), (ADJUSTED, [both[c] for c in lfl.COVARIATES])):
        ref = clogit.fit(np.column_stack([*bands, *more]).astype(float), np.ones(len(both)), np.where(both[event], both[w], 0.0), both.groupby(now).ngroup().to_numpy(), both["uid"].to_numpy())
        fit = got[how]
        if ref["converged"] and math.isfinite(ref["cov"][0, 0]):
            assert fit["log_odds_ratio"] == pytest.approx(ref["beta"][0], abs=1e-4) and fit["se"] == pytest.approx(math.sqrt(ref["cov"][0, 0]), rel=1e-3)
        else:
            assert fit["log_odds_ratio"] is None
        assert fit["events_in_those_strata"] == {"sdc": int((both[event] & (both["sdc"] == 1)).sum()), "hdv": int((both[event] & (both["sdc"] == 0)).sum())}


@pytest.mark.parametrize("seed", [0, 1])
def test_every_design_equals_plain_loops(seed: int) -> None:
    x = some(seed, n=6000)
    r = run(x, n_boot=100)
    assert r["draws"] == 100 and tuple(r["designs"]["all_rows"]) == tuple(lfl.DESIGNS)
    fitted = 0
    for road in lfl.ROADS:
        near = weighted(x if road == "all_rows" else x[x["junction"] == 0])                       # the curves come from the rows of that road
        near = near[near["near"]]
        for name in lfl.DESIGNS:
            for what, (event, w) in OUTCOMES.items():
                got = r["designs"][road][name][what]
                check(got, slow_design(name, near if event == "done" else near[~near["inside"]]), event, w, name == "same_cutter")
                fitted += got[ADJUSTED]["log_odds_ratio"] is not None
        own = x[(x["group"] != 3) & (x["sdc"] == 0) & (x["lon"] > 15) & (x["lon"] <= 40) & ((x["junction"] == 0) | (road == "all_rows"))]
        lane = (own["lat"] > -1.5) & (own["lat"] < 1.5)
        own = weighted(own.assign(sdc=lane.astype(int), group=np.where(lane, 0, 1), cell=np.where(lane, 0, 5) + own["cell"] % 5))
        own = own[own["near"]]
        for what, (event, w) in OUTCOMES.items():
            check(r["lane_control"][road][what], own if event == "done" else own[~own["inside"]], event, w, False)
    assert fitted > 60


def test_the_steps_are_h1_as_s46_computes_it() -> None:
    x = some(3, n=6000)
    h1 = x.assign(weight=1.0, lag_gap=np.array([2.0, 7.0, 15.0, 30.0, 50.0])[x["gb"]], v_c=np.array([5.0, 10.0, 20.0])[x["vb"]])
    r = run(x, n_boot=2000)["steps"]
    for rows, m in (("registered", np.ones(len(x), dtype=bool)), ("near", x["near"].to_numpy())):
        for name in lfl.STEPS:
            got, want = r[rows]["all_rows"][name], s46.odds([s46.mh_segments(slow_design(name, h1[m]))])
            assert got["log_odds_ratio"] == pytest.approx(want["log_odds_ratio"], abs=1e-12) and got["events_in_those_strata"] == want["cut_ins_in_those_strata"]
            assert got["se"] == pytest.approx(want["se"], rel=0.1)                         # other draws, the same bootstrap


def test_places_against_the_humans_beside_the_sdc() -> None:
    x = some(4, n=5000, n_seg=40)
    got = run(x, n_boot=5)["by_place"]["outside_junctions"]["attempts"]
    q = weighted(x[x["junction"] == 0])
    q = q[q["near"] & (q["group"] != 3) & ~q["inside"]]
    limits = {"behind_more_than_45_m": (-99, -45), "behind_30_45_m": (-45, -30), "behind_15_30_m": (-30, -15), "ahead_15_30_m": (15, 30), "ahead_30_45_m": (30, 45), "ahead_more_than_45_m": (45, 99)}
    own_lane = (q["group"] == 2) & q["lon"].between(-15, 15)
    kinds = {"sdc": q["sdc"] == 1, "in_the_sdcs_lane_within_15_m": own_lane, **{k: (q["group"] == 2) & ~own_lane & (q["lon"] >= a) & (q["lon"] < b) for k, (a, b) in limits.items()}}
    place = sum((i + 1) * m.astype(int) for i, m in enumerate(kinds.values()))
    assert ((place == 0) == (q["group"] == 1)).all()
    now = q.assign(place=place).groupby(["uid", "t"])
    keep = (now["tried"].transform("any") & (now["place"].transform("nunique") > 1)).to_numpy(bool)
    q, kinds = q[keep], {k: m[keep] for k, m in kinds.items()}
    b = np.column_stack([*kinds.values(), *(q["gb"] == i for i in range(1, 5)), *(q["vb"] == i for i in range(1, 3))]).astype(float)
    ref = clogit.fit(b, np.ones(len(q)), np.where(q["tried"], q["attempt"], 0.0), q.groupby(["uid", "t"]).ngroup().to_numpy(), q["uid"].to_numpy())
    assert set(got) == {"human_beside_sdc", *kinds} and got["human_beside_sdc"]["rows"] == int((q["group"] == 1).sum())
    for j, (k, m) in enumerate(kinds.items()):
        assert got[k]["log_odds_ratio"] == pytest.approx(ref["beta"][j], abs=1e-5) and got[k]["se"] == pytest.approx(math.sqrt(ref["cov"][j, j]), rel=1e-4)
        assert got[k]["rows"] == int(m.sum()) and got[k]["events"] == int((m & q["tried"]).sum())


# ---- parts, clusters, empty tables ----------------------------------------------------------------------

def test_parts_add_up_to_the_whole() -> None:
    x = some(5)
    cut = [x[x["uid"] < 200], x[(x["uid"] >= 200) & (x["uid"] < 400)], x[x["uid"] >= 400]]
    whole = run(x, n_boot=200)
    assert run(*cut, n_boot=200) == whole
    json.dumps(whole, allow_nan=False)                                           # plain numbers only


def test_the_segments_without_rows_of_both_kinds_are_counted_but_not_kept() -> None:
    x = some(6)
    acc: dict = {}
    human = x["uid"] < 200
    lfl.collect(acc, x.assign(sdc=np.where(human, 0, x["sdc"]), group=np.where(human & (x["group"] == 0), 2, x["group"])))
    kept = pd.concat(acc["rows"])
    assert sum(len(u) for u in acc["uids"]) == x["uid"].nunique() and kept["near"].all()
    assert set(acc["uids"][0][kept["segment"].unique()]) <= set(x.loc[x["uid"] >= 200, "uid"])
    assert set(acc["uids"][0][pd.concat(acc["lane_rows"])["segment"].unique()]) & set(x.loc[human, "uid"])          # the control needs no SDC


def test_clusters_are_the_units_of_both_intervals() -> None:
    x = some(7, n=1500, n_seg=30)
    many = pd.concat([x.assign(uid=x["uid"] + 1000 * k) for k in range(6)], ignore_index=True)
    names = pd.Series({u: f"drive {u % 1000}" for u in many["uid"].unique()})
    one, six, alone = run(x, n_boot=2000), run(many, n_boot=2000, cluster=names), run(many, n_boot=2000)
    assert six["clusters"] == 30 and six["segments"] == 180
    for how in (LOGIT, MH):
        a, b, c = (r["designs"]["all_rows"]["all_followers"]["attempts"][how] for r in (one, six, alone))
        assert b["log_odds_ratio"] == pytest.approx(a["log_odds_ratio"], abs=0.02)
        assert b["se"] == pytest.approx(a["se"], rel=0.12) and c["se"] == pytest.approx(a["se"] / math.sqrt(6), rel=0.12)
    a, b = one["steps"]["registered"]["all_rows"]["all_followers"], six["steps"]["registered"]["all_rows"]["all_followers"]
    assert b["log_odds_ratio"] == pytest.approx(a["log_odds_ratio"]) and b["se"] == pytest.approx(a["se"], rel=0.12)
    with pytest.raises(ValueError, match="no cluster"):
        run(many, n_boot=5, cluster=names.iloc[1:])


def test_no_event_gives_no_number() -> None:
    x = some(8).assign(touch=np.nan, reach=np.nan)
    r = run(x.assign(y=np.where((x["y"] == 1) & (x["sdc"] == 1), 0, x["y"])), n_boot=5)                # no cut-in in front of the SDC
    d = r["designs"]["all_rows"]["beside_sdc"]
    for how in lfl.ESTIMATORS:
        assert d["completed"][how]["log_odds_ratio"] is None and d["completed"][how]["events_in_those_strata"]["sdc"] == 0
        assert d["attempts"][how] == {"log_odds_ratio": None, "events_in_those_strata": {"sdc": 0, "hdv": 0}}
    json.dumps(r, allow_nan=False)


# ---- gaps found by single changes of the code (for tests/test_like_for_like.py of commit 4580b4f) ----------------------------

def shorter(x: pd.DataFrame) -> pd.DataFrame:
    """Rows of some() whose records end from 0.3 s on where nothing happens: weights that are not 1 (in some() no record ends before 7 s)."""
    quiet = ((x["y"] == 0) & x["touch"].isna()).to_numpy()
    return x.assign(left=np.where(quiet, np.random.default_rng(1).uniform(0.3, 12.0, len(x)), x["left"]))


def test_weights_and_records_of_each_kind_of_road() -> None:
    x = shorter(some(5, n=4000))
    x["need"] = np.where(x["y"] == 1, np.random.default_rng(1).uniform(2.5, 6.9, len(x)), np.nan)
    r = run(x, n_boot=5)
    for road in lfl.ROADS:
        q = weighted(x if road == "all_rows" else x[x["junction"] == 0])
        assert q["cut_in"].max() > 1.2
        for i, g in enumerate(rl.GROUPS):
            k = q[q["group"] == i]
            assert r["records"][road]["rows"][g] == {"all": len(k), "near": int(k["near"].sum())}
            k = k[k["near"]]
            for what, event, w in (("completed", "done", "cut_in"), ("attempts", "tried", "attempt")):
                v = k.loc[k[event], w]
                assert r["weight"][road][what][g] == {"mean": round(float(v.mean()), 4), "max": round(float(v.max()), 4), "n": len(v)}
    for i, g in enumerate(rl.GROUPS):
        v = x.loc[(x["group"] == i) & x["near"] & (x["y"] == 1), "need"]
        assert list(r["need_s"][g].values()) == np.round(np.percentile(v, [5, 50, 95]), 2).tolist()


def test_the_main_comparison_with_weights_of_its_own_road() -> None:
    x = shorter(some(0, n=4000))
    got = run(x, n_boot=5)["designs"]["outside_junctions"]["beside_sdc"]
    near = weighted(x[x["junction"] == 0])
    near = near[near["near"]]
    for what, (event, w) in OUTCOMES.items():
        check(got[what], slow_design("beside_sdc", near if event == "done" else near[~near["inside"]]), event, w, False)


def test_the_intervals_of_the_bootstrap() -> None:
    rng = np.random.default_rng(9)
    p = {"unit": np.arange(400), "num": rng.exponential(1.0, 400), "den": rng.exponential(1.3, 400), "events": {"sdc": 1, "hdv": 1}}
    r = lfl.bootstrap(p, 1000, 4000, seed=3)
    log, se = r["log_odds_ratio"], r["se"]
    assert r["odds_ratio"] == round(math.exp(log), 4) and r["ci95"] == [round(math.exp(log + z * se), 4) for z in (-1.96, 1.96)]
    assert np.allclose(np.log(r["percentile_ci"]), [log - 1.96 * se, log + 1.96 * se], atol=0.2 * se)


def test_units_whose_weighted_events_exceed_their_rows_still_count() -> None:
    """A recorded cut-in that stands for more than one can exceed the rows of its stratum: n0 - e0 < 0 and both sums <= 0."""
    p = {"unit": np.arange(4), "num": np.array([2.0, 1.0, -0.2, 0.5]), "den": np.array([1.0, 1.5, 0.0, 0.7]), "events": {"sdc": 1, "hdv": 1}}
    assert lfl.bootstrap(p, 10, 50, seed=0)["log_odds_ratio"] == pytest.approx(math.log(3.3 / 3.2), abs=1e-12)


def test_the_steps_outside_junctions() -> None:
    x = some(3, n=6000)
    r = run(x, n_boot=5)["steps"]
    for rows, m in (("registered", np.ones(len(x), dtype=bool)), ("near", x["near"].to_numpy())):
        for name in lfl.STEPS:
            q = slow_design(name, x[m & (x["junction"] == 0).to_numpy()])
            want, n = slow_mh(q, ["uid", "gb", "vb"], (q["y"] == 1).to_numpy(), np.ones(len(q)))
            got = r[rows]["outside_junctions"][name]
            assert got["log_odds_ratio"] == pytest.approx(want, abs=1e-12) and got["events_in_those_strata"] == n


@pytest.mark.parametrize("what", ["completed", "attempts"])
def test_places_on_all_rows_with_the_junction_as_covariate(what: str) -> None:
    x = shorter(some(4, n=5000, n_seg=40))
    x = x[(x["sdc"] == 0) | (x["uid"] % 2 == 0)]                                    # half of the segments without a cutter in front of the SDC
    got = run(x, n_boot=5)["by_place"]["all_rows"][what]
    q, (event, w) = weighted(x), OUTCOMES[what]
    q = q[q["near"] & (q["group"] != 3) & ((what == "completed") | ~q["inside"])]
    lon, own_lane = q["lon"], (q["group"] == 2) & q["lon"].between(-15, 15)
    place = np.select([q["group"] == 0, q["group"] == 1, own_lane], [0, 1, 2], 3 + np.digitize(lon, [-45, -30, 0, 30, 45]))
    now = q.assign(place=place).groupby(["uid", "t"])
    keep = (now[event].transform("any") & (now["place"].transform("nunique") > 1)).to_numpy(bool)
    q, place = q[keep], place[keep]
    b = np.column_stack([*(place == i for i in (0, *range(2, 9))), q["junction"] == 1, *(q["gb"] == i for i in range(1, 5)), *(q["vb"] == i for i in range(1, 3))])
    ref = clogit.fit(b.astype(float), np.ones(len(q)), np.where(q[event], q[w], 0.0), q.groupby(["uid", "t"]).ngroup().to_numpy(), q["uid"].to_numpy())
    for j, k in enumerate(("sdc", "in_the_sdcs_lane_within_15_m", *lfl.PLACES)):
        assert got[k]["log_odds_ratio"] == pytest.approx(ref["beta"][j], abs=1e-5) and got[k]["se"] == pytest.approx(math.sqrt(ref["cov"][j, j]), rel=1e-4)


def test_the_next_lane_ends_at_five_and_a_half_metres() -> None:
    x = pd.DataFrame({"sdc": 0, "group": 1, "lon": 0.0, "lat": [1.5, 5.49, 5.5, -5.49, -5.5, 5.49], "to_left": [1, 1, 1, 0, 0, 0]})
    assert lfl.followers(x, "beside_not_from_the_sdcs_lane").tolist() == [False, False, True, False, True, True]


def test_every_interval_has_all_draws_over_all_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    acc: dict = {}
    lfl.collect(acc, some(2))
    real, drawn = np.random.default_rng, []

    class Counting:
        def __init__(self, seed: int) -> None:
            self.rng = real(seed)
            drawn.append([0, set()])

        def multinomial(self, n: int, p: np.ndarray, size: int) -> np.ndarray:
            drawn[-1][0] += size
            drawn[-1][1].add(n)
            return self.rng.multinomial(n, p, size=size)

    monkeypatch.setattr(lfl.np.random, "default_rng", Counting)
    lfl.result(acc, 450)
    assert len(drawn) > 50 and all(k == 450 and n == {60} for k, n in drawn)
