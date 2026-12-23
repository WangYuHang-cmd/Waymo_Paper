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


def cells(group: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return group * len(rl.DISTANCES) + np.where(expected <= rl.NEAR, np.digitize(expected, rl.BANDS), len(rl.DISTANCES) - 1)


# ---- a world with a known truth ---------------------------------------------------------------------

LOSS = (0.01, 0.03, 0.05, 0.15)         # 1/s, by kind of follower, before the line
AFTER = (0.01, 0.12, 0.08, 0.20)        # and from the line on
SEEN = {"beside": 1.0, "behind": 0.6}   # share of the lane changes that are detected, by place


def world(true_or: float, n_seg: int, seed: int) -> pd.DataFrame:
    """Rows of `n_seg` segments as record_loss.columns() gives them: 10 instants with 4 cutters each, whose followers are the SDC, a human
    beside it, one behind it and one in another direction. Every cutter starts at the same rate, times `true_or` in front of the SDC,
    and slower or faster with the bands; behind the SDC part of the lane changes is not seen; records end at the rates LOSS and AFTER."""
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
                      "sdc": (group == 0).astype(int), "y": y.astype(int), "group": group, "lon": lon, "near": True, "cell": cells(group, expected),
                      "left": left, "seg_left": seg_left, "need": np.where(y, need, np.nan), "line": np.where(y, line, np.nan),
                      "touch": np.where(tried, line, np.nan), "reach": np.where(tried, 0.5, np.nan), "inside": False})
    return x.assign(lost=x["seg_left"] - x["left"] >= rl.GOES_ON_S)


def run(*parts: pd.DataFrame, n_boot: int = 300, **kw) -> dict:
    acc: dict = {}
    for p in parts:
        lfl.collect(acc, p)
    return lfl.result(acc, n_boot, **kw)


@pytest.mark.parametrize("true_or", [1.0, 1.6])
def test_the_followers_beside_the_sdc_give_the_true_odds_ratio_and_the_others_do_not(true_or: float) -> None:
    r = run(world(true_or, 9000, seed=1))
    d, truth = r["designs"]["all_rows"], math.log(true_or)
    for name in ("beside_sdc", "beside_same_instant"):
        for what in ("completed", "attempts"):
            for how, o in d[name][what].items():
                assert abs(o["log_odds_ratio"] - truth) < 3.0 * o["se"] and o["se"] < 0.09, (name, what, how)
    for how in ("mantel_haenszel", "conditional_logit"):
        lost = d["beside_sdc"]["completed_unweighted"][how]                       # the losses alone
        assert lost["log_odds_ratio"] > truth + 0.15 and lost["log_odds_ratio"] > d["beside_sdc"]["completed"][how]["log_odds_ratio"] + 0.15
        behind = d["with_sdc"]["completed"][how]                                    # the place of the others: not all seen
        assert behind["log_odds_ratio"] > truth + 0.12
    s = r["steps"]
    assert s["registered"]["all_rows"]["beside_sdc"]["log_odds_ratio"] == pytest.approx(d["beside_sdc"]["completed_unweighted"]["mantel_haenszel"]["log_odds_ratio"])
    assert s["registered"]["all_rows"]["all_followers"]["log_odds_ratio"] > truth + 0.3
    place = r["by_place"]["all_rows"]["attempts"]
    assert abs(place["sdc"]["log_odds_ratio"] - truth) < 3 * place["sdc"]["se"]
    assert abs(place["behind_30_45_m"]["log_odds_ratio"] - math.log(SEEN["behind"])) < 3 * place["behind_30_45_m"]["se"]
    w = r["weight"]["completed"]
    assert w["sdc"]["mean"] < w["human_beside_sdc"]["mean"] < w["human_other_direction"]["mean"]


def test_the_curves_after_the_line_show_the_losses_that_go_with_a_lane_change() -> None:
    r = run(world(1.0, 4000, seed=2), n_boot=20)
    for g, name in enumerate(rl.GROUPS):
        q, want = r["records"]["after_touching_the_line"][name], r["after_touching_the_line_expected"][name]
        assert q["attempts"] > 200 and np.allclose(q["still_on_record"][:3], np.exp(-AFTER[g] * np.arange(1, 4)), atol=0.05)
        assert np.allclose(want[:3], np.exp(-LOSS[g] * np.arange(1, 4)), atol=0.03)


# ---- the sums against plain loops ---------------------------------------------------------------------

def some(seed: int, n: int = 2500, n_seg: int = 60) -> pd.DataFrame:
    """Rows with every column at random, sorted by segment."""
    rng = np.random.default_rng(seed)
    group = rng.choice(4, n, p=[0.2, 0.25, 0.3, 0.25])
    y, tried = rng.random(n) < 0.05, rng.random(n) < 0.08
    expected = rng.uniform(0, 80, n)
    x = pd.DataFrame({"uid": np.sort(rng.integers(0, n_seg, n)) * 11 + 5, "t": rng.integers(0, 6, n) * 0.5, "cutter_id": rng.integers(1, 6, n), "gb": rng.integers(0, 5, n),
                      "vb": rng.integers(0, 3, n), "junction": rng.integers(0, 2, n), "sdc": (group == 0).astype(int), "y": y.astype(int), "group": group,
                      "lon": np.select([group == 0, group == 1], [0.0, rng.uniform(-15, 15, n)], rng.choice([-1, 1], n) * rng.uniform(15.1, 60, n)),
                      "near": expected <= 60, "cell": cells(group, expected), "left": rng.uniform(7.0, 12.0, n), "seg_left": rng.uniform(12.0, 15.0, n),
                      "need": np.where(y, 5.0, np.nan), "line": np.where(y & (rng.random(n) < 0.9), 2.0, np.nan), "touch": np.where(tried, 2.5, np.nan),
                      "reach": np.where(tried, rng.uniform(0, 0.8, n), np.nan), "inside": rng.random(n) < 0.1})
    return x.assign(lost=rng.random(n) < 0.7)


def slow(x: pd.DataFrame, keys: list[str], event: np.ndarray, w: np.ndarray) -> tuple[float, dict]:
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


KEYS = {"segment": ["uid", "gb", "vb"], "instant": ["uid", "t"], "cutter": ["uid", "cutter_id"]}


def slow_design(name: str, x: pd.DataFrame) -> pd.DataFrame:
    limit = {"beside_sdc": 15, "beside_10_m": 10, "beside_20_m": 20, "beside_30_m": 30, "beside_same_instant": 15, "with_sdc": 1e9}.get(name)
    return x if limit is None else x[(x["sdc"] == 1) | ((x["group"] != 3) & (x["lon"].abs() <= limit))]


@pytest.mark.parametrize("seed", [0, 1])
def test_every_design_equals_plain_loops(seed: int) -> None:
    x = some(seed)
    r = run(x, n_boot=100)
    acc: dict = {}
    rl.collect(acc, x)
    cut_in, attempt = rl.weights(x, *rl.curves(acc))
    x = x.assign(cut_in=cut_in, attempt=attempt, one=1.0, done=x["y"] == 1, tried=x["touch"].notna(), far=x["touch"].notna() & (x["reach"] >= 0.3))
    near = x[x["near"]]
    outcomes = {"completed": ("done", "cut_in", near), "completed_unweighted": ("done", "one", near), "attempts": ("tried", "attempt", near[~near["inside"]]),
                "attempts_reach_0.3_m": ("far", "attempt", near[~near["inside"]])}
    for road in lfl.ROADS:
        for name, (_, share) in lfl.DESIGNS.items():
            for what, (event, w, rows) in outcomes.items():
                q = slow_design(name, rows if road == "all_rows" else rows[rows["junction"] == 0])
                want, n = slow(q, KEYS[share], q[event].to_numpy(), q[w].to_numpy())
                got = r["designs"][road][name][what]
                mh = got["mantel_haenszel"]
                assert mh["events_in_those_strata"] == n and (mh["log_odds_ratio"] is None if math.isinf(want) else mh["log_odds_ratio"] == pytest.approx(want, abs=1e-5))
                keys = KEYS[share][:1] if share == "segment" else KEYS[share]
                strata = q.groupby(keys)
                both = q[(strata[event].transform("any") & (strata["sdc"].transform("max") > strata["sdc"].transform("min"))).to_numpy(bool)]
                b = np.column_stack([both["sdc"] == 1, *(both["gb"] == i for i in range(1, 5)), *(both["vb"] == i for i in range(1, 3))]).astype(float)
                ref = clogit.fit(b, np.ones(len(both)), np.where(both[event], both[w], 0.0), both.groupby(keys).ngroup().to_numpy(), both["uid"].to_numpy())
                fit = got["conditional_logit"]
                if math.isfinite(ref["cov"][0, 0]):
                    assert fit["log_odds_ratio"] == pytest.approx(ref["beta"][0], abs=1e-5) and fit["se"] == pytest.approx(math.sqrt(ref["cov"][0, 0]), rel=1e-4)
                else:
                    assert fit["log_odds_ratio"] is None and abs(ref["beta"][0]) == clogit.LARGEST
                assert fit["events_in_those_strata"] == {"sdc": int((both[event] & (both["sdc"] == 1)).sum()), "hdv": int((both[event] & (both["sdc"] == 0)).sum())}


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
    acc: dict = {}
    rl.collect(acc, x)
    x = x.assign(w=rl.weights(x, *rl.curves(acc))[1])
    q = x[x["near"] & (x["junction"] == 0) & (x["group"] != 3) & ~x["inside"]]
    g = q.assign(tried=q["touch"].notna(), place=np.where(q["group"] < 2, q["group"], 2 + np.digitize(q["lon"], [-45, -30, 0, 30, 45]))).groupby("uid")
    q = q[(g["tried"].transform("any") & (g["place"].transform("nunique") > 1)).to_numpy(bool)]
    limits = {"behind_more_than_45_m": (-99, -45), "behind_30_45_m": (-45, -30), "behind_15_30_m": (-30, -15), "ahead_15_30_m": (15, 30), "ahead_30_45_m": (30, 45), "ahead_more_than_45_m": (45, 99)}
    kinds = {"sdc": q["sdc"] == 1, **{k: (q["group"] == 2) & (q["lon"] >= a) & (q["lon"] < b) for k, (a, b) in limits.items()}}
    b = np.column_stack([*kinds.values(), *(q["gb"] == i for i in range(1, 5)), *(q["vb"] == i for i in range(1, 3))]).astype(float)
    ref = clogit.fit(b, np.ones(len(q)), np.where(q["touch"].notna(), q["w"], 0.0), q["uid"].to_numpy(), q["uid"].to_numpy())
    assert list(got) == ["human_beside_sdc", *kinds] and got["human_beside_sdc"]["rows"] == int((q["group"] == 1).sum())
    for j, (k, m) in enumerate(kinds.items()):
        assert got[k]["log_odds_ratio"] == pytest.approx(ref["beta"][j], abs=1e-5) and got[k]["se"] == pytest.approx(math.sqrt(ref["cov"][j, j]), rel=1e-4)
        assert got[k]["rows"] == int(m.sum()) and got[k]["events"] == int((m & q["touch"].notna()).sum())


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
    lfl.collect(acc, x.assign(sdc=np.where(x["uid"] < 200, 0, x["sdc"]), group=np.where((x["uid"] < 200) & (x["group"] == 0), 1, x["group"])))
    kept = pd.concat(acc["rows"])
    assert sum(len(u) for u in acc["uids"]) == x["uid"].nunique() and kept["near"].all()
    assert set(acc["uids"][0][kept["segment"].unique()]) <= set(x.loc[x["uid"] >= 200, "uid"])


def test_clusters_are_the_units_of_both_intervals() -> None:
    x = some(7, n=1500, n_seg=30)
    many = pd.concat([x.assign(uid=x["uid"] + 1000 * k) for k in range(6)], ignore_index=True)
    names = pd.Series({u: f"drive {u % 1000}" for u in many["uid"].unique()})
    one, six, alone = run(x, n_boot=2000), run(many, n_boot=2000, cluster=names), run(many, n_boot=2000)
    assert six["clusters"] == 30 and six["segments"] == 180
    for how in ("mantel_haenszel", "conditional_logit"):
        a, b, c = (r["designs"]["all_rows"]["beside_sdc"]["attempts"][how] for r in (one, six, alone))
        assert b["log_odds_ratio"] == pytest.approx(a["log_odds_ratio"], abs=0.02)
        assert b["se"] == pytest.approx(a["se"], rel=0.12) and c["se"] == pytest.approx(a["se"] / math.sqrt(6), rel=0.12)
    a, b = one["steps"]["registered"]["all_rows"]["beside_sdc"], six["steps"]["registered"]["all_rows"]["beside_sdc"]
    assert b["log_odds_ratio"] == pytest.approx(a["log_odds_ratio"]) and b["se"] == pytest.approx(a["se"], rel=0.12)
    with pytest.raises(ValueError, match="no cluster"):
        run(many, n_boot=5, cluster=names.iloc[1:])


def test_no_event_gives_no_number() -> None:
    x = some(8).assign(touch=np.nan, reach=np.nan)
    r = run(x.assign(y=np.where((x["y"] == 1) & (x["sdc"] == 1), 0, x["y"])), n_boot=5)                # no cut-in in front of the SDC
    d = r["designs"]["all_rows"]["beside_sdc"]
    for how in ("mantel_haenszel", "conditional_logit"):
        assert d["completed"][how]["log_odds_ratio"] is None and d["completed"][how]["events_in_those_strata"]["sdc"] == 0
        assert d["attempts"][how] == {"log_odds_ratio": None, "events_in_those_strata": {"sdc": 0, "hdv": 0}}
    json.dumps(r, allow_nan=False)
