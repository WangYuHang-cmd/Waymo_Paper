"""womdcut.opportunity on synthetic scenes."""
from __future__ import annotations

import pytest

from womdcut import gaps, synth
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import opportunity as op
from womdcut.proto_io import parse_scenario


def table(scene, keep_other: float = 1.0, **opts):
    proto, truth = scene(**opts)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    a = la.associate(s, g, k)
    changes = []
    for ev in lc.detect(s, g, k, a):
        if ev["valid"]:
            ev["lag_track"] = gaps.measure(s, g, k, a, ev, anchors=("t_x",))["lag_track"]
            changes.append(ev)
    return s, truth, changes, op.rows(s, g, k, a, changes, keep_other=keep_other)


def test_the_cut_in_is_one_outcome_row_and_the_cutter_then_leaves_the_risk_set() -> None:
    s, truth, changes, rows = table(synth.scene_cutin_straight)
    lc_ = truth["lane_changes"][0]
    origin = changes[0]["lane_from"]
    mine = sorted((r for r in rows if r["cutter_track"] == lc_["track_index"] and r["side"] == "right" and r["lane_a"] == origin),
                  key=lambda r: r["t"])
    assert mine and all(r["follower_is_sdc"] for r in mine)
    hits = [r for r in mine if r["y_on"]]
    assert len(hits) == 1 and hits[0]["ev_lag_is_f"] is True
    t_on = changes[0]["t_on"]
    assert hits[0]["t"] <= t_on < hits[0]["t"] + 0.5
    assert all(r["t"] <= t_on for r in mine)                                  # no row during the manoeuvre
    assert sum(r["y_x"] for r in rows) == 0                                    # the crossing is 2 s later: no row then
    first = mine[0]
    assert first["t"] == 0.0 and first["lag_dist"] == pytest.approx(18.0, abs=0.05)   # s0 38 vs 20, same speed + 1 m/s
    assert first["lag_gap"] == pytest.approx(18.0 - 0.5 * (4.6 + 5.2), abs=0.05)
    assert first["closing_lag"] == pytest.approx(13.0 - 14.0, abs=0.05)


def test_no_rows_without_a_neighbouring_lane_or_a_follower() -> None:
    road = synth.straight_road(n_lanes=1, length=400.0)
    proto, _ = synth.build_scenario(road, [synth.VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=20.0, speed=10.0),
                                          synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=50.0, speed=10.0)], T=91)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    g = lg.build(s.map)
    k = km.smooth(s)
    assert op.rows(s, g, k, la.associate(s, g, k), [], keep_other=1.0) == []
    road2 = synth.straight_road(n_lanes=2, length=400.0)
    for front, n_rows in ((50.0, 18), (200.0, 0)):     # 18 instants (steps 0, 5, ..., 85); 180 m is beyond 60 m
        proto, _ = synth.build_scenario(road2, [synth.VehicleSpec(5.2, 2.3, 2.3, lane=0, s0=front, speed=10.0),
                                               synth.VehicleSpec(4.6, 1.9, 1.5, lane=1, s0=20.0, speed=10.0)], T=91)
        s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
        g = lg.build(s.map)
        k = km.smooth(s)
        rows = op.rows(s, g, k, la.associate(s, g, k), [], keep_other=1.0)
        assert len(rows) == n_rows
        assert all(r["cutter_track"] == 0 and r["follower_track"] == 1 and r["side"] == "right" for r in rows)
        assert all(r["lag_dist"] == pytest.approx(front - 20.0, abs=0.05) for r in rows)


def test_sampling_keeps_sdc_and_outcome_rows() -> None:
    _, truth, _, all_rows = table(synth.scene_cutin_hdv_target)
    _, _, _, few = table(synth.scene_cutin_hdv_target, keep_other=0.0)
    assert all(r["follower_is_sdc"] or r["y_on"] or r["y_x"] for r in few)
    kept = [r for r in all_rows if r["follower_is_sdc"] or r["y_on"] or r["y_x"]]
    assert len(few) == len(kept) and all(r["weight"] == 1.0 for r in few)
    others = [r for r in all_rows if not (r["follower_is_sdc"] or r["y_on"] or r["y_x"])]
    assert others and all(r["weight"] == 1.0 for r in others)                 # keep_other = 1: weight 1
    hit = [r for r in all_rows if r["y_on"]]
    assert len(hit) == 1 and not hit[0]["follower_is_sdc"] and hit[0]["follower_id"] == truth["lane_changes"][0]["lag_id"]


class _Graph:
    """The two fields of a lane graph that op._chain_after reads."""

    def __init__(self, succ: dict[int, list[int]], length: list[float]) -> None:
        import numpy as np
        self.length = np.asarray(length, dtype=float)
        self.succ = [np.asarray(succ.get(i, []), dtype=np.int64) for i in range(len(length))]


def test_lane_end_chain_is_exact_and_independent_of_the_order_of_calls() -> None:
    # 0 -> 1 -> 2 (end); 0 -> 3 -> 4 -> 5 ... a long chain of 20 m lanes; 6 <-> 7 a cycle; 8 alone
    succ = {0: [1, 3], 1: [2], 3: [4], 4: [5], 5: [9], 9: [10], 10: [11], 11: [12], 12: [13], 13: [14], 14: [15],
            15: [16], 16: [17], 17: [18], 18: [19], 19: [20], 6: [7], 7: [6]}
    length = [20.0] * 21
    length[1], length[2] = 50.0, 30.0
    g = _Graph(succ, length)
    want = {0: 300.0, 1: 30.0, 2: 0.0, 3: 280.0, 12: 160.0, 19: 20.0, 6: 300.0, 8: 0.0}
    for order in (list(want), list(reversed(want)), [12, 19, 3, 0, 6, 1, 2, 8]):
        cache: dict = {}
        got = {lane: op._chain_after(g, lane, cache) for lane in order}
        assert got == pytest.approx(want)


def test_no_duplicate_rows() -> None:
    for scene in (synth.scene_cutin_straight, synth.scene_cutin_hdv_target):
        _, _, _, rows = table(scene)
        keys = [(r["t"], r["cutter_track"], r["follower_track"], r["side"], r["lane_a"], r["lane_b"]) for r in rows]
        assert rows and len(keys) == len(set(keys))


def test_one_row_per_opportunity() -> None:
    import pandas as pd
    base = {"uid": 1, "t": 2.0, "cutter_id": 10, "side": "left", "follower_id": 20}
    d = pd.DataFrame([
        {**base, "lane_b": 5, "lag_gap": 7.0, "y_on": True, "y_x": False, "ev_lag_is_f": True},    # the outcome row
        {**base, "lane_b": 3, "lag_gap": 7.2, "y_on": False, "y_x": False, "ev_lag_is_f": None},   # same opportunity
        {**base, "t": 2.5, "lane_b": 3, "lag_gap": 6.0, "y_on": False, "y_x": False, "ev_lag_is_f": None},
        {**base, "follower_id": 21, "lane_b": 3, "lag_gap": 15.0, "y_on": False, "y_x": True, "ev_lag_is_f": False},
    ])
    out = op.one_row_per_opportunity(d)
    assert len(out) == 3
    one = out[(out["t"] == 2.0) & (out["follower_id"] == 20)].iloc[0]
    assert one["lane_b"] == 3 and one["lag_gap"] == 7.2                 # covariates of the lowest lane_b
    assert bool(one["y_on"]) and one["ev_lag_is_f"] is True             # the outcome counted once
    assert out["y_on"].sum() == 1
    other = out[out["follower_id"] == 21].iloc[0]
    assert bool(other["y_x"]) and other["lag_gap"] == 15.0              # single rows unchanged



def test_one_credit_per_lane_change_and_eligible_representative() -> None:
    import pandas as pd
    base = {"uid": 1, "t": 2.0, "cutter_id": 10, "side": "left", "y_x": False}
    d = pd.DataFrame([
        # two followers on two target lanes of one (cutter, side, instant); the lane change matches both corridors
        {**base, "follower_id": 20, "lane_b": 7, "lag_dist": 30.0, "lag_gap": 25.0, "y_on": True, "ev_lag_is_f": False},
        {**base, "follower_id": 21, "lane_b": 8, "lag_dist": 15.0, "lag_gap": 10.0, "y_on": True, "ev_lag_is_f": True},
        # one opportunity in two rows; the lower lane_b is not eligible (lag gap <= 0), the other is
        {**base, "t": 3.0, "follower_id": 22, "lane_b": 4, "lag_dist": 5.0, "lag_gap": -0.1, "y_on": False, "ev_lag_is_f": None},
        {**base, "t": 3.0, "follower_id": 22, "lane_b": 5, "lag_dist": 5.2, "lag_gap": 0.2, "y_on": True, "ev_lag_is_f": True},
    ])
    out = op.one_row_per_opportunity(d, prefer=d["lag_gap"] > 0)
    at2 = out[out["t"] == 2.0].set_index("follower_id")
    assert len(at2) == 2 and at2["y_on"].tolist() == [False, True]      # credited to the follower at the crossing
    at3 = out[out["t"] == 3.0].iloc[0]
    assert len(out[out["t"] == 3.0]) == 1 and at3["lane_b"] == 5 and bool(at3["y_on"])
    # without the crossing information the nearest follower gets the credit
    out2 = op.one_row_per_opportunity(d.drop(columns="ev_lag_is_f"), prefer=d["lag_gap"] > 0)
    assert out2[(out2["t"] == 2.0) & out2["y_on"]]["follower_id"].tolist() == [21]
