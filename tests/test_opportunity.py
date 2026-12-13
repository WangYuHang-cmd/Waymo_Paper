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
