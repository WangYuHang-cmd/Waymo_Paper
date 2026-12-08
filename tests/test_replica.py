"""womdcut.replica: the map-free detector on synthetic scenes, including its known false positives."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from womdcut import replica as rp
from womdcut import synth
from womdcut.proto_io import parse_scenario

WIDE = replace(rp.CENTER, stab="y10")      # a reading under which a 4 s lane change passes the duration rule


def table(scene, axis: str = "target", **opts):
    proto, truth = scene(**opts)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    return pd.DataFrame(rp.candidates(s, axis=axis)), truth


def tracks(ev: pd.DataFrame, truth: dict) -> list[tuple[int, int]]:
    """(target track, cutter track) of every event."""
    idx = {int(i): k for k, i in enumerate(truth["object_id"])}
    return sorted((idx[t], idx[c]) for t, c in zip(ev["target_id"], ev["cutter_id"], strict=True))


def test_family_is_unique_and_contains_the_centre() -> None:
    fam = rp.family()
    assert fam[0] == rp.CENTER and len(fam) == len(set(fam)) == 392
    assert rp.CENTER.label() == "center" and replace(rp.CENTER, thr=2.0, prox="gap").label() == "thr=2.0,prox=gap"


def test_cut_in_ahead_of_the_sdc_and_its_metrics() -> None:
    tab, truth = table(synth.scene_cutin_straight)
    ev = rp.select(tab, WIDE)
    assert tracks(ev, truth) == [(0, 1)] and bool(ev["target_is_sdc"].iloc[0])
    r = ev.iloc[0]
    # lateral offset of the cutter from the SDC's lane: 3.7 (1 - q(tau)); the first step with |y| <= 1.75
    t = 0.1 * np.arange(91)
    tau = np.clip((t - 2.03) / 4.3, 0, 1)
    y = 3.7 * (1 - (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5))
    te = int(np.flatnonzero(y <= 1.75)[0])
    assert r["t_e"] == te and r["side"] == 1
    assert r["gap"] == pytest.approx(18.0 + 1.0 * t[te] - 0.5 * (4.6 + 5.2), abs=0.02)     # s_C - s_SDC = 18 + t
    assert r["duration"] == pytest.approx(0.1 * (int(np.flatnonzero(y <= 1.0)[0]) - te))
    assert r["cutin_speed_kmh"] == pytest.approx(3.6 * np.hypot(14.0, 3.7 * 1.875 / 4.3), rel=0.01)
    assert r["speed_diff_kmh"] == pytest.approx(r["cutin_speed_kmh"] - 3.6 * 13.0, abs=0.01)
    assert r["closing"] < 0 and np.isnan(r["ttc"])            # the cutter is faster: no TTC
    assert r["lead_drop_kmh"] == pytest.approx(0.0, abs=1e-3)   # the SDC keeps its speed
    assert r["dmin_gap"] == pytest.approx(r["gap"], abs=0.01)   # the gap grows, so its minimum is at the entry
    assert r["dmin_center"] > r["gap"] and r["dmin_net"] < r["dmin_center"]


def test_duration_rule_rejects_a_normal_lane_change_under_the_15_reading() -> None:
    """From |y| = 1.75 m to 1.5 m a 4.3 s lane change needs 0.2 s, less than the 0.5 s minimum."""
    tab, _ = table(synth.scene_cutin_straight)
    assert len(rp.select(tab, rp.CENTER)) == 0 and len(rp.select(tab, replace(rp.CENTER, thr=2.25))) == 0


def test_straight_driving_gives_no_event() -> None:
    tab, _ = table(synth.scene_no_lane_change)
    assert len(tab) == 0


def test_false_positive_when_the_target_changes_lane() -> None:
    """The SDC moves into the lane of a vehicle that never leaves its lane; in the SDC's frame that vehicle
    'enters the SDC's lane' and the map-free detector reports a cut-in ahead of the SDC. The SDC's yaw during
    its own lane change also swings the vehicle 27 m ahead sideways at up to 3.8 m/s in that frame."""
    tab, truth = table(synth.scene_target_changes_lane)
    sdc = truth["sdc_track_index"]
    assert truth["lane_changes"][0]["track_index"] == sdc      # the only real lane change is the SDC's own
    # the vehicle is 27 m ahead front to front, so only readings that measure the 25 m as a gap can report it
    reported = [(thr, stab) for thr in rp.THRS for stab in rp.STABS
                if tracks(rp.select(tab, replace(rp.CENTER, thr=thr, stab=stab, prox="gap")), truth) == [(sdc, 0)]]
    assert len(reported) == 10 and (1.75, "v") in reported and (2.0, "y10") in reported
    assert all(len(rp.select(tab, replace(rp.CENTER, thr=thr, stab=stab))) == 0 for thr in rp.THRS for stab in rp.STABS)
    rows = tab[(tab.target == sdc) & (tab.cutter == 0) & (tab.thr == 1.75)]
    assert len(rows) == 2 and rows["vy_peak_y10"].max() > 3.0  # it "enters" twice, once from each side


def test_one_cut_in_is_attributed_to_every_follower_within_range() -> None:
    """Nothing in the eight rules requires the target to be the nearest follower."""
    road = synth.straight_road(n_lanes=2, length=400.0)
    vehicles = [
        synth.VehicleSpec(5.2, 2.3, 2.3, lane=1, s0=30.0, speed=12.0),                                  # SDC, far follower
        synth.VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=42.0, speed=12.0),                                  # near follower
        synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=52.0, speed=12.5, lane_change=synth.LaneChange(2.0, 4.0, 1)),
    ]
    proto, truth = synth.build_scenario(road, vehicles, T=91, sdc=0)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    ev = rp.select(pd.DataFrame(rp.candidates(s)), WIDE)
    assert truth["lane_changes"][0]["lag_id"] == truth["object_id"][1]          # the true follower is track 1
    assert tracks(ev, truth) == [(0, 2), (1, 2)]                                # reported for the SDC as well
    gaps_by_target = dict(zip(ev["target_is_sdc"], ev["gap"], strict=True))
    # 12 m between the two followers' centres, and the SDC is 0.4 m longer
    assert gaps_by_target[True] == pytest.approx(gaps_by_target[False] + 12.0 - 0.5 * (5.2 - 4.8), abs=0.05)


def test_rules_are_applied() -> None:
    tab, _ = table(synth.scene_cutin_straight)
    base = len(rp.select(tab, WIDE))
    assert base == 1
    assert len(rp.select(tab, replace(WIDE, n_pre=60))) == 0                       # rule 2: 43 steps in the band
    slow = tab.assign(v_min_y10=1.0)
    assert len(rp.select(slow, WIDE)) == 0                                         # rule 1
    far = tab.assign(front_e=30.0)
    assert len(rp.select(far, WIDE)) == 0 and len(rp.select(far, replace(WIDE, prox="gap"))) == 1   # rule 3
    behind = tab.assign(x_c_y10=-1.0)
    assert len(rp.select(behind, WIDE)) == 0                                       # rule 5
    still = tab.assign(vy_peak_y10=0.1)
    assert len(rp.select(still, WIDE)) == 0                                        # rule 6
    out = tab.assign(y_post5_y10=1.7)
    assert len(rp.select(out, WIDE)) == 0                                          # rule 8
    assert len(rp.select(tab.assign(v_t=1.0), replace(WIDE, target_moving=True))) == 0


def test_physical_event_key_is_shared_by_overlapping_windows() -> None:
    """The same cut-in seen in two windows cut from one segment gets the same key, different cut-ins do not."""
    from womdcut.segments import window_from_segment

    proto, _ = synth.scene_cutin_straight(T=199)
    seg = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    keys = []
    for start in (0, 20):
        win = window_from_segment(seg, start, 91, uid=100 + start, scenario_id=f"w{start}")
        ev = rp.select(pd.DataFrame(rp.candidates(win)), WIDE)
        ev = ev[ev.target_is_sdc]
        assert len(ev) == 1
        keys.append((ev["phys_key"].iloc[0], int(ev["t_e"].iloc[0]) + start))
    assert keys[0] == keys[1]                                    # same key, same instant on the segment timeline
    other, _ = table(synth.scene_cutin_hdv_target)
    assert set(rp.select(other, WIDE)["phys_key"]).isdisjoint({keys[0][0]})


def test_prefilter_changes_no_selection() -> None:
    for scene in (synth.scene_cutin_straight, synth.scene_target_changes_lane, synth.scene_intervening_vehicle,
                  synth.scene_merge, synth.scene_overpass):
        proto, _ = scene()
        s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
        for axis in ("target", "sdc"):
            full = pd.DataFrame(rp.candidates(s, axis=axis))
            small = pd.DataFrame(rp.candidates(s, axis=axis, prefilter=True))
            assert len(small) < len(full)
            for st in rp.family():
                if st.axis != axis:
                    continue
                a = rp.select(full, st)
                b = rp.select(small, st) if len(small) else a.iloc[:0]
                assert len(a) == len(b) and (len(a) == 0 or np.allclose(a["gap"].to_numpy(), b["gap"].to_numpy()))


def test_sdc_axis_changes_nothing_for_an_sdc_target() -> None:
    a, truth = table(synth.scene_cutin_straight)
    b, _ = table(synth.scene_cutin_straight, axis="sdc")
    ea, eb = rp.select(a, WIDE), rp.select(b, replace(WIDE, axis="sdc"))
    assert ea[ea.target_is_sdc][["t_e", "gap"]].to_numpy() == pytest.approx(eb[eb.target_is_sdc][["t_e", "gap"]].to_numpy())
