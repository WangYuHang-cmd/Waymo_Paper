"""womdcut.nuplan and scripts/s60_nuplan_ingest.py on tiny synthetic nuPlan files (tests/_mini_nuplan.py).

The central test writes one scene twice, as a WOMD scenario proto and as a nuPlan log with its map: the event and
opportunity builders must give the same lane change, followers, gaps, times and risk set for both. The scripts run as
subprocesses with every path moved to tmp_path.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_nuplan as mini  # noqa: E402

from womdcut import events, gaps, nuplan, store, synth  # noqa: E402
from womdcut import kinematics as km  # noqa: E402
from womdcut import laneassoc as la  # noqa: E402
from womdcut import lanechange as lc  # noqa: E402
from womdcut import lanegraph as lg  # noqa: E402
from womdcut import opportunity as op  # noqa: E402
from womdcut.proto_io import parse_scenario  # noqa: E402
from womdcut.scenario import (  # noqa: E402
    FLAG_LEN_MISMATCH,
    FLAG_SDC_GAPS,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    LANE_BIKE,
    LANE_SURFACE_STREET,
    SIDE_LEFT,
    SIDE_RIGHT,
    TYPE_VEHICLE,
    ScenarioArrays,
    wrap_angle,
)

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nuplan_structure", REPO / "qc" / "nuplan_structure.py")
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)
WIDTH = 3.6                               # m, lane width
EGO = synth.VehicleSpec(**mini.EGO, lane=1, s0=20.0, speed=13.0)
CUTTER = synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=38.0, speed=14.0, lane_change=synth.LaneChange(8.03, 4.3, 1))
SCENE = (EGO, CUTTER,
         synth.VehicleSpec(4.9, 2.0, 1.7, lane=1, s0=75.0, speed=13.5),                       # leader in the target lane
         synth.VehicleSpec(4.8, 2.0, 1.6, lane=2, s0=30.0, speed=12.0),
         synth.VehicleSpec(8.5, 2.6, 3.4, lane=0, s0=5.0, speed=13.0, valid_from=30, valid_to=120))


def make_road(length: float = 620.0, heading: float = 2.2, **kw) -> synth.Road:
    return synth.straight_road(n_lanes=3, lane_width=WIDTH, length=length, heading=heading, origin=mini.ORIGIN,
                               n_segments=1, speed_limit_mph=25.0, **kw)


@dataclasses.dataclass
class World:
    road: synth.Road
    city: nuplan.CityMap
    log: nuplan.Log
    ids: list[int]                         # object id of each vehicle of the scene

    def segment(self, k: int = 0, **kw) -> ScenarioArrays:
        return nuplan.segment(self.log, k, self.city, 3, 5, **kw)


def make_world(tmp: Path, vehicles=SCENE, road: synth.Road | None = None, cut: tuple[float, float] = (380.0, 410.0),
               spec: mini.LogSpec | None = None) -> World:
    road = make_road() if road is None else road
    spec = mini.LogSpec() if spec is None else spec
    db = mini.write_db(tmp / f"{spec.name}.db", road, vehicles, spec)
    gpkg = mini.write_gpkg(tmp / "map.gpkg", *mini.cut_road(road, *cut))
    return World(road, nuplan.read_city(gpkg, mini.CITY), nuplan.read_log(db), mini.vehicle_ids(db, vehicles))


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return make_world(tmp_path_factory.mktemp("nuplan"))


def pipeline(s: ScenarioArrays) -> tuple[list[dict], dict, list[dict]]:
    """(event rows, scene row, opportunity rows) as s20 and s22 build them."""
    rows, scene = events.scenario_events(s)
    k, g = km.smooth(s), lg.build(s.map)
    a = la.associate(s, g, k)
    changes = []
    for ev in lc.detect(s, g, k, a):
        if ev["valid"]:
            ev["lag_track"] = gaps.measure(s, g, k, a, ev, anchors=("t_x",))["lag_track"]
            changes.append(ev)
    return rows, scene, op.rows(s, g, k, a, changes, keep_other=1.0)


# ---- the same scene in both formats --------------------------------------------------------------
def test_same_scene_same_events_and_opportunities(world: World) -> None:
    proto, truth = synth.build_scenario(world.road, SCENE, T=200, sdc=0)
    ref = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    s = world.segment()
    store.validate_scenario(s)
    to_ref = {i: int(ref.object_id[n]) for n, i in enumerate(world.ids)} | {-1: -1}
    (rows, scene, opp), (want_rows, want_scene, want_opp) = pipeline(s), pipeline(ref)

    assert len(rows) == len(want_rows) == 1 and scene["n_valid"] == 1
    got, want = rows[0], want_rows[0]
    assert got["valid"] and got["side"] == "right" and not got["junction"] and got["lag_is_sdc"] and got["sdc_id"] == 0
    for key in ("object_id", "lag_id", "lead_id", "lag_id_on", "lead_id_on"):
        assert to_ref[got[key]] == want[key], key
    assert got["lag_id"] == nuplan.EGO_ID and to_ref[got["object_id"]] == truth["lane_changes"][0]["object_id"]
    close = {"t_on": 5e-3, "t_touch": 5e-3, "t_x": 5e-3, "t_full": 5e-3, "t_complete": 5e-3, "lag_gap_path_x": 5e-3,
             "lead_gap_path_x": 5e-3, "lag_gap_path_on": 5e-3, "lag_dist_box_x": 5e-3, "speed_x": 5e-3, "shift_m": 5e-3,
             "lane_width_x": 1e-3, "lane_end_ahead_m": 0.02, "speed_limit_mph": 1e-3, "cutter_length": 1e-5,
             "lag_length": 1e-5, "lag_width": 1e-5, "sdc_dist_cutter_x": 5e-3, "duration_s": 1e-6}
    for key, tol in close.items():
        assert got[key] == pytest.approx(want[key], abs=tol), key
    t = truth["lane_changes"][0]
    assert got["t_x"] == pytest.approx(t["t_cross"], abs=0.05)
    assert got["lag_gap_path_x"] == pytest.approx(t["lag_gap_cross"], abs=0.08)
    for key in ("n_vehicles", "veh_seconds", "veh_seconds_on_lane", "veh_km", "sdc_km", "sdc_mean_speed"):
        assert scene[key] == pytest.approx(want_scene[key], rel=1e-3), key

    def keyed(table: list[dict], ids: dict | None = None) -> dict:
        ids = {i: i for r in table for i in (r["cutter_id"], r["follower_id"])} if ids is None else ids
        out = {(round(r["t"], 2), ids[r["cutter_id"]], r["side"], ids[r["follower_id"]]): r for r in table}
        assert len(out) == len(table)
        return out
    a, b = keyed(opp, to_ref), keyed(want_opp)
    assert a.keys() == b.keys() and len(a) > 100
    for key, r in a.items():
        w = b[key]
        assert (r["y_on"], r["y_x"], r["follower_is_sdc"], r["cutter_is_sdc"], r["ev_lag_is_f"], r["junction"]) == \
            (w["y_on"], w["y_x"], w["follower_is_sdc"], w["cutter_is_sdc"], w["ev_lag_is_f"], w["junction"])
        for name in ("lag_gap", "lead_gap", "v_c", "v_f", "own_lead_gap", "sdc_dist", "lane_end_ahead"):
            assert r[name] == pytest.approx(w[name], abs=0.02, nan_ok=True), (key, name)
    hits = [r for r in opp if r["y_on"]]
    assert len(hits) == 1 and hits[0]["follower_is_sdc"] and hits[0]["cutter_id"] == got["object_id"]
    assert not any(r["cutter_in_ooi"] or r["follower_in_ooi"] for r in opp)             # nothing is mined


def test_jittered_frame_times_change_nothing(tmp_path: Path) -> None:
    """Lidar times with 6 ms of jitter: positions belong to the real times, so the lane change keeps its time and gap."""
    w = make_world(tmp_path, spec=mini.LogSpec(frame_jitter_us=6_000, seed=4))
    s = w.segment()
    truth = synth.build_scenario(w.road, SCENE, T=200, sdc=0)[1]["lane_changes"][0]
    assert s.flags == FLAG_TS_IRREGULAR and np.abs(np.diff(s.timestamps) - 0.1).max() > 0.004
    ev = events.scenario_events(s)[0][0]
    assert ev["t_x"] == pytest.approx(truth["t_cross"], abs=0.05)
    assert ev["lag_gap_path_x"] == pytest.approx(truth["lag_gap_cross"], abs=0.08)


# ---- states --------------------------------------------------------------------------------------
def test_states_are_the_box_centres_of_the_scene(world: World) -> None:
    s = world.segment()
    assert s.split == "nuplan_seg" and s.scenario_id == f"{mini.LOG}:0000" and s.n_steps == 200 and s.flags == 0
    assert s.current_time_index == -1 and s.sdc_track_index == 0 and s.object_id[0] == nuplan.EGO_ID
    assert s.objects_of_interest.size == s.ttp_index.size == 0
    assert sorted(s.object_id.tolist()) == sorted(world.ids) and (s.object_type == TYPE_VEHICLE).all()   # vehicles only
    assert np.allclose(s.timestamps, 0.1 * np.arange(200), atol=1e-9)
    assert (s.origin == np.floor(s.origin)).all() and np.abs(s.xyz[0, 0]).max() < 1.0            # integer metres at the ego
    for v, oid in zip(SCENE, world.ids, strict=True):
        i = int(np.flatnonzero(s.object_id == oid)[0])
        on = np.zeros(200, bool)
        on[v.valid_from:200 if v.valid_to is None else v.valid_to + 1] = True
        assert np.array_equal(s.valid[i], on)
        want = synth.vehicle_state(world.road, v, s.timestamps[on])
        assert np.abs(s.global_xy(i)[on] - np.stack([want["x"], want["y"]], -1)).max() < 2e-3
        assert np.abs(s.xyz[i, on, 2] + s.origin[2] - want["z"]).max() < (0.01 if oid else 0.02)
        assert np.abs(wrap_angle(s.heading[i, on] - want["heading"])).max() < 1e-4
        assert np.abs(s.vel[i, on] - np.stack([want["vx"], want["vy"]], -1)).max() < 0.02
        assert np.allclose(s.size[i, on], (v.length, v.width, v.height))
        assert np.isnan(s.xyz[i, ~on]).all() and np.isnan(s.heading[i, ~on]).all() and np.isnan(s.vel[i, ~on]).all()
    assert (s.fp_sdc != 0).all() and np.unique(s.fp_sdc).size == 200 and (s.fp_dims != 0).all()


def test_ego_point_is_the_box_centre_not_the_rear_axle(world: World) -> None:
    """The stored point lies 1.461 m ahead of the pose, at the lidar times: the pose 3.7 ms earlier is 5 cm behind."""
    log, s = world.log, world.segment()
    xy, h = s.global_xy(0), s.heading[0].astype(float)
    axle = np.stack([np.interp(log.frame_us[log.segments[0]], log.pose_us, log.pose[:, c]) for c in (0, 1)], -1)
    ahead = ((xy - axle) * np.stack([np.cos(h), np.sin(h)], -1)).sum(-1)
    assert np.abs(ahead - 1.461).max() < 2e-3
    assert nuplan.EGO_SIZE[0] / 2 + nuplan.REAR_AXLE_TO_CENTRE == pytest.approx(4.049)     # rear axle to front bumper


def test_heading_across_pi(tmp_path: Path) -> None:
    """The ego moves to the left while driving almost along -x: its yaw crosses +-pi between two poses."""
    swerve = dataclasses.replace(EGO, lane_change=synth.LaneChange(5.0, 4.0, 0))
    w = make_world(tmp_path, (swerve, SCENE[2]), make_road(heading=np.pi - 0.03))
    s = w.segment()
    want = synth.vehicle_state(w.road, swerve, s.timestamps)["heading"]
    h = s.heading[0].astype(np.float64)
    assert (h > 3.0).any() and (h < -3.0).any() and ((h >= -np.pi) & (h < np.pi)).all()
    assert np.abs(wrap_angle(h - want)).max() < 1e-3
    assert np.abs(s.global_xy(0) - np.stack([synth.vehicle_state(w.road, swerve, s.timestamps)[c] for c in "xy"], -1)).max() < 5e-3


def test_interpolation_between_poses_on_both_sides_of_pi(tmp_path: Path) -> None:
    """On a 100 m curve the ego's yaw is exactly pi at the frame of 5.0 s, between the poses 3.7 ms before and 6.3 ms after
    it: 3.1411 and -3.1408."""
    road = synth.curved_road(radius=100.0, arc_length=500.0, n_lanes=1, lane_width=WIDTH, heading=np.pi - 0.85,
                             origin=mini.ORIGIN, n_segments=1)
    ego = dataclasses.replace(EGO, lane=0)
    w = make_world(tmp_path, (ego, dataclasses.replace(SCENE[2], lane=0)), road)
    s = w.segment()
    want = synth.vehicle_state(road, ego, s.timestamps)
    assert abs(abs(want["heading"][50]) - np.pi) < 1e-9
    assert np.abs(wrap_angle(s.heading[0] - want["heading"])).max() < 1e-4
    assert np.abs(s.global_xy(0) - np.stack([want["x"], want["y"]], -1)).max() < 2e-3


def test_steps_without_ego_pose_are_invalid(tmp_path: Path) -> None:
    w = make_world(tmp_path, spec=mini.LogSpec(drop_poses_s=(5.0, 5.6)))
    s = w.segment()
    assert np.flatnonzero(~s.valid[0]).tolist() == list(range(50, 57)) and s.flags == FLAG_SDC_GAPS
    assert np.isnan(s.xyz[0, 50:57]).all() and np.isfinite(s.xyz[0, 57:]).all() and (s.fp_sdc[50:57] == 0).all()


def test_two_boxes_of_a_track_in_one_frame_are_refused(tmp_path: Path) -> None:
    db = mini.write_db(tmp_path / f"{mini.LOG}.db", make_road(), SCENE)
    con = sqlite3.connect(db)
    con.execute("INSERT INTO lidar_box SELECT X'FFFF', b.lidar_pc_token, b.track_token, b.x, b.y, b.z, b.width, b.length, "
                "b.height, b.vx, b.vy, b.vz, b.yaw, b.confidence FROM lidar_box b JOIN lidar_pc p ON p.token = b.lidar_pc_token "
                "JOIN track t ON t.token = b.track_token WHERE t.length = 4.6 ORDER BY p.timestamp LIMIT 1")
    con.commit()
    con.close()
    with pytest.raises(nuplan.NuPlanError, match="two boxes"):
        nuplan.read_log(db)


def test_structure_check_finds_the_point_that_does_not_slip(tmp_path: Path) -> None:
    """On a curve the synthetic ego drives without side slip at its stored point. Moved 1.461 m ahead along the heading, as a
    box centre lies ahead of the rear axle, the no-slip point is found that far behind it."""
    road = synth.curved_road(radius=100.0, arc_length=500.0, n_lanes=1, lane_width=WIDTH, origin=mini.ORIGIN, n_segments=1)
    w = make_world(tmp_path, (dataclasses.replace(EGO, lane=0), dataclasses.replace(SCENE[2], lane=0)), road)
    m5 = {"city": w.city, "m5_map": lambda s: nuplan.segment_map(w.city, s.global_xy(0), s.origin, connector_neighbours=True)}
    s = w.segment()
    at_point = qc.summary(iter([qc.probe(s, **m5)]))
    xyz, h = s.xyz.copy(), s.heading[0]
    xyz[0, :, :2] += 1.461 * np.stack([np.cos(h), np.sin(h)], -1)
    ahead = qc.summary(iter([qc.probe(dataclasses.replace(s, xyz=xyz), **m5)]))
    assert at_point["ego_reference"]["offset_of_no_slip_point_m"] == pytest.approx(0.0, abs=0.02)
    assert ahead["ego_reference"]["offset_of_no_slip_point_m"] == pytest.approx(-1.461, abs=0.02)
    assert ahead["ego_reference"]["p8_m"]["ego"] == pytest.approx(1.461, abs=0.02)
    assert ahead["lanes"]["share_of_vehicle_time_on_a_lane"] == 1.0 and ahead["overlaps"]["steps"] == 0
    # the connector turns by 17 degrees: under M5 an ordinary lane; m5_on_womd is for WOMD's maps
    assert at_point["junction_lanes"] == {"straight": {"lanes": 1, "length_share": 1.0, "share_with_neighbour": 0.0,
                                                       "share_with_parallel_neighbour": 0.0, "share_of_length_beside_one": 0.0}}
    assert "m5_on_womd" not in at_point and at_point["lane_changes"] == {}


def test_structure_check_counts_lane_changes_by_lane_and_speed(tmp_path: Path) -> None:
    """Three changes between connectors that turn by 62 degrees and one between lanes; the kilometres are those driven."""
    road = synth.curved_road(radius=250.0, arc_length=620.0, n_lanes=3, lane_width=WIDTH, origin=mini.ORIGIN, n_segments=1)
    w = make_world(tmp_path, road=road, cut=(60.0, 330.0))
    s = w.segment()
    a, b = (int(w.city.feat_id[k]) for k in (w.city.nb_lane[w.city.nb_connector][0], w.city.nb_other[w.city.nb_connector][0]))
    lane, other = (int(w.city.feat_id[k]) for k in (w.city.nb_lane[~w.city.nb_connector][0], w.city.nb_other[~w.city.nb_connector][0]))
    changes = [(a, b, 14.0), (b, a, 10.0), (a, b, 14.0), (lane, other, 14.0)]
    got = qc.summary(iter([qc.probe(s, w.city, lambda s: nuplan.segment_map(w.city, s.global_xy(0), s.origin, connector_neighbours=True),
                                    changes)]))["lane_changes"]
    assert (got["valid"], got["share_marked"], got["share_common_end"]) == (4, 0.75, 0.0)
    driven = sum(np.hypot(*np.diff(x[ok, :2], axis=0).T).sum() for x, ok in zip(s.xyz, s.valid, strict=True)) / 1e3
    assert got["by_speed_mps"].keys() == {"10-15"} and got["by_speed_mps"]["10-15"]["vehicle_km"] == pytest.approx(driven, rel=0.02)
    assert got["by_speed_mps"]["10-15"]["per_km"] == pytest.approx(4 / driven, rel=0.02)
    slow, fast = ({"by_speed_mps": {"0-5": {"vehicle_km": x, "per_km": 3.0}, "5-10": {"vehicle_km": 4.0 - x, "per_km": 1.0}}} for x in (3.0, 1.0))
    assert (qc.at_rates_of(slow, slow), qc.at_rates_of(slow, fast)) == (2.5, 1.5)


def test_changes_there_and_back() -> None:
    """Vehicle 1 goes left and 6 s later right again; vehicle 2 twice to the left; vehicle 3 back after 11 s; vehicle 4 back and
    there again; the last change of segment 8 and the first one of segment 9 belong to different vehicles with one id."""
    rows = [(8, 1, 2.0, "left"), (8, 1, 8.0, "right"), (8, 2, 2.0, "left"), (8, 2, 5.0, "left"), (8, 3, 2.0, "left"),
            (8, 3, 13.0, "right"), (8, 4, 1.0, "right"), (8, 4, 4.0, "left"), (8, 4, 9.0, "right"), (8, 5, 2.0, "left"), (9, 5, 3.0, "right")]
    ev = pd.DataFrame(rows, columns=["uid", "object_id", "t_x", "side"], index=range(100, 111))
    want = [True, True, False, False, False, False, True, True, True, False, False]
    assert qc.there_and_back(ev).tolist() == want and qc.there_and_back(ev[::-1]).tolist() == want[::-1]


def test_structure_check_of_a_womd_segment() -> None:
    """A curved road with two cuts: the middle lanes are pairs of the kind rule M5 joins, and WOMD's format lists them."""
    road = synth.curved_road(radius=100.0, arc_length=500.0, n_lanes=2, lane_width=WIDTH, origin=mini.ORIGIN, n_segments=3)
    vehicles = dataclasses.replace(EGO, lane=0), dataclasses.replace(SCENE[2], lane=1)
    proto, _ = synth.build_scenario(road, vehicles, T=200, sdc=0)
    s = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    got = qc.summary(iter([qc.probe(s)]))
    assert got["m5_on_womd"]["marked"] == {} and got["lane_changes"] == {} and got["junction_lanes"] == {}
    pairs = got["m5_on_womd"]["pairs"]
    assert pairs.keys() == {"turning"} and pairs["turning"]["pairs"] == 2 and pairs["turning"]["share_listed"] == 1.0
    assert pairs["turning"]["share_of_points_close"] == pairs["turning"]["share_of_points_listed"] == 1.0


# ---- time grid -----------------------------------------------------------------------------------
def times(n: int, period_us: float = 50_000.0, jitter_us: int = 0, drop: tuple = ()) -> np.ndarray:
    j = np.random.default_rng(1).integers(-jitter_us, jitter_us + 1, n)
    return np.delete(mini.T0_US + np.round(period_us * np.arange(n)).astype(np.int64) + j, list(drop))


@pytest.mark.parametrize(("n", "want"), [(0, 0), (1, 0), (398, 0), (399, 1), (798, 1), (799, 2), (1260, 3)])
def test_full_segments_only(n: int, want: int) -> None:
    segs, stretch = nuplan.cut_segments(times(n))
    assert len(segs) == want and stretch == [0] * want
    for k, s in enumerate(segs):
        assert np.array_equal(s, 400 * k + 2 * np.arange(200))              # every second frame, no frame twice


def test_drift_and_jitter_do_not_shift_the_grid() -> None:
    t = times(9000, period_us=50_050.0, jitter_us=7_000)                    # 0.1% slow clock: 0.45 s over the log
    segs, _ = nuplan.cut_segments(t)
    assert len(segs) == 22 and all(np.array_equal(np.diff(s), np.full(199, 2)) for s in segs)


def test_missing_frames_leave_steps_out_and_gaps_end_a_stretch() -> None:
    segs, stretch = nuplan.cut_segments(t := times(1300, drop=(100, 101, 555)))   # 100 = step 50; 101 and 555 are not steps
    assert [s.size for s in segs] == [199, 200, 200] and stretch == [0, 0, 0]
    d = np.diff(t[segs[0]])
    assert d[49] == 200_000 and (np.delete(d, 49) == 100_000).all()
    segs, stretch = nuplan.cut_segments(t := times(1300, drop=tuple(range(500, 505))))      # 0.3 s without frames
    assert stretch == [0, 1] and [t[s[0]] - mini.T0_US for s in segs] == [0, 505 * 50_000]
    assert all((np.diff(t[s]) == 100_000).all() for s in segs)
    segs, _ = nuplan.cut_segments(t := times(1300, drop=(400,)))                  # the first frame of the second segment
    assert t[segs[1][0]] - mini.T0_US == 401 * 50_000 and segs[1][0] > segs[0][-1]


def test_another_native_rate_is_refused() -> None:
    with pytest.raises(nuplan.NuPlanError, match="frame step"):
        nuplan.cut_segments(times(900, period_us=100_000.0))
    with pytest.raises(nuplan.NuPlanError, match="increase"):
        nuplan.cut_segments(times(900)[::-1])


def test_segments_of_one_log(tmp_path: Path) -> None:
    """A log of 61 s: three segments without a common frame, one missing frame, object ids kept."""
    slow = tuple(dataclasses.replace(v, speed=4.0 + 0.3 * i, lane_change=None, valid_from=0, valid_to=None)
                 for i, v in enumerate(SCENE))
    w = make_world(tmp_path, slow, spec=mini.LogSpec(duration_s=61.0, drop_frames=(500,)))
    segs = [w.segment(k) for k in range(w.log.n_segments)]
    assert [s.n_steps for s in segs] == [200, 199, 200] and [s.flags for s in segs] == [
        0, FLAG_TS_DROPPED | FLAG_TS_IRREGULAR, 0]
    assert not any(s.flags & FLAG_LEN_MISMATCH for s in segs)
    links = [nuplan.link_row(w.log, k, "mini", 3, 5) for k in range(3)]
    assert [r["start_us"] - mini.T0_US for r in links] == [0, 20_000_000, 40_000_000]
    assert [r["segment"] for r in links] == [0, 1, 2] and {r["city"] for r in links} == {"las_vegas"}
    assert {(r["log"], r["drive"], r["archive"]) for r in links} == {(mini.LOG, "2021.06.14.18.33.41_veh-35", "mini")}
    assert [r["uid"] for r in links] == [s.uid for s in segs] and links[1]["n_steps"] == 199
    for s in segs:                                                          # the same vehicle, the same id, the same path
        t = s.timestamps + (links[segs.index(s)]["start_us"] - mini.T0_US) / 1e6
        for v, oid in zip(slow, w.ids, strict=True):
            i = int(np.flatnonzero(s.object_id == oid)[0])
            want = synth.vehicle_state(w.road, v, t)
            assert np.abs(s.global_xy(i) - np.stack([want["x"], want["y"]], -1)).max() < 2e-3
    tokens = {r["object_id"]: r for r in nuplan.track_rows(w.log, "mini")}
    assert sorted(tokens) == sorted(w.ids[1:]) and all(len(r["track_token"]) == 16 for r in tokens.values())
    assert [tokens[i]["length"] for i in w.ids[1:]] == [v.length for v in slow[1:]]
    assert nuplan.time_summary(w.log)["steps_missing"] == 1 and nuplan.time_summary(w.log)["segments"] == 3


# ---- map -----------------------------------------------------------------------------------------
def test_city_map_geometry_links_and_neighbours(world: World) -> None:
    c, road = world.city, world.road
    assert c.epsg == mini.EPSG and c.feat_id.tolist() == [690, 700, 710, 790, 800, 810, 490, 500, 510]
    assert c.connector.tolist() == [False] * 6 + [True] * 3 and not c.bike.any()
    assert np.allclose(c.speed_limit_mps[:6], 11.176) and np.isnan(c.speed_limit_mps[6:]).all()
    lane_of = {690: 2, 700: 1, 710: 0, 790: 2, 800: 1, 810: 0, 490: 2, 500: 1, 510: 0}
    for i, fid in enumerate(c.feat_id.tolist()):
        p = c.polyline(i)
        s, d = road.project(lane_of[fid], p[:, 0], p[:, 1])
        s0, s1 = (0.0, 380.0) if 690 <= fid <= 710 else (410.0, 620.0) if fid >= 790 else (380.0, 410.0)
        assert np.abs(d).max() < 1e-3 and s[0] == pytest.approx(s0, abs=1e-3) and s[-1] == pytest.approx(s1, abs=1e-3)
        assert np.allclose(np.diff(s), 0.5, atol=1e-3)                       # 0.5 m apart, in the direction of travel
    ids = c.feat_id
    links = set(zip(ids[c.link_from].tolist(), ids[c.link_to].tolist(), strict=True))
    assert links == {(710, 510), (510, 810), (700, 500), (500, 800), (690, 490), (490, 790)}
    lanes = ~c.nb_connector
    rows = set(zip(ids[c.nb_lane[lanes]].tolist(), c.nb_side[lanes].tolist(), ids[c.nb_other[lanes]].tolist(), strict=True))
    assert rows == {(710, SIDE_RIGHT, 700), (700, SIDE_LEFT, 710), (700, SIDE_RIGHT, 690), (690, SIDE_LEFT, 700),
                    (810, SIDE_RIGHT, 800), (800, SIDE_LEFT, 810), (800, SIDE_RIGHT, 790), (790, SIDE_LEFT, 800)}
    conn = set(zip(ids[c.nb_lane[~lanes]].tolist(), c.nb_side[~lanes].tolist(), ids[c.nb_other[~lanes]].tolist(), strict=True))
    assert conn == {(510, SIDE_RIGHT, 500), (500, SIDE_LEFT, 510), (500, SIDE_RIGHT, 490), (490, SIDE_LEFT, 500)}
    for k in range(c.nb_lane.size):                                         # the side against the geometry
        mid = c.polyline(int(c.nb_other[k])).mean(axis=0)
        _, d = road.project(lane_of[int(ids[c.nb_lane[k]])], *mid)
        assert d == pytest.approx(WIDTH if c.nb_side[k] == SIDE_LEFT else -WIDTH, abs=1e-3)
        assert (c.nb_self_start[k], c.nb_self_end[k]) == (0, c.n_pts[c.nb_lane[k]] - 1)
        assert (c.nb_other_start[k], c.nb_other_end[k]) == (0, c.n_pts[c.nb_other[k]] - 1)


def two_lanes(right: tuple[float, float], curve: bool = False, swap: bool = False) -> list[mini.LaneSpec]:
    """Two lanes of a group: the left one from s = 0 to 200 m, the right one over `right` (m along the left lane)."""
    ref = synth.Curve.build(mini.ORIGIN[0], mini.ORIGIN[1], 0.4, 0.0, [(300.0, 1 / 120.0 if curve else 0.0)])
    side = ref.offset(-WIDTH)
    a, b = (float(ref.station_on_offset(s, -WIDTH)) for s in right)
    return [mini.LaneSpec(20, 7, 2 if swap else 1, mini.line(ref, 0.0, 200.0)),
            mini.LaneSpec(10, 7, 1 if swap else 2, mini.line(side, a, b))]


@pytest.mark.parametrize("curve", [False, True])
def test_neighbour_ranges_are_the_shared_stretch(tmp_path: Path, curve: bool) -> None:
    """The right lane covers 12.0 m to 190.2 m of the left one: the ranges end there on both polylines."""
    c = nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", two_lanes((12.0, 190.2), curve), []), mini.CITY)
    left, right = (int(np.flatnonzero(c.feat_id == f)[0]) for f in (20, 10))
    row = {int(c.nb_lane[k]): k for k in range(c.nb_lane.size)}
    a, b = row[left], row[right]
    assert (c.nb_side[a], c.nb_side[b]) == (SIDE_RIGHT, SIDE_LEFT)
    assert (c.nb_self_start[a], c.nb_self_end[a]) == (24, 380) == (c.nb_other_start[b], c.nb_other_end[b])
    last = c.n_pts[right] - 1
    assert (c.nb_self_start[b], c.nb_self_end[b]) == (0, last) == (c.nb_other_start[a], c.nb_other_end[a])
    p, q = c.polyline(left), c.polyline(right)
    for i, j in ((24, 0), (380, last)):                                     # the ends of the ranges are abreast
        assert np.hypot(*(p[i] - q[j])) == pytest.approx(WIDTH, abs=0.03)


def test_lanes_without_a_shared_stretch_are_not_neighbours(tmp_path: Path) -> None:
    c = nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", two_lanes((210.0, 260.0)), []), mini.CITY)
    assert c.nb_lane.size == 0


def test_only_adjacent_lanes_of_one_group_are_neighbours(tmp_path: Path) -> None:
    lanes = two_lanes((0.0, 200.0))
    for other in (dataclasses.replace(lanes[1], index=3), dataclasses.replace(lanes[1], group=8)):
        c = nuplan.read_city(mini.write_gpkg(tmp_path / f"{other.index}{other.group}.gpkg", [lanes[0], other], []), mini.CITY)
        assert c.nb_lane.size == 0


def two_connectors(tmp: Path, gap: Callable, shape: tuple = ((60.0, 0.0),)) -> nuplan.CityMap:
    """Two lanes, two connectors, two lanes: the left connector (fid 60) consists of pieces (length, curvature), the right
    one (50) runs gap(s) metres beside the point s of it. Connector 55 fans out: from the left lane to the right one."""
    length = sum(n for n, _ in shape)
    ref = synth.Curve.build(*mini.ORIGIN[:2], 0.4, 0.0, [(20.0, 0.0), *shape, (20.0, 0.0)])

    def path(s0: float, s1: float, share: Callable) -> np.ndarray:
        s = np.append(np.arange(s0, s1 - 1e-9, 0.25), s1)
        u = np.clip(s - 20.0, 0.0, length)
        return np.stack(ref.eval(s, -share(u / length) * gap(u))[:2], axis=-1)
    before, inside, after = (0.0, 20.0), (20.0, 20.0 + length), (20.0 + length, 40.0 + length)
    left, right, across = np.zeros_like, np.ones_like, np.asarray
    lanes = [mini.LaneSpec(20, 7, 1, path(*before, left)), mini.LaneSpec(10, 7, 2, path(*before, right)),
             mini.LaneSpec(40, 8, 1, path(*after, left)), mini.LaneSpec(30, 8, 2, path(*after, right))]
    conns = [mini.ConnectorSpec(60, 20, 40, 9, path(*inside, left)), mini.ConnectorSpec(50, 10, 30, 9, path(*inside, right)),
             mini.ConnectorSpec(55, 20, 30, 9, path(*inside, across))]
    return nuplan.read_city(mini.write_gpkg(tmp / "m.gpkg", lanes, conns), mini.CITY)


def bulge(*s: float) -> Callable:
    """Lateral gap that grows from 3.6 m to 6 m between s[0] and s[1] and shrinks back between s[2] and s[3]."""
    return lambda u: np.interp(u, s, (3.6, 6.0, 6.0, 3.6))


@pytest.mark.parametrize("shape", [((60.0, 0.0),), ((60.0, 1 / 60.0),), ((60.0, -1 / 60.0),)], ids=["straight", "left", "right"])
def test_connectors_are_neighbours_where_they_are_close(tmp_path: Path, shape: tuple) -> None:
    """Closer than 4.25 m up to about 8 m and from about 32 m on: the rows take the longer stretch, the same on both sides."""
    c = two_connectors(tmp_path, bulge(5.0, 15.0, 25.0, 35.0), shape)
    line = {fid: c.polyline(i) for i, fid in enumerate(c.feat_id.tolist())}
    row = {int(c.feat_id[c.nb_lane[k]]): k for k in np.flatnonzero(c.nb_connector)}
    assert row.keys() == {50, 60} and c.nb_connector.sum() == 2                 # none for the connector that fans out
    for own, other, side in ((60, 50, SIDE_RIGHT), (50, 60, SIDE_LEFT)):
        k, back = row[own], row[other]
        first, last = int(c.nb_self_start[k]), int(c.nb_self_end[k])
        d = shapely.distance(shapely.points(line[own]), shapely.LineString(line[other]))
        assert c.nb_side[k] == side and c.feat_id[c.nb_other[k]] == other and last == line[own].shape[0] - 1
        assert (d[first:] < 4.25).all() and d[first - 1] >= 4.25 and (d[:10] < 4.25).all()
        assert (first, last) == (c.nb_other_start[back], c.nb_other_end[back])
    start = [line[f][int(c.nb_self_start[row[f]])] for f in (60, 50)]
    assert np.hypot(*(start[0] - start[1])) == pytest.approx(4.25, abs=0.35)     # abreast
    assert int(c.nb_self_start[row[60]]) == pytest.approx(64, abs=3)


def test_connectors_that_are_never_close_are_not_neighbours(tmp_path: Path) -> None:
    """The lanes before and after them stay neighbours: there the map says so."""
    c = two_connectors(tmp_path, lambda u: np.full_like(u, 4.5))
    assert not c.nb_connector.any() and sorted(c.feat_id[c.nb_lane].tolist()) == [10, 20, 30, 40]


def test_connectors_close_on_two_stretches_are_refused(tmp_path: Path) -> None:
    """A tight left turn, then 19 m straight: the longer stretch is the straight one on the inside, the turn on the outside."""
    turn = 5.0 * np.pi
    with pytest.raises(nuplan.NuPlanError, match="two stretches"):
        two_connectors(tmp_path, bulge(turn, turn + 5.0, turn + 15.0, turn + 20.0), ((turn, 0.1), (39.0, 0.0)))


@pytest.mark.parametrize(("degrees", "turns"), [(0.0, False), (25.0, False), (-25.0, False), (35.0, True), (-90.0, True), (175.0, True)])
def test_with_m5_only_connectors_that_turn_are_junction_lanes(tmp_path: Path, degrees: float, turns: bool) -> None:
    """The turn type in the map (straight for all of these) does not count."""
    c = two_connectors(tmp_path, lambda u: np.full_like(u, 3.6), ((60.0, np.radians(degrees) / 60.0),))
    where = np.array([mini.ORIGIN[:2]]), np.array(mini.ORIGIN), 1000.0
    junction = {m5: nuplan.segment_map(c, *where, connector_neighbours=m5).interpolating.tolist() for m5 in (False, True)}
    assert junction[False] == [False] * 4 + [True] * 3 and junction[True] == [False] * 4 + [turns] * 3


def test_structure_check_of_the_lanes_inside_junctions(tmp_path: Path) -> None:
    """The connectors 60 and 50 are listed as neighbours on the longer of their two close stretches; 55 shares an end with each.
    Rule M5 finds the pair again from the links and the neighbours of the lanes alone."""
    c = two_connectors(tmp_path, bulge(5.0, 15.0, 25.0, 35.0))
    m5, plain = (lg.build(nuplan.segment_map(c, np.array([mini.ORIGIN[:2]]), np.array(mini.ORIGIN), 1000.0, x))
                 for x in (True, False))
    left, across, right = (m5.lane_index(f) for f in (60, 55, 50))
    assert qc.common_end(m5, left, across) and qc.common_end(m5, across, right) and not qc.common_end(m5, left, right)
    got = qc.junction_lanes(m5, np.isin(m5.lane_id, (50, 55, 60)))
    assert (got["jl_straight_lanes"], got["jl_straight_with_neighbour"], got["jl_straight_with_parallel_neighbour"]) == (3, 2, 2)
    assert got["jl_straight_m_beside"] == pytest.approx(2 * 28.0, abs=2.0) and got["jl_turning_lanes"] == 0
    rule = qc.m5_on_womd(m5, m5.lane_id == 55)
    assert rule["m5_straight_pairs"] == rule["m5_straight_pairs_listed"] == 2 and "m5_turning_pairs" not in rule
    assert rule["m5_straight_close"] - rule["m5_straight_listed"] == 33        # points of the first 8 m
    assert rule["m5_straight_points"] - rule["m5_straight_agree"] == rule["m5_straight_close"] - rule["m5_straight_listed"]
    assert (rule["mark_0_lanes"], rule["mark_0_marked"]) == (1, 0)
    without = qc.m5_on_womd(plain, plain.lane_id == 55)
    assert without["m5_straight_pairs"] == 2 and without["m5_straight_pairs_listed"] == 0 and without["mark_0_marked"] == 1


def test_structure_check_finds_the_lanes_that_others_cross(tmp_path: Path) -> None:
    """Lane 1 is crossed by lane 2 at a right angle and by lane 3 at 20 degrees; its successor 5 and the fan 4-6 do not count."""
    def straight(x0: float, y0: float, degrees: float, length: float) -> np.ndarray:
        ref = synth.Curve.build(mini.ORIGIN[0] + x0, mini.ORIGIN[1] + y0, np.radians(degrees), 0.0, [(length, 0.0)])
        return mini.line(ref, 0.0, length)
    specs = {1: (0.0, 0.0, 0.0, 100.0), 2: (70.0, -20.0, 90.0, 40.0), 3: (10.0, -6.0, 20.0, 35.0), 5: (110.0, 0.0, 0.0, 30.0),
             7: (110.0, 10.0, 90.0, 30.0)}
    lanes = [mini.LaneSpec(fid, 100 + fid, 1, straight(*v)) for fid, v in specs.items()]
    conns = [mini.ConnectorSpec(4, 1, 5, 200, straight(100.0, 0.0, 0.0, 10.0)),
             mini.ConnectorSpec(6, 1, 7, 201, mini.line(synth.Curve.build(mini.ORIGIN[0] + 100.0, mini.ORIGIN[1], 0.0, 0.0,
                                                                          [(5.0 * np.pi, 0.1)]), 0.0, 5.0 * np.pi))]
    city = nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", lanes, conns), mini.CITY)
    g = lg.build(nuplan.segment_map(city, np.array([mini.ORIGIN[:2]]), np.array(mini.ORIGIN), 1000.0))
    assert sorted(g.lane_id[qc.crossed(g)].tolist()) == [1, 2]


def test_a_map_that_breaks_the_assumptions_is_refused(tmp_path: Path) -> None:
    with pytest.raises(nuplan.NuPlanError, match="left-to-right"):
        nuplan.read_city(mini.write_gpkg(tmp_path / "a.gpkg", two_lanes((0.0, 200.0), swap=True), []), mini.CITY)
    lanes, conns = mini.cut_road(make_road(), 380.0, 410.0)
    backwards = [dataclasses.replace(c, exit_lane=c.entry_lane, entry_lane=c.exit_lane) for c in conns]
    with pytest.raises(nuplan.NuPlanError, match="m between the end of"):
        nuplan.read_city(mini.write_gpkg(tmp_path / "b.gpkg", lanes, backwards), mini.CITY)
    gpkg = mini.write_gpkg(tmp_path / "c.gpkg", lanes, conns)
    con = sqlite3.connect(gpkg)
    con.execute("DELETE FROM baseline_paths WHERE lane_connector_fid = 500")
    con.commit()
    con.close()
    with pytest.raises(nuplan.NuPlanError, match="no baseline path"):
        nuplan.read_city(gpkg, mini.CITY)


def test_segment_map(world: World) -> None:
    s = world.segment()
    m, g = s.map, lg.build(s.map)
    assert m.feat_id.tolist() == world.city.feat_id.tolist() and (m.subtype == LANE_SURFACE_STREET).all()
    assert m.interpolating.tolist() == [False] * 6 + [True] * 3 and np.isnan(m.points[:, 2]).all()
    assert np.allclose(m.speed_limit_mph[:6], 25.0, atol=1e-3) and np.isnan(m.speed_limit_mph[6:]).all()
    assert np.abs(m.points[:, :2] + s.origin[:2] - world.city.xy).max() < 1e-4
    chain = [g.lane_index(f) for f in (710, 510, 810)]
    assert g.succ[chain[0]].tolist() == [chain[1]] and g.succ[chain[1]].tolist() == [chain[2]] and not g.succ[chain[2]].size
    assert g.pred[chain[2]].tolist() == [chain[1]] and g.pred[chain[1]].tolist() == [chain[0]] and not g.pred[chain[0]].size
    assert lg.side_of(g, g.lane_index(710), g.lane_index(700)) == SIDE_RIGHT
    assert lg.side_of(g, g.lane_index(700), g.lane_index(710)) == SIDE_LEFT
    assert lg.side_of(g, g.lane_index(710), g.lane_index(690)) is None
    assert g.neighbours(g.lane_index(510)).size == 0                        # connectors have no neighbours by default (M5)
    with_conn = lg.build(world.segment(connector_neighbours=True).map)
    assert lg.side_of(with_conn, with_conn.lane_index(510), with_conn.lane_index(500)) == SIDE_RIGHT
    assert with_conn.nb_lane.size == g.nb_lane.size + 4 and not with_conn.interpolating.any()       # they run straight
    store.validate_scenario(world.segment(connector_neighbours=True))


def test_map_margin_leaves_no_dangling_reference(world: World) -> None:
    """The ego drives from 20 m to 279 m; the connectors start at 380 m."""
    near = world.segment(margin=95.0).map
    assert near.feat_id.tolist() == [690, 700, 710] and near.exit_ids.size == near.entry_ids.size == 0
    some = world.segment(margin=110.0).map
    assert some.feat_id.tolist() == [690, 700, 710, 490, 500, 510] and set(some.exit_ids.tolist()) == {490, 500, 510}
    for m in (near, some):
        assert np.isin(np.concatenate([m.nb_feat_id, m.entry_ids, m.exit_ids]), m.feat_id).all() and m.nb_lane.size == 4
        assert m.nb_lane.max() < m.n_features and m.points.shape[0] == m.n_pts.sum()


def test_bike_lanes_leave_the_lane_graph(tmp_path: Path) -> None:
    lanes, conns = mini.cut_road(make_road(), 380.0, 410.0)
    lanes = [dataclasses.replace(ln, lane_type=1 if ln.index == 3 else 0) for ln in lanes]
    conns[0] = dataclasses.replace(conns[0], turn=2, stop_lines="77,78")
    city = nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", lanes, conns), mini.CITY)
    assert city.turn.tolist() == [-1] * 6 + [0, 0, 2] and np.flatnonzero(city.signal).tolist() == [8]
    m = nuplan.segment_map(city, np.array([mini.ORIGIN[:2]]), np.zeros(3), 1000.0)
    assert m.feat_id[m.subtype == LANE_BIKE].tolist() == [690, 790, 490]          # both lanes and the connector between them
    g = lg.build(m)
    assert g.lane_index(690) == -1 and g.lane_index(700) >= 0
    assert [int(g.lane_id[g.nb_other[k]]) for k in g.neighbours(g.lane_index(700))] == [710]


@pytest.mark.parametrize("turning", [False, True])
def test_a_lane_change_on_connectors_needs_rule_m5(tmp_path: Path, turning: bool) -> None:
    """The cutter crosses from connector to connector (lanes end at 60 m, connectors at 330 m): invisible without neighbour
    rows between connectors, a lane change with them, inside a junction only where the connectors turn (by 52 degrees)."""
    road = synth.curved_road(radius=300.0, arc_length=620.0, n_lanes=3, lane_width=WIDTH, origin=mini.ORIGIN, n_segments=1)
    w = make_world(tmp_path, road=road if turning else None, cut=(60.0, 330.0))
    rows, scene, opp = pipeline(w.segment())
    assert scene["n_valid"] == 0 and not any(r["y_on"] for r in opp)
    rows, scene, opp = pipeline(w.segment(connector_neighbours=True))
    assert scene["n_valid"] == 1 and rows[0]["valid"] and rows[0]["lag_is_sdc"] and rows[0]["side"] == "right"
    assert rows[0]["junction"] == turning and [r["junction"] for r in opp if r["y_on"]] == [turning]


def test_city_file_round_trip(world: World, tmp_path: Path) -> None:
    path = tmp_path / "maps" / "c.npz"
    nuplan.save_city(world.city, path)
    got = nuplan.load_city(path)
    for f in dataclasses.fields(nuplan.CityMap):
        a, b = getattr(world.city, f.name), getattr(got, f.name)
        assert np.array_equal(a, b, equal_nan=f.name == "speed_limit_mps") if isinstance(a, np.ndarray) else a == b, f.name
        assert not isinstance(a, np.ndarray) or a.dtype == b.dtype
    assert [p.name for p in path.parent.iterdir()] == ["c.npz"]
    for other in ({"name": "sg-one-north"}, {"epsg": 32648}):
        with pytest.raises(ValueError, match="belongs to the map"):
            nuplan.segment(world.log, 0, dataclasses.replace(world.city, **other), 0, 0)


# ---- scenario keys -------------------------------------------------------------------------------
def test_scenario_keys() -> None:
    names = [f"2021.06.14.18.33.41_veh-35_{k:05d}_{k + 99:05d}" for k in range(20)]
    slots = nuplan.log_slots("val", reversed(names))                        # the order of the listing does not matter
    assert slots[names[0]] == (100, 0) and slots[names[7]] == (100, 7) and slots[names[8]] == (101, 0)
    uid = nuplan.segment_uid(*slots[names[19]], 1234)
    assert store.split_uid(uid)[:2] == ("nuplan_seg", 102) and nuplan.split_segment_uid(uid) == (102, 3, 1234)
    sizes = {"mini": 64, "val": 1381, "test": 1349, "train_boston": 1647}     # logs of the v1.1 archives
    used: set[int] = set()
    for archive, n in sizes.items():
        p = {part for part, _ in nuplan.log_slots(archive, map(str, range(n))).values()}
        assert not used & p and max(p) < 1024
        used |= p
    for bad in (lambda: nuplan.log_slots("train_x", names), lambda: nuplan.log_slots("mini", ["a", "a"]),
                lambda: nuplan.log_slots("mini", map(str, range(801))), lambda: nuplan.segment_uid(0, 8, 0),
                lambda: nuplan.segment_uid(0, 0, 2048), lambda: nuplan.split_segment_uid(1 << 24)):
        with pytest.raises(ValueError):
            bad()


# ---- the ingest script ---------------------------------------------------------------------------
N_LOGS = 9                                 # one more than a part holds


def log_name(k: int) -> str:
    return f"2021.06.14.18.33.41_veh-35_{1000 + 30 * k:05d}_{1020 + 30 * k:05d}"


@pytest.fixture(scope="module")
def archives(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """nuplan-maps zip and a `mini` zip of 9 logs of 20 s; the cut-in of the scene happens in logs 0 and 8."""
    tmp = tmp_path_factory.mktemp("archives")
    road = make_road()
    gpkg = mini.write_gpkg(tmp / "map.gpkg", *mini.cut_road(road, 380.0, 410.0))
    with zipfile.ZipFile(tmp / "maps.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(gpkg, f"nuplan-maps-v1.0/{mini.CITY}/9.15.1915/map.gpkg")
        z.writestr("LICENSE", "terms")
    with zipfile.ZipFile(tmp / "mini.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in reversed(range(N_LOGS)):
            scene = SCENE[:3] if k in (0, 8) else (SCENE[0], SCENE[2])
            db = mini.write_db(tmp / "db" / f"{log_name(k)}.db", road, scene, mini.LogSpec(name=log_name(k), seed=k))
            z.write(db, f"data/cache/mini/{db.name}")
        z.writestr("LICENSE", "terms")
    return {"maps": tmp / "maps.zip", "mini": tmp / "mini.zip", "db": tmp / "db"}


@pytest.fixture
def run(archives: dict[str, Path], tmp_path: Path) -> Callable[..., subprocess.CompletedProcess]:
    env = {**os.environ, "WOMD_STORE_ROOT": str(tmp_path / "out" / "store"), "WOMD_FAST_ROOT": str(tmp_path / "fast"),
           "PYTHONPATH": os.pathsep.join([str(REPO), *(p for p in sys.path if p)])}

    def call(script: str, *args: str) -> subprocess.CompletedProcess:
        if script.startswith("s60"):
            args = ("--archive", "mini", "--maps", str(archives["maps"]), "--root", str(tmp_path / "out"),
                    "--tmp", str(tmp_path / "tmp"), *(() if "--source" in args else ("--source", str(archives["mini"]))), *args)
        return subprocess.run([sys.executable, str(REPO / "scripts" / script), *args], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=300)
    return call


def files(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_ingest_then_events_and_opportunities(run: Callable, tmp_path: Path) -> None:
    out = run("s60_nuplan_ingest.py")
    assert out.returncode == 0, out.stdout + out.stderr
    root = tmp_path / "out"
    index = store.read_index("nuplan_seg", root / "store").to_pandas()
    links = pq.read_table(root / "links" / "nuplan_seg.parquet").to_pandas()
    assert index["uid"].tolist() == links["uid"].tolist() == [nuplan.segment_uid(k // 8, k % 8, 0) for k in range(N_LOGS)]
    assert links["log"].tolist() == [log_name(k) for k in range(N_LOGS)] and index["part"].tolist() == [0] * 8 + [1]
    assert index["n_vehicles"].tolist() == [3] + [2] * 7 + [3] and (index["flags"] == 0).all()
    assert index["sdc_mean_speed"].to_numpy() == pytest.approx(13.0, abs=0.01)
    assert not list((tmp_path / "tmp").rglob("*.*"))                         # the extracted databases are gone
    s = store.load_scenario(int(index["uid"][8]), root / "store")
    assert s.scenario_id == f"{log_name(8)}:0000" and s.map is not None and s.map.n_features == 9
    log = json.loads((root / "logs" / "part-000.json").read_text())
    assert [d["log"] for d in log["logs"]] == [log_name(k) for k in range(8)] and log["segments"] == 8
    assert all(d["peak_rss_mb"] > 0 and d["city"] == "las_vegas" and d["steps_missing"] == 0 for d in log["logs"])

    for script in ("s20_events.py", "s22_opportunity.py"):
        out = run(script, "--split", "nuplan_seg", "--workers", "1")
        assert out.returncode == 0, out.stdout + out.stderr
    derived = tmp_path / "fast" / "derived" / events.RUN_ID
    got = [pq.read_table(derived / "events" / "nuplan_seg" / f"part-{p:03d}.parquet").to_pylist() for p in (0, 1)]
    assert [[r["uid"] for r in rows] for rows in got] == [[int(index["uid"][0])], [int(index["uid"][8])]]
    assert all(rows[0]["valid"] and rows[0]["lag_is_sdc"] and rows[0]["lag_id"] == 0 for rows in got)
    opp = [pq.read_table(derived / "opportunity" / "nuplan_seg" / f"part-{p:03d}.parquet").to_pandas() for p in (0, 1)]
    assert [int(d["y_on"].sum()) for d in opp] == [1, 1] and all(d.loc[d["y_on"], "follower_is_sdc"].all() for d in opp)
    # the counts of the structure check on these tables
    counts = qc.lane_changes(derived, "nuplan_seg")
    assert (counts["segments"], counts["valid"], counts["valid_share_junction"]) == (N_LOGS, 2, 0.0)
    assert qc.opportunities(derived / "opportunity", "nuplan_seg") == {"rows": sum(map(len, opp)), "share_junction": 0.0}
    ego = qc.ego_yield(derived, links.set_index("uid")["city"], {"las_vegas": 0.05})
    mine = sum(int(d["follower_is_sdc"].sum()) for d in opp)
    assert ego["opportunity_rows"] == {"total": mine, "by_city": {"las_vegas": mine}} and mine > 30
    assert ego["cut_ins"]["total"] == ego["response_events"]["total"] == 2
    assert ego["cut_ins"]["scaled_to_val_test"] == {"expected": 4944, "interval": [599, 17859]}       # 2 -> [0.242, 7.225]
    logs, cost = qc.logs_block(root)
    assert logs["total"] == {"logs": N_LOGS, "hours": 0.05, "segments": N_LOGS} and logs["share_of_time_not_used"] == 0.0
    assert cost["per_log"]["total_s"]["n"] == N_LOGS and list(qc.city_maps(root)) == ["las_vegas"]


def test_ingest_is_resumable_and_guards_what_is_there(run: Callable, tmp_path: Path) -> None:
    root = tmp_path / "out"
    first = run("s60_nuplan_ingest.py", "--logs", "_01240_")                # log 8 alone: part 1, the same key as in a full run
    assert first.returncode == 0, first.stdout + first.stderr
    assert store.read_index("nuplan_seg", root / "store").column("uid").to_pylist() == [nuplan.segment_uid(1, 0, 0)]
    before = files(root)
    again = run("s60_nuplan_ingest.py", "--parts", "1")
    assert again.returncode == 0 and "already complete: 1 parts" in again.stdout
    assert {k: v for k, v in files(root).items() if "part-" in k} == {k: v for k, v in before.items() if "part-" in k}

    assert run("s60_nuplan_ingest.py", "--logs", "_(01000|01030)_").returncode == 0           # part 0 with two logs
    assert store.read_index("nuplan_seg", root / "store").num_rows == 3
    fewer = run("s60_nuplan_ingest.py", "--logs", "_01030_")
    assert fewer.returncode == 1 and "part 000" in fewer.stdout and "--force" in fewer.stdout
    other = run("s60_nuplan_ingest.py", "--logs", "_(01000|01030)_", "--connector-neighbours")
    assert other.returncode == 1 and "other settings" in other.stdout
    assert store.read_index("nuplan_seg", root / "store").num_rows == 3
    more = run("s60_nuplan_ingest.py", "--logs", "_(01000|01030|01060)_")                      # adding logs needs no force
    assert more.returncode == 0 and store.read_index("nuplan_seg", root / "store").num_rows == 4
    forced = run("s60_nuplan_ingest.py", "--logs", "_01030_", "--force")
    assert forced.returncode == 0 and pq.read_table(root / "links" / "nuplan_seg.parquet").column("log").to_pylist() == [
        log_name(1), log_name(8)]


def fetched(archives: dict[str, Path], tmp: Path, logs: range | tuple = range(N_LOGS)) -> Path:
    """A directory as s59 leaves it: some databases and the listing of the whole zip."""
    out = tmp / "fetched"
    out.mkdir()
    with zipfile.ZipFile(archives["mini"]) as z:
        listing = [{"name": i.filename, "usize": i.file_size, "csize": i.compress_size} for i in z.infolist()]
    (out / "zipdir_mini.json").write_text(json.dumps(listing))
    for k in logs:
        (out / f"{log_name(k)}.db").write_bytes((archives["db"] / f"{log_name(k)}.db").read_bytes())
    return out


def test_logs_fetched_one_by_one_get_the_keys_of_the_archive(run: Callable, archives: dict[str, Path], tmp_path: Path) -> None:
    source = fetched(archives, tmp_path, (3, 8))
    listed = run("s60_nuplan_ingest.py", "--source", str(source), "--list")
    part0, part1 = (line.split(" ") for line in listed.stdout.splitlines())
    assert part0[0] == "0" and part0[2].split(",") == [log_name(k) for k in range(8)] and part1[2] == log_name(8)
    assert not (tmp_path / "out").exists()
    out = run("s60_nuplan_ingest.py", "--source", str(source))                # part 0 lacks 7 of its 8 logs
    assert out.returncode == 1 and "part 000 not started: 7 of its 8 logs" in out.stdout and "part 001 ok" in out.stdout
    out = run("s60_nuplan_ingest.py", "--source", str(source), "--logs", f"^{log_name(3)}$")
    assert out.returncode == 0, out.stdout + out.stderr
    uids = store.read_index("nuplan_seg", tmp_path / "out" / "store").column("uid").to_pylist()
    assert uids == [nuplan.segment_uid(0, 3, 0), nuplan.segment_uid(1, 0, 0)]
    assert len(list(source.glob("*.db"))) == 2                                # used in place, not deleted
    (source / "zipdir_mini.json").unlink()
    assert "listings" in run("s60_nuplan_ingest.py", "--source", str(source)).stderr


def test_a_broken_log_fails_its_part_only(run: Callable, archives: dict[str, Path], tmp_path: Path) -> None:
    source = fetched(archives, tmp_path)
    db = source / f"{log_name(3)}.db"
    db.write_bytes(b"\0" * db.stat().st_size)
    out = run("s60_nuplan_ingest.py", "--source", str(source))
    assert out.returncode == 1 and "part 000 FAILED" in out.stdout and "part 001 ok" in out.stdout
    root = tmp_path / "out"
    assert store.list_parts("nuplan_seg", root / "store") == [1] and not (root / "logs" / "part-000.json").exists()
    assert not [p for p in root.rglob("*.tmp")]
