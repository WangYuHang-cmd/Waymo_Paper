"""Further cases for womdcut.nuplan: what the scenes of test_nuplan.py do not tell apart."""
from __future__ import annotations

import dataclasses
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _mini_nuplan as mini  # noqa: E402
import test_nuplan as base  # noqa: E402

from womdcut import nuplan, synth  # noqa: E402
from womdcut.scenario import LANE_BIKE, wrap_angle  # noqa: E402

STEADY = tuple(dataclasses.replace(v, speed=4.0 + 0.3 * i, lane_change=None, valid_from=0, valid_to=None) for i, v in enumerate(base.SCENE))
EVERYWHERE = np.array([mini.ORIGIN[:2]]), np.array(mini.ORIGIN), 1000.0


def test_object_ids_count_the_tracks_of_the_log_not_of_the_segment(tmp_path: Path) -> None:
    """The first track (by token) appears only in the second segment: the ids of the others must not move up."""
    late = (STEADY[0], dataclasses.replace(STEADY[1], valid_from=250), *STEADY[2:])
    w = base.make_world(tmp_path, late, spec=mini.LogSpec(duration_s=41.0, token_order=(0, 1, 2, 3)))
    assert w.ids == [0, 1, 2, 3, 4]
    assert [sorted(w.segment(k).object_id.tolist()) for k in range(2)] == [[0, 2, 3, 4], [0, 1, 2, 3, 4]]


def test_boxes_are_taken_as_they_are(tmp_path: Path) -> None:
    """Sizes come from the box of the frame, not from the table track (in real logs they differ), and no box is dropped for a
    low confidence (3% of the vehicle boxes of mini are below 0.5)."""
    db = mini.write_db(tmp_path / f"{mini.LOG}.db", base.make_road(), STEADY)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE track SET length = length + 1.5, width = width + 0.5, height = height + 0.5")
        con.execute("UPDATE lidar_box SET confidence = 0.32 WHERE rowid % 2 = 0")
    con.close()
    s = nuplan.segment(nuplan.read_log(db), 0, nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", *mini.cut_road(base.make_road(), 380.0, 410.0)), mini.CITY), 3, 5)
    assert s.valid.all() and s.valid.shape == (5, 200)
    assert np.allclose(np.sort(s.size[1:, 0, 0]), sorted(v.length for v in STEADY[1:]), atol=1e-3)


def test_the_ego_keeps_its_heading_at_rest(tmp_path: Path) -> None:
    w = base.make_world(tmp_path, (dataclasses.replace(STEADY[0], speed=0.0), *STEADY[1:]))
    s = w.segment()
    want = synth.vehicle_state(w.road, dataclasses.replace(STEADY[0], speed=0.0), s.timestamps)["heading"]
    assert np.abs(wrap_angle(s.heading[0].astype(float) - want)).max() < 1e-3 and np.abs(s.vel[0]).max() < 1e-3


def test_the_ego_velocity_is_that_of_the_box_centre(tmp_path: Path) -> None:
    """On a curve of 60 m radius the centre moves outwards relative to the axle's direction: 0.3 m/s at 13 m/s."""
    road = synth.curved_road(radius=60.0, arc_length=340.0, n_lanes=3, lane_width=base.WIDTH, origin=mini.ORIGIN, n_segments=1)
    ego = dataclasses.replace(base.EGO, lane_change=None)
    s = base.make_world(tmp_path, (ego, STEADY[2]), road, (300.0, 320.0)).segment()
    want = synth.vehicle_state(road, ego, s.timestamps)
    assert np.abs(s.vel[0] - np.stack([want["vx"], want["vy"]], -1))[2:-2].max() < 0.05


def test_start_time_after_a_gap(tmp_path: Path) -> None:
    """Frames 100-129 are missing (1.5 s): the only segment starts at frame 130, not on a multiple of 20 s."""
    w = base.make_world(tmp_path, STEADY, spec=mini.LogSpec(duration_s=30.0, drop_frames=tuple(range(100, 130))))
    assert w.log.n_segments == 1 and nuplan.link_row(w.log, 0, "mini", 3, 5)["start_us"] - mini.T0_US == 6_500_000


def test_with_m5_a_curved_lane_or_an_s_curve_is_no_junction_lane(tmp_path: Path) -> None:
    """Only connectors are marked, and only for the angle between their ends."""
    curved = nuplan.read_city(mini.write_gpkg(tmp_path / "c.gpkg", base.two_lanes((0.0, 200.0), curve=True), []), mini.CITY)
    assert not nuplan.segment_map(curved, *EVERYWHERE, connector_neighbours=True).interpolating.any()
    bend = np.radians(40.0) / 30.0
    s_curve = base.two_connectors(tmp_path, lambda u: np.full_like(u, 3.6), ((30.0, bend), (30.0, -bend)))
    assert not nuplan.segment_map(s_curve, *EVERYWHERE, connector_neighbours=True).interpolating.any()


def test_a_connector_from_a_bike_lane_to_a_car_lane_stays(tmp_path: Path) -> None:
    lanes, conns = mini.cut_road(base.make_road(), 380.0, 410.0)
    lanes = [dataclasses.replace(ln, lane_type=1 if ln.fid == 690 else 0) for ln in lanes]
    m = nuplan.segment_map(nuplan.read_city(mini.write_gpkg(tmp_path / "m.gpkg", lanes, conns), mini.CITY), *EVERYWHERE)
    assert m.feat_id[m.subtype == LANE_BIKE].tolist() == [690]
