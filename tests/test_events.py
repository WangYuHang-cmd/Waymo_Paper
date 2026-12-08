"""womdcut.events: event and scene rows of synthetic scenarios, and the per-part files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from womdcut import events, splits, store, synth
from womdcut.proto_io import parse_scenario
from womdcut.scenario import FLAG_LEN_MISMATCH


def parsed(scene, rec: int = 0, **opts):
    proto, truth = scene(**opts)
    return parse_scenario(proto.SerializeToString(), "synthetic", 0, rec), truth


def test_event_and_scene_rows() -> None:
    s, truth = parsed(synth.scene_cutin_straight, objects_of_interest=(0, 1))
    rows, scene = events.scenario_events(s)
    want = truth["lane_changes"][0]
    assert len(rows) == 1 and scene["n_events"] == 1 and scene["n_valid"] == 1 and not scene["excluded"]
    r = rows[0]
    assert r["uid"] == s.uid and r["event"] == 0 and r["valid"] and not r["dev"]
    assert r["object_id"] == want["object_id"] and r["lag_id"] == want["lag_id"] and r["lag_is_sdc"]
    assert r["sdc_id"] == truth["sdc_object_id"] and r["cutter_in_ooi"] and r["lag_in_ooi"]
    assert r["lag_gap_path_x"] == pytest.approx(want["lag_gap_cross"], abs=0.08)
    assert r["cutter_length"] == pytest.approx(4.6, abs=1e-5) and r["lag_length"] == pytest.approx(5.2, abs=1e-5)
    assert r["sdc_dist_lag_x"] == 0.0 and r["sdc_dist_cutter_x"] == pytest.approx(r["lag_dist_center_x"], abs=0.05)
    assert r["sdc_speed_x"] == pytest.approx(13.0, abs=0.05) and r["duration_s"] == pytest.approx(9.0)
    # exposure: 5 vehicles for 9.0 s; the SDC drives 13 m/s for 9 s
    assert scene["n_vehicles"] == 5 and scene["veh_seconds"] == pytest.approx(5 * 9.0, rel=0.02)
    assert scene["sdc_km"] == pytest.approx(13.0 * 9.0 / 1000, rel=0.02) and scene["sdc_max_run_ge5"] == 91
    assert scene["veh_seconds_on_lane"] == pytest.approx(scene["veh_seconds"], rel=0.02)
    assert all(not isinstance(v, np.generic) for row in (r, scene) for v in row.values())     # plain Python types


def test_len_mismatch_scenarios_are_excluded() -> None:
    s, _ = parsed(synth.scene_cutin_straight)
    s.flags |= FLAG_LEN_MISMATCH
    rows, scene = events.scenario_events(s)
    assert rows == [] and scene["excluded"] and scene["n_events"] == 0 and scene["veh_seconds"] == 0.0


def test_build_part(tmp_path: Path) -> None:
    scenes = [parsed(fn, rec=i)[0] for i, fn in enumerate(
        (synth.scene_cutin_straight, synth.scene_no_lane_change, synth.scene_intervening_vehicle))]
    store.write_part(scenes, "synthetic", 0, tmp_path / "store")
    out = events.build_part("synthetic", 0, root=tmp_path / "derived", store_root=tmp_path / "store")
    assert out == {"split": "synthetic", "part": 0, "status": "ok", "scenarios": 3, "events": 2, "valid": 2,
                   "seconds": out["seconds"]}
    ev_path, sc_path = events.part_paths("synthetic", 0, tmp_path / "derived")
    ev, sc = pq.read_table(ev_path).to_pylist(), pq.read_table(sc_path).to_pylist()
    assert [r["uid"] for r in ev] == [scenes[0].uid, scenes[2].uid] and [r["n_events"] for r in sc] == [1, 0, 1]
    assert ev[0]["lag_is_sdc"] is True and ev[1]["lag_is_sdc"] is False and ev[0]["side"] == "right"
    again = events.build_part("synthetic", 0, root=tmp_path / "derived", store_root=tmp_path / "store")
    assert again["status"] == "skipped" and again["scenarios"] == 3 and again["events"] == 2
    forced = events.build_part("synthetic", 0, root=tmp_path / "derived", store_root=tmp_path / "store", force=True)
    assert forced["status"] == "ok" and pq.read_table(ev_path).to_pylist() == ev


def test_dev_subset_is_fixed() -> None:
    dev = splits.dev_shards("training_20s")
    assert len(dev) == 150 and dev == splits.dev_shards("training_20s") and min(dev) >= 0 and max(dev) < 1000
    assert len(splits.dev_shards("validation")) == 22 and dev != splits.dev_shards("training")
    assert splits.is_dev("training_20s", sorted(dev)[0]) and not splits.is_dev("synthetic", 0)
    assert sorted(dev)[:5] == sorted(splits.dev_shards.__wrapped__("training_20s"))[:5]
