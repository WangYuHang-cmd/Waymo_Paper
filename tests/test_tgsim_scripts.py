"""scripts/s61_tgsim_tables.py and qc/tgsim_structure.py on the synthetic site of tests/_mini_tgsim.py."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import _mini_tgsim as mini  # noqa: E402

from womdcut import tgsim  # noqa: E402

BEND = mini.Axis(heading=0.7, curvature=1 / 1500.0)
CHANGE = mini.Car(88, 1, 118.0, 25.0, changes=((9.0, 4.0, +1),))


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s61 = load(_here.parent / "scripts" / "s61_tgsim_tables.py")
qc = load(_here.parent / "qc" / "tgsim_structure.py")


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data directory with the released file of one synthetic site, `mini`, known to the adapter as the development site."""
    rows = mini.truth([*mini.traffic(1, n=75), *mini.merging(), CHANGE])
    released = mini.release(rows, BEND, mirrored=True)
    mini.write_release(released, tmp_path / "mini.csv")
    monkeypatch.setattr(tgsim, "ROOT", tmp_path)
    monkeypatch.setattr(tgsim, "TABLES", tmp_path / "parquet")
    monkeypatch.setattr(tgsim, "SITES", {"mini": tgsim.SiteSpec("mini", "synthetic", (mini.LABELS,), len(released))})
    monkeypatch.setattr(tgsim, "DEV_SITE", "mini")
    tgsim.load_run.cache_clear()
    yield tmp_path
    tgsim.load_run.cache_clear()


def test_s61_writes_the_tables_once(site: Path) -> None:
    r = s61.build("mini")
    assert r["status"] == "ok" and r["counts"]["kept"] == r["counts"]["rows"] == len(mini.truth([*mini.traffic(1, n=75), *mini.merging(), CHANGE]))
    files = sorted(p.name for p in (site / "parquet").iterdir())
    assert files == ["mini.parquet", "mini_counts.json", "mini_road.parquet"]
    saved = json.loads((site / "parquet" / "mini_counts.json").read_text())
    run, = saved["runs"]
    assert run["mirrored"] and run["vehicles"] == 88 and [q["end"] for q in run["lanes"]] == ["closed", "open", "open", "open"]
    assert [q["label"] for q in run["lanes"]] == [4, 3, 2, 1] and run["quality"]["spread_m"] < 0.1 and run["quality"]["shifted_share"] == 0
    assert s61.build("mini")["status"] == "skipped" and s61.build("mini", force=True)["status"] == "ok"
    (site / "parquet" / "mini_road.parquet").unlink()
    assert s61.build("mini")["status"] == "ok"                          # an incomplete site is built again
    s = tgsim.build_scene("mini", 1, 88, 1.0)
    assert s.object_id[s.sdc_track_index] == 88 and s.map.n_features == 4


def test_census_matches_labels_and_lane_changes(site: Path) -> None:
    s61.build("mini")
    c = qc.census([1])
    summary, (labels, found) = c["summary"], c["table"]
    merging = [m for m in mini.merging() if 5.0 <= m.crossing() < 35.0]     # what windows from 0, 10 and 20 s judge
    assert 5 < len(merging) < len(mini.merging())
    want = {88: CHANGE.crossing(), **{m.vehicle: m.crossing() for m in merging}}
    assert set(labels["object_id"]) == set(want) and summary["changes_of_label"] == len(want) == summary["testable_and_found"]
    assert summary["detected_valid_with_label"] == summary["detected_valid"] == len(want)
    for q in found.to_dict("records"):
        assert q["time"] == pytest.approx(want[q["object_id"]], abs=0.25) and q["to"] == q["from"] + 1
    assert abs(summary["crossing_minus_label_s"]["q50"]) < 0.15


def test_drawn_scenes(site: Path) -> None:
    s61.build("mini")
    r = qc.section_scenes(6)
    assert r["scenes"] == 6 and r["share_on_a_lane"] > 0.99 and r["share_same_lane_as_label"] > 0.98
    assert abs(r["speed_ours_minus_released_mps"]["q50"]) < 0.2 and r["box_length_m"]["q50"] == 5.0
    assert set(r["single_counts"]) == {"valid_lane_changes", "opportunity_rows", "lane_changes_ahead_of_reference", "of_these_touching_marked_rows"}


@pytest.mark.parametrize(("ahead", "leader", "follower"), [(0.0, 0.5, 0.5), (0.5, 1.0, 0.0), (-0.5, 0.0, 1.0)])
def test_box_centre_tells_the_reference_point(ahead: float, leader: float, follower: float) -> None:
    """A standing queue whose released positions are the centres, the front bumpers or the rear bumpers."""
    rng = np.random.default_rng(2)
    length = rng.uniform(4.0, 16.0, 160)
    centre = np.cumsum(np.append(0.0, 0.5 * (length[1:] + length[:-1]) + 2.5 + rng.normal(0, 0.1, 159)))
    t = pd.DataFrame({"run": 1, "step": 0, "lane": 2, "vehicle": np.arange(160), "s": centre + ahead * length, "length": length,
                      "speed": 0.0, "astray": False})
    r = qc.box_centre(t)
    assert r["leader_length_coefficient"] == pytest.approx(leader, abs=0.03) and r["follower_length_coefficient"] == pytest.approx(follower, abs=0.03)
    assert r["constant_m"] == pytest.approx(2.5, abs=0.3) and r["pairs"] == 159


def test_flicker_durations() -> None:
    label = [1] * 40 + [2] * 3 + [1] * 40 + [2] * 60 + [1] * 30 + [3] * 9
    t = pd.DataFrame({"run": 1, "vehicle": 5, "step": np.arange(len(label)), "label": label})
    r = qc.flicker_durations(t)
    assert r["changes_of_label"] == 5 and r["returns"] == 3             # 0.3 s in 2, 4 s in 1 and 6 s in 2, each back to where it was
    assert r["by_duration_s"] == {"<=0.5": 1, "0.6-1": 0, "1.1-2": 0, "2.1-4": 1, "4.1-10": 1, ">10": 0}
