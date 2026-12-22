"""scripts/s62_nuplan_h1.py: the planned output from synthetic rows, the WOMD reference values and the list of inputs."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import paths

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s62", REPO / "scripts" / "s62_nuplan_h1.py")
s62 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s62)


def rows(n_seg: int, seed: int, junction_odds: float = 1.0) -> pd.DataFrame:
    """Rows of H1 with every column the secondary analyses use; the reference's odds are 2 outside junctions, 2 * junction_odds inside."""
    rng = np.random.default_rng(seed)
    n = n_seg * 60
    uid, follower = np.repeat(np.arange(n_seg), 60), np.tile(np.repeat(np.arange(5), 12), n_seg)
    sdc, junction = (follower == 0).astype(int), np.repeat(rng.integers(0, 2, n_seg), 60)
    odds = np.where(sdc == 1, np.where(junction == 1, 2 * junction_odds, 2.0), 1.0)
    p = 0.06 * odds / (0.94 + 0.06 * odds)
    has_lead, has_own = rng.integers(0, 2, n), rng.integers(0, 2, n)
    return pd.DataFrame({"uid": uid, "follower_id": follower, "sdc": sdc, "y": (rng.random(n) < p).astype(int), "weight": 1.0,
                         "lag_gap": rng.uniform(0.5, 50, n), "v_c": rng.uniform(3, 25, n), "v_f": rng.uniform(3, 25, n),
                         "sdc_dist": rng.uniform(0, 60, n), "mining": "neither", "cutter_is_sdc": False, "has_lead": has_lead, "has_own": has_own,
                         "lead_gap": np.where(has_lead == 1, rng.uniform(0, 80, n), np.nan), "own_thw_f": np.where(has_own == 1, rng.uniform(0, 9, n), 10.0),
                         "closing_lag": rng.normal(0, 2, n), "junction": junction, "left": rng.integers(0, 2, n), "freeway": 0})


@pytest.fixture(scope="module")
def result() -> dict:
    d = rows(2400, 1, junction_odds=0.5)
    parts = [d[(d["uid"] >= a) & (d["uid"] < a + 600)] for a in range(0, 2400, 600)]
    uid = pd.Index(range(2400))
    womd = {"H": {h: {"estimate": 0.5 if h == "H1" else 0.1, "se": 0.05} for h in ("H1", "H2", "H3", "H4", "H5")},
            "gap": {b: {"log_odds_ratio": 0.5, "se": 0.1, "n_ref": 10 * (i + 1)} for i, b in enumerate(s62.nh.GAP_NAMES)}}
    resp = {h: {"estimate": 0.3, "se": 0.12, "n_sdc": 5, "n_hdv": 9} for h in ("H2", "H3", "H4", "H5")}
    return s62.analyse(parts, resp, pd.Series(uid // 8, index=uid), pd.Series(np.where(uid % 3 == 0, "boston", "las_vegas"), index=uid), womd)


def test_every_planned_block_is_there(result):
    assert set(result) == {"family", "secondary"} and set(result["family"]) == {"N1", "N2", "reading"}
    sec = result["secondary"]
    assert set(sec["extra_strata"]) == {"sdc_distance", "room_ahead", "own_headway", "sdc_distance_and_room_ahead", "all_three"}
    assert list(sec["by_lag_gap"]) == list(s62.nh.GAP_NAMES) and set(sec["by_city"]) == {"boston", "las_vegas"}
    assert {"cutter_within_30_m", "outside_junctions", "rows", "responses", "ratio_to_womd_with_womd_gap_mix"} <= set(sec)
    json.dumps(result)


def test_parts_of_h1_add_up(result):
    whole, sec = result["family"]["N1"], result["secondary"]
    for split in ("by_lag_gap", "by_city"):                              # the strata of H1 lie within lag-gap bands and within segments
        assert sum(r["n_ref"] for r in sec[split].values()) == whole["n_ref"]
        assert sum(r["n_human"] for r in sec[split].values()) == whole["n_human"]
    assert whole["clusters"] == 300 and sec["rows"]["sdc"]["rows"] + sec["rows"]["hdv"]["rows"] == 2400 * 60
    assert sec["outside_junctions"]["segments"] < whole["segments"]


def test_the_planted_odds_ratios_come_out_where_they_were_planted(result):
    out = result["secondary"]["outside_junctions"]
    assert out["ci95"][0] < 2.0 < out["ci95"][1]
    assert result["family"]["N1"]["odds_ratio"] < out["odds_ratio"]      # 1 inside junctions pulls the pooled ratio down


def test_difference_from_womd(result):
    r = result["secondary"]["responses"]["H2"]["minus_womd"]
    assert r["estimate"] == pytest.approx(0.2) and r["se"] == pytest.approx(0.13)
    assert r["ci95"] == [round(0.2 - 1.96 * 0.13, 4), round(0.2 + 1.96 * 0.13, 4)]


def test_womd_reference_is_the_frozen_confirmation_result():
    ref = s62.womd_reference(REPO / "results" / "confirm")
    assert math.exp(ref["H"]["H1"]["estimate"]) == pytest.approx(1.667, abs=5e-4) and ref["H"]["H1"]["se"] == pytest.approx(0.0476, abs=1e-4)
    assert set(ref["H"]) == {"H1", "H2", "H3", "H4", "H5"} and list(ref["gap"]) == list(s62.nh.GAP_NAMES)
    assert all(0.03 < g["se"] < 0.5 for g in ref["gap"].values()) and sum(g["n_ref"] for g in ref["gap"].values()) == 841


def test_logs_shared_with_mini_are_pinned_by_name():
    m = json.loads(s62.IN_MINI.read_text())
    assert (len(m["val"]), len(m["test"])) == (10, 10) and len(set(m["val"] + m["test"])) == 20
    assert s62.IN_MINI.is_relative_to(paths.CODE)


def test_inputs_lists_every_table(tmp_path):
    for f in ("store/index/nuplan_seg.parquet", "links/nuplan_seg.parquet", "store/nuplan_seg/tracks/part-100.parquet",
              "store/nuplan_seg/maps/part-100.parquet", "derived/v1/events/nuplan_seg/part-100.parquet", "derived/v1/opportunity/nuplan_seg/part-100.parquet"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).touch()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in s62.inputs(tmp_path)) == sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))
