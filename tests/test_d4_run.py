"""scripts/s46 as it runs for deviations D4 and V2: part by part, each part with its own tables, and without the older blocks
on the frozen samples."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import attempt_rows as ar
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut import sample

_spec = importlib.util.spec_from_file_location("s46", Path(__file__).resolve().parents[1] / "scripts" / "s46_dev_cutin_checks.py")
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)

GRID = np.arange(0.0, 20.0, 0.5)
LAST = 19.9
PLACE = {1: (0.0, 0.0, 1), 2: (6.0, 3.6, 1), 3: (20.0, 0.2, 1), 4: (22.0, -3.7, 1), 5: (-8.0, 30.0, 0)}       # followers: lon, lat, with the SDC; 1 is the SDC


def tables(uids: list[int], seed: int) -> dict[str, pd.DataFrame]:
    """The tables of one stored part: the rows of s45.parts(), and the opportunity rows, attempts, records and lane changes behind them.
    In each segment five cutters (11 to 15) drive for 20 s, one ahead of each follower of PLACE; each has a lane change now and then."""
    rng = np.random.default_rng(seed)
    d, att, rec, ev = [], [], [], []
    for uid in uids:
        for f, (lon, lat, along) in PLACE.items():
            c, end = 10 + f, LAST if rng.random() < 0.6 or f == 1 else float(rng.choice([9.3, 14.4]))
            base = {"uid": uid, "is_sdc": f == 1, "length": 4.8, "t_last": LAST, "run_start": [0.0], "grid_t": GRID, "dev": True}
            rec += [{**base, "object_id": f, "run_end": [LAST], "with_sdc": np.full(40, along), "expected_dist": np.full(40, abs(lon)), "place_lon": np.full(40, lon), "place_lat": np.full(40, lat)},
                    {**base, "object_id": c, "is_sdc": False, "run_end": [end], "with_sdc": np.full(40, along), "expected_dist": np.full(40, 50.0 if f == 5 else abs(lon) + 9), "place_lon": np.full(40, lon + 12),
                     "place_lat": np.full(40, lat - 3.6)}]
            t = GRID[GRID <= end]
            starts = np.sort(rng.choice(np.arange(1, 30), 2, replace=False)) * 0.5 + 0.2 if rng.random() < 0.8 else []
            starts = [s for s in starts if s + 3.4 <= end]
            y = np.isin(np.round(t + 0.2, 3), np.round(starts, 3))
            ev += [{"uid": uid, "object_id": c, "t_on": s, "t_touch": s + 1.1, "t_x": s + 2.3, "valid": True, "dev": True} for s in starts]
            att += [{"uid": uid, "cutter_id": c, "side": "left", "t_on": s, "t_reach": s + 1.1, "t_end": s + 2.4, "corridor_b": [f], "reach_max": 0.9, "outcome": "completed", "junction": False, "sep_min": 3.6,
                     "dev": True} for s in starts]
            d.append(pd.DataFrame({"uid": uid, "t": t, "cutter_id": c, "side": "left", "follower_id": f, "lane_b": f, "lag_dist": 14.0, "sdc": int(f == 1), "y": y.astype(int), "mining": "neither",
                                   "sdc_dist": abs(lon) + 9.0, "lag_gap": rng.choice([3.0, 8.0, 15.0, 30.0], len(t)), "v_c": 9.0, "junction": uid % 3 == 0, "weight": 1.0, "leader_b_is_sdc": False, "lead_gap": 50.0, "lead_gap_f": 50.0,
                                   "has_lead": 1, "own_thw_f": 2.0, "has_own": 1, "lane_end_100": 0, "left": 1, "freeway": 0, "lane_a": 100 + f}))
    d = pd.concat(d, ignore_index=True)
    return {"d": d.assign(junction=d["junction"].astype(int)), "raw": d[["uid", "t", "cutter_id", "side", "follower_id", "lane_b", "lag_dist"]], "att": pd.DataFrame(att), "rec": pd.DataFrame(rec), "ev": pd.DataFrame(ev)}


@pytest.fixture
def three(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, dict]:
    """Three stored parts, read through the functions by which s46 reads them."""
    parts = {f"part-{k:03d}": tables(list(range(100 * k + 1, 100 * k + 26)), k) for k in range(3)}
    monkeypatch.setattr(s46.s45, "_paths", lambda: (list(parts), None))
    monkeypatch.setattr(s46.s45, "parts", lambda lean=False: (p["d"].copy() for p in parts.values()))
    monkeypatch.setattr(s46, "companion", lambda path, table: Path(__file__))                                     # they exist
    monkeypatch.setattr(s46, "companions", lambda path, filters: tuple(parts[path][k].drop(columns="dev", errors="ignore") for k in ("raw", "att", "rec")))
    monkeypatch.setattr(s46, "lane_changes", lambda path: parts[path]["ev"])
    monkeypatch.setattr(sample, "output_file", lambda name: tmp_path / name)
    monkeypatch.setattr(sample, "stamp", lambda r: r)
    monkeypatch.setattr(s46, "logit", lambda d: {"rows": len(d), "events": int(d["y"].sum())})                    # the older logistic model: tested elsewhere
    return parts


def written(tmp_path: Path, argv: list[str]) -> dict:
    assert s46.main(argv) == 0
    return json.loads((tmp_path / "cutin_checks.json").read_text())


def test_the_blocks_of_d4_do_not_depend_on_the_older_ones(three: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    older = []
    monkeypatch.setattr(s46, "older_sums", lambda acc, d, h1: older.append(len(d)))
    monkeypatch.setattr(s46, "older_from", lambda acc, rows, boot: {"older": len(rows)})
    full = written(tmp_path, [])
    assert len(older) == 3 and "older" in full
    short = written(tmp_path, ["--d4-only"])
    assert len(older) == 3 and "older" not in short
    assert {k: v for k, v in full.items() if k != "older"} == short
    for name in ("confirm", "validation"):                                                                         # their runs take no options
        monkeypatch.setattr(sample, "name", lambda name=name: name)
        assert written(tmp_path, []) == {**short, "note": sample.describe() + "; post hoc checks of s45"}
    assert len(older) == 3


def test_like_for_like_is_the_whole_of_the_parts(three: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    got = written(tmp_path, ["--d4-only"])["post_hoc_h1_like_for_like"]
    whole = {k: pd.concat([p[k] for p in three.values()], ignore_index=True) for k in ("d", "raw", "att", "rec", "ev")}
    h1 = s46.bands(whole["d"])
    x = s46.alike(h1, whole["raw"], whole["att"], whole["rec"], whole["ev"])
    assert x["group"].tolist() == [(0, 1, 2, 2, 3)[f - 1] for f in h1["follower_id"]] and (x["to_left"] == 1).all() and x["y"].sum() > 60
    assert np.allclose(x.loc[x["y"] == 1, "need"], 3.5) and np.allclose(x.loc[x["y"] == 1, "line"], 1.3) and np.allclose(x.loc[x["y"] == 1, "touch"], 1.3)
    acc: dict = {}
    lfl.collect(acc, x)
    want = json.loads(json.dumps(lfl.result(acc, s46.EXTRA_BOOT)))
    assert got == want and got["draws"] == 2000 and got["segments"] == 75
    kept = x[x["near"] & (x["junction"] == 0) & (x["group"] <= 1)]
    now = kept.groupby(["uid", "t"])
    both = kept[(now["y"].transform("max") > 0) & (now["sdc"].transform("nunique") == 2)]
    assert got["designs"]["outside_junctions"]["beside_sdc"]["completed"]["conditional_logit"]["events_in_those_strata"] == {
        "sdc": int(both.loc[both["sdc"] == 1, "y"].sum()), "hdv": int(both.loc[both["sdc"] == 0, "y"].sum())}
    monkeypatch.setattr(s46, "lane_changes", lambda path: three["part-000"]["ev"])                                # another part's lane changes
    with pytest.raises(ValueError, match="without their lane change"):
        s46.main(["--d4-only"])


def test_the_rows_need_the_tables_of_their_scenarios(three: dict) -> None:
    p, q = three["part-000"], three["part-001"]
    h1 = s46.bands(p["d"])
    assert len(s46.alike(h1, p["raw"], p["att"], p["rec"], p["ev"])) == len(h1)
    with pytest.raises(ValueError, match="no record at their instant"):
        s46.alike(h1, p["raw"], p["att"], q["rec"], p["ev"])
    assert rl.columns(h1.assign(gb=0, vb=0), p["rec"], p["ev"], ar.tries(h1, p["raw"], p["att"]))["near"].all()
