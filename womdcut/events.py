"""Event table: every lane change of every scenario with its followers, leaders and gaps.

    scenario_events(s)  ->  (event rows, scene row)       one scenario
    build_part(split, part)                               one store part -> two Parquet files

Output (derived, per-event data: local only, never in the repository):
    <root>/events/<split>/part-NNN.parquet   one row per lane change: the keys below, every field of
                                             womdcut.lanechange.detect and of womdcut.gaps.measure
    <root>/scenes/<split>/part-NNN.parquet   one row per scenario: exposure and bookkeeping
<root> defaults to womdcut.paths.FAST_DERIVED / RUN_ID (the SSD).

Event keys and context: uid, scenario_id, shard, dev (development subset, see womdcut.splits), event (number of
the event inside the scenario), n_steps, duration_s, scenario_flags, sdc_id; box sizes of C, F and L
(`cutter_length`, ...) and the spread of their length (`*_length_iqr`); `cutter_in_ooi`, `lag_in_ooi` (the
object is one of the mined objects_of_interest); distances from the SDC to C and to F at t_x
(`sdc_dist_cutter_x`, `sdc_dist_lag_x`, m; 0 for the SDC itself); `sdc_speed_x`.

Scenarios with FLAG_LEN_MISMATCH are skipped (their states are misaligned with their timestamps); they appear in
the scene table with excluded = True and no events.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import gaps, paths, splits, store
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.scenario import FLAG_LEN_MISMATCH, ScenarioArrays, split_uid

RUN_ID = "v1"
MOVING = 2.0    # m/s, speed above which a vehicle state counts towards distance travelled


def default_root() -> Path:
    return paths.FAST_DERIVED / RUN_ID


def _interp(t: np.ndarray, arr: np.ndarray, time: float) -> float:
    ok = np.isfinite(arr)
    if not np.isfinite(time) or ok.sum() < 2:
        return float("nan")
    return float(np.interp(time, t[ok], arr[ok], left=np.nan, right=np.nan))


def scenario_events(s: ScenarioArrays) -> tuple[list[dict], dict]:
    """Lane-change events of one scenario and its scene row (see the module docstring)."""
    _, shard, _ = split_uid(s.uid)
    t = s.timestamps.astype(np.float64)
    scene = {"uid": int(s.uid), "scenario_id": s.scenario_id, "shard": int(shard), "dev": bool(splits.is_dev(s.split, shard)),
             "scenario_flags": int(s.flags), "n_steps": int(s.n_steps),
             "duration_s": float(t[-1] - t[0]) if t.size else 0.0, "excluded": bool(s.flags & FLAG_LEN_MISMATCH),
             "n_lanes": 0, "n_vehicles": 0, "veh_seconds": 0.0, "veh_km": 0.0, "veh_seconds_on_lane": 0.0,
             "sdc_km": 0.0, "sdc_seconds_on_lane": 0.0, "sdc_mean_speed": float("nan"), "sdc_max_run_ge5": 0,
             "n_events": 0, "n_valid": 0}
    if scene["excluded"] or s.map is None or s.n_steps < 2:
        return [], scene
    k = km.smooth(s)
    g = lg.build(s.map)
    a = la.associate(s, g, k)
    dt = np.gradient(t)                                         # s represented by each step
    est = k.ok & s.is_vehicle[:, None]
    moving = est & (k.speed > MOVING)
    dist = np.where(est, k.speed, 0.0) * dt[None, :]
    sdc = int(s.sdc_track_index)
    scene.update(n_lanes=g.n_lanes, n_vehicles=int(est.any(axis=1).sum()),
                 veh_seconds=float((est * dt[None, :]).sum()), veh_km=float(dist[moving].sum() / 1000.0),
                 veh_seconds_on_lane=float(((a.lane >= 0) * dt[None, :]).sum()))
    if 0 <= sdc < s.n_tracks:
        v = k.speed[sdc]
        run = best = 0
        for fast in (np.nan_to_num(v, nan=0.0) >= 5.0):
            run = run + 1 if fast else 0
            best = max(best, run)
        scene.update(sdc_km=float(dist[sdc][moving[sdc]].sum() / 1000.0),
                     sdc_seconds_on_lane=float(((a.lane[sdc] >= 0) * dt).sum()),
                     sdc_mean_speed=float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"),
                     sdc_max_run_ge5=int(best))
    ooi = set(int(x) for x in s.objects_of_interest)
    rows = []
    for n, ev in enumerate(lc.detect(s, g, k, a)):
        m = gaps.measure(s, g, k, a, ev)
        c, f, lead = ev["track_index"], m["lag_track"], m["lead_track"]
        row = {"uid": scene["uid"], "scenario_id": s.scenario_id, "shard": scene["shard"], "dev": scene["dev"],
               "event": n, "n_steps": scene["n_steps"], "duration_s": scene["duration_s"],
               "scenario_flags": scene["scenario_flags"],
               "sdc_id": int(s.object_id[sdc]) if 0 <= sdc < s.n_tracks else -1}
        row.update(ev)
        row.update(m)
        for role, j in (("cutter", c), ("lag", f), ("lead", lead)):
            ok = j >= 0
            row[f"{role}_length"] = float(k.length[j]) if ok else float("nan")
            row[f"{role}_width"] = float(k.width[j]) if ok else float("nan")
            row[f"{role}_length_iqr"] = float(k.length_iqr[j]) if ok else float("nan")
            row[f"{role}_n_valid"] = int(k.n_valid[j]) if ok else 0
        row["cutter_in_ooi"] = ev["object_id"] in ooi
        row["lag_in_ooi"] = m["lag_id"] in ooi
        tx = ev["t_x"]
        if 0 <= sdc < s.n_tracks:
            for role, j in (("cutter", c), ("lag", f)):
                if j < 0:
                    row[f"sdc_dist_{role}_x"] = float("nan")
                else:
                    d = np.hypot(*(k.pos[j] - k.pos[sdc]).T)
                    row[f"sdc_dist_{role}_x"] = 0.0 if j == sdc else _interp(t, d, tx)
            row["sdc_speed_x"] = _interp(t, k.speed[sdc], tx)
        else:
            row["sdc_dist_cutter_x"] = row["sdc_dist_lag_x"] = row["sdc_speed_x"] = float("nan")
        rows.append(row)
    scene["n_events"] = len(rows)
    scene["n_valid"] = int(sum(r["valid"] for r in rows))
    return rows, scene


def _write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def part_paths(split: str, part: int, root: Path | None = None) -> tuple[Path, Path]:
    root = Path(root) if root is not None else default_root()
    name = f"part-{int(part):03d}.parquet"
    return root / "events" / split / name, root / "scenes" / split / name


def build_part(split: str, part: int, root: Path | None = None, store_root: Path | None = None,
               force: bool = False) -> dict:
    """Events and scenes of one store part. Skips a part whose two files exist unless `force`.
    Returns {"split", "part", "status" ("ok" / "skipped"), "scenarios", "events", "valid", "seconds"}."""
    ev_path, sc_path = part_paths(split, part, root)
    paths.assert_not_in_repo(ev_path)
    if not force and ev_path.exists() and sc_path.exists():
        return {"split": split, "part": int(part), "status": "skipped", "scenarios": pq.read_metadata(sc_path).num_rows,
                "events": pq.read_metadata(ev_path).num_rows, "valid": -1, "seconds": 0.0}
    t0 = time.perf_counter()
    events: list[dict] = []
    scenes: list[dict] = []
    for s in store.read_part(split, part, store_root):
        rows, scene = scenario_events(s)
        events += rows
        scenes.append(scene)
    sc_path.unlink(missing_ok=True)                 # the part counts as done only once both files are written
    if events:
        _write(events, ev_path)
    else:
        _write_empty(ev_path)
    _write(scenes, sc_path)
    return {"split": split, "part": int(part), "status": "ok", "scenarios": len(scenes), "events": len(events),
            "valid": int(sum(r["valid"] for r in events)), "seconds": round(time.perf_counter() - t0, 1)}


def _write_empty(path: Path) -> None:
    """An events file without rows (a part without any lane change)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}), tmp)
    os.replace(tmp, path)
