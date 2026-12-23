"""Stage 25: lane-change attempts and vehicle records, two output parts per store part.

    python scripts/s25_attempts.py --split training_20s [--dev-only] [--parts 0-9] [--workers 2] [--force]

For every scenario (misaligned ones and those without a map skipped, as in scripts/s22_opportunity.py) the attempts of
womdcut.attempts.attempts (every move of a vehicle up to or over the line to a neighbour lane whose onset was observed,
completed or not) and the records of womdcut.attempts.vehicle_records (box size, runs of valid states, direction against the
SDC's, place relative to it and expected distance from it, of every vehicle), each with uid, shard and dev added. Computed per scenario; nothing is compared.
Output: $WOMD_FAST_ROOT/derived/<run>/attempts<_dev>/<split>/part-NNN.parquet and .../records<_dev>/<split>/part-NNN.parquet
(numbered as the store parts, hence as the parts of the opportunity table); a part is done when both files exist. Read by
the post hoc blocks of scripts/s46_dev_cutin_checks.py. Refuses to start with less than MIN_BUDGET_GB left under the cap of
WOMD_FAST_ROOT. The split nuplan_seg (20 s segments of nuPlan logs) needs its split code in womdcut/scenario.py, which the
branch of the external datasets adds, and WOMD_STORE_ROOT at that store. Lowest priority.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import attempts as at
from womdcut import events, ingest, paths, splits, store
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.scenario import FLAG_LEN_MISMATCH

SPLITS = [*paths.SPLITS, *paths.DERIVED_SPLITS, *getattr(paths, "EXTERNAL_SPLITS", ("nuplan_seg",))]
MIN_BUDGET_GB = 2.0        # the full table of training_20s needs a few hundred MB
KEYS = [("uid", pa.int64()), ("shard", pa.int32()), ("dev", pa.bool_())]
SCHEMAS = {
    "attempts": pa.schema([*KEYS, ("cutter_track", pa.int32()), ("cutter_id", pa.int64()), ("cutter_is_sdc", pa.bool_()),
                           ("side", pa.string()), ("lane_a", pa.int64()), ("lane_b", pa.int64()),
                           ("corridor_b", pa.list_(pa.int64())), ("t_on", pa.float64()), ("t_reach", pa.float64()),
                           ("t_peak", pa.float64()), ("reach_max", pa.float64()), ("move", pa.float64()),
                           ("sep_min", pa.float64()), ("junction", pa.bool_()), ("v_c", pa.float64()),
                           ("t_end", pa.float64()), ("outcome", pa.string()), ("event", pa.int32())]),
    "records": pa.schema([*KEYS, ("track", pa.int32()), ("object_id", pa.int64()), ("is_sdc", pa.bool_()),
                          ("length", pa.float32()), ("width", pa.float32()), ("n_valid", pa.int32()),
                          ("run_start", pa.list_(pa.float64())), ("run_end", pa.list_(pa.float64())),
                          ("t_last", pa.float64()), ("grid_t", pa.list_(pa.float32())), ("with_sdc", pa.list_(pa.int8())),
                          ("expected_dist", pa.list_(pa.float32())), ("place_lon", pa.list_(pa.float32())),
                          ("place_lat", pa.list_(pa.float32()))])}


def scenario_rows(s) -> dict[str, list[dict]]:
    """{"attempts": [...], "records": [...]} of one scenario (empty for a misaligned one or one without a map)."""
    if s.flags & FLAG_LEN_MISMATCH or s.map is None:
        return {name: [] for name in SCHEMAS}
    k = km.smooth(s)
    g = lg.build(s.map)
    a = la.associate(s, g, k)
    out = {"attempts": at.attempts(s, g, k, a, lc.detect(s, g, k, a)), "records": at.vehicle_records(s, k)}
    key = {"uid": int(s.uid), "shard": int(s.shard), "dev": bool(splits.is_dev(s.split, s.shard))}
    return {name: [{**key, **r} for r in rows] for name, rows in out.items()}


def part_paths(split: str, part: int, dev_only: bool) -> dict[str, Path]:
    tag = "_dev" if dev_only else ""
    return {name: events.default_root() / f"{name}{tag}" / split / f"part-{int(part):03d}.parquet" for name in SCHEMAS}


def build_part(task: tuple) -> dict:
    split, part, force, dev_only = task
    files = part_paths(split, part, dev_only)
    for p in files.values():
        paths.assert_not_in_repo(p)
    if all(p.exists() for p in files.values()) and not force:
        return {"part": part, "status": "skipped", "rows": {n: pq.read_metadata(p).num_rows for n, p in files.items()},
                "seconds": 0.0}
    t0 = time.perf_counter()
    rows: dict[str, list[dict]] = {name: [] for name in SCHEMAS}
    n = 0
    for s in store.read_part(split, part):
        if dev_only and not splits.is_dev(split, s.shard):
            continue
        for name, new in scenario_rows(s).items():
            rows[name] += new
        n += 1
    tmps = {}
    for name, p in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmps[name] = p.with_name(p.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows[name], schema=SCHEMAS[name]), tmps[name], compression="zstd")
    for name, p in files.items():
        os.replace(tmps[name], p)
    return {"part": part, "status": "ok", "scenarios": n, "rows": {name: len(r) for name, r in rows.items()},
            "outcomes": dict(Counter(r["outcome"] for r in rows["attempts"])), "seconds": round(time.perf_counter() - t0, 1)}


def _safe(task: tuple) -> dict:
    try:
        return build_part(task)
    except Exception as exc:
        return {"part": task[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training_20s", choices=SPLITS)
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if paths.fast_budget_gb() < MIN_BUDGET_GB:
        raise SystemExit(f"less than {MIN_BUDGET_GB} GB left for {paths.FAST} (womdcut/paths.py)")
    ingest.lower_priority()
    parts = store.list_parts(a.split)
    if a.parts is not None:
        parts = [p for p in parts if p in set(a.parts)]
    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(parts) or 1))
    print(f"[{a.split}] {len(parts)} parts, {workers} workers, dev only: {a.dev_only} -> {events.default_root()}", flush=True)
    t0 = time.perf_counter()
    failed = 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_safe, [(a.split, p, a.force, a.dev_only) for p in parts]):
            if r["status"] == "failed":
                failed += 1
                print(f"[{a.split}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
            else:
                print(f"[{a.split}] part {r['part']:03d} {r['status']}: {r.get('scenarios', '-')} scenarios, "
                      f"{r['rows']['attempts']} attempts {r.get('outcomes', '')}, {r['rows']['records']} vehicles, "
                      f"{r['seconds']:.0f} s", flush=True)
    print(f"[{a.split}] done in {time.perf_counter() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":      # required: worker processes re-import this file (forkserver)
    raise SystemExit(main())
