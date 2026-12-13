"""Stage 21: car-following episodes of the 20 s segments, one output part per store part.

    python scripts/s21_following.py [--split training_20s] [--parts 0-9] [--workers 3] [--force]

For every scenario (misaligned ones skipped) the episodes of womdcut.following are written for three settings,
`config` = "main" (85 m, 5 m/s), "s45" (45 m, 5 m/s) and "v3" (85 m, 3 m/s), all with episodes of 3 s or more;
the literature's 10 s and 15 s minimum durations are filters on `duration`. Each episode also gets what happened
next, from the scenario's lane changes (womdcut.lanechange, followers from womdcut.gaps): the follower's first
valid lane change after the episode (`f_lc_after_s`, seconds after its end), whether the follower later cut in
directly in front of its former leader (`f_cut_in_front_of_leader`), and the leader's first lane change after
the episode (`l_lc_after_s`). Output: $WOMD_FAST_ROOT/derived/<run>/following/<split>/part-NNN.parquet.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import events, gaps, ingest, paths, splits, store
from womdcut import following as fo
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut.scenario import FLAG_LEN_MISMATCH, split_uid

CONFIGS = {"main": {"max_spacing": 85.0, "min_speed": 5.0}, "s45": {"max_spacing": 45.0, "min_speed": 5.0},
           "v3": {"max_spacing": 85.0, "min_speed": 3.0}}
MIN_DURATION = 3.0


def scenario_rows(s) -> list[dict]:
    if s.flags & FLAG_LEN_MISMATCH or s.map is None:
        return []
    k = km.smooth(s)
    g = lg.build(s.map)
    a = la.associate(s, g, k)
    fol = fo.leaders(s, g, k, a, max_spacing=max(c["max_spacing"] for c in CONFIGS.values()))
    changes = []
    for ev in lc.detect(s, g, k, a):
        if ev["valid"] and np.isfinite(ev["t_x"]):
            m = gaps.measure(s, g, k, a, ev, anchors=("t_x",))
            changes.append((ev["track_index"], ev["t_x"], m["lag_track"]))
    _, shard, _ = split_uid(s.uid)
    rows = []
    for name, cfg in CONFIGS.items():
        for e in fo.episodes(s, g, k, a, fol, min_duration=MIN_DURATION, **cfg):
            f, ld, t_end = e["follower_track"], e["leader_track"], e["t_end"]
            after_f = [tx for (c, tx, _) in changes if c == f and tx >= t_end - 0.2]
            after_l = [tx for (c, tx, _) in changes if c == ld and tx >= t_end - 0.2]
            e.update(uid=int(s.uid), scenario_id=s.scenario_id, shard=int(shard), dev=bool(splits.is_dev(s.split, shard)),
                     config=name, f_lc_after_s=(min(after_f) - t_end) if after_f else float("nan"),
                     l_lc_after_s=(min(after_l) - t_end) if after_l else float("nan"),
                     f_cut_in_front_of_leader=any(c == f and lag == ld and tx > t_end for (c, tx, lag) in changes))
            rows.append(e)
    return rows


def build_part(task: tuple) -> dict:
    split, part, force = task
    out = events.default_root() / "following" / split / f"part-{int(part):03d}.parquet"
    paths.assert_not_in_repo(out)
    if out.exists() and not force:
        return {"part": part, "status": "skipped", "episodes": pq.read_metadata(out).num_rows, "seconds": 0.0}
    t0 = time.perf_counter()
    rows: list[dict] = []
    n = 0
    for s in store.read_part(split, part):
        rows += scenario_rows(s)
        n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    table = pa.Table.from_pylist(rows) if rows else pa.table({"uid": pa.array([], type=pa.int64())})
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)
    return {"part": part, "status": "ok", "scenarios": n, "episodes": len(rows), "seconds": round(time.perf_counter() - t0, 1)}


def _safe(task: tuple) -> dict:
    try:
        return build_part(task)
    except Exception as exc:
        return {"part": task[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training_20s", choices=list(paths.SPLITS))
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    parts = store.list_parts(a.split)
    if a.parts is not None:
        parts = [p for p in parts if p in set(a.parts)]
    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(parts) or 1))
    print(f"[{a.split}] {len(parts)} parts, {workers} workers -> {events.default_root() / 'following'}", flush=True)
    t0 = time.perf_counter()
    failed = 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_safe, [(a.split, p, a.force) for p in parts]):
            if r["status"] == "failed":
                failed += 1
                print(f"[{a.split}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
            else:
                print(f"[{a.split}] part {r['part']:03d} {r['status']}: {r.get('scenarios', '-')} scenarios, "
                      f"{r['episodes']} episodes, {r['seconds']:.0f} s", flush=True)
    print(f"[{a.split}] done in {time.perf_counter() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
