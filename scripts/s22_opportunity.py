"""Stage 22: opportunity (risk-set) table for cut-ins, one output part per store part.

    python scripts/s22_opportunity.py --split training_20s [--dev-only] [--parts 0-9] [--workers 3] [--force]
                                      [--keep-other 1.0]

Rows of womdcut.opportunity for every scenario (misaligned ones skipped), with uid, shard and dev added. The analysis
table is the full risk set (--keep-other 1.0, every row weight 1): a Mantel-Haenszel odds ratio computed from rows
sampled with weights is biased in sparse strata (pre-freeze review, 2026-12-14), so no row is sampled away.
Output: $WOMD_FAST_ROOT/derived/<run>/opportunity<_dev>/<split>/part-NNN.parquet. Lowest priority.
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
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import opportunity as op
from womdcut.scenario import FLAG_LEN_MISMATCH, split_uid


def scenario_rows(s, keep_other: float = 1.0) -> list[dict]:
    if s.flags & FLAG_LEN_MISMATCH or s.map is None:
        return []
    k = km.smooth(s)
    g = lg.build(s.map)
    a = la.associate(s, g, k)
    changes = []
    for ev in lc.detect(s, g, k, a):
        if ev["valid"] and np.isfinite(ev["t_x"]):
            ev["lag_track"] = gaps.measure(s, g, k, a, ev, anchors=("t_x",))["lag_track"]
            changes.append(ev)
    _, shard, _ = split_uid(s.uid)
    out = op.rows(s, g, k, a, changes, keep_other=keep_other)
    for r in out:
        r.update(uid=int(s.uid), shard=int(shard), dev=bool(splits.is_dev(s.split, shard)))
    return out


def build_part(task: tuple) -> dict:
    split, part, force, dev_only, keep_other = task
    tag = "_dev" if dev_only else ""
    out = events.default_root() / f"opportunity{tag}" / split / f"part-{int(part):03d}.parquet"
    paths.assert_not_in_repo(out)
    if out.exists() and not force:
        return {"part": part, "status": "skipped", "rows": pq.read_metadata(out).num_rows, "seconds": 0.0}
    t0 = time.perf_counter()
    rows: list[dict] = []
    n = 0
    for s in store.read_part(split, part):
        if dev_only and not splits.is_dev(split, s.shard):
            continue
        rows += scenario_rows(s, keep_other)
        n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({"uid": pa.array([], type=pa.int64())}), tmp, compression="zstd")
    os.replace(tmp, out)
    return {"part": part, "status": "ok", "scenarios": n, "rows": len(rows), "seconds": round(time.perf_counter() - t0, 1)}


def _safe(task: tuple) -> dict:
    try:
        return build_part(task)
    except Exception as exc:
        return {"part": task[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training_20s", choices=[*paths.SPLITS, *paths.DERIVED_SPLITS, *paths.EXTERNAL_SPLITS])
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-other", type=float, default=1.0)
    a = ap.parse_args(argv)
    ingest.lower_priority()
    parts = store.list_parts(a.split)
    if a.parts is not None:
        parts = [p for p in parts if p in set(a.parts)]
    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(parts) or 1))
    print(f"[{a.split}] {len(parts)} parts, {workers} workers, dev only: {a.dev_only}, keep other: {a.keep_other}", flush=True)
    t0 = time.perf_counter()
    failed = 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_safe, [(a.split, p, a.force, a.dev_only, a.keep_other) for p in parts]):
            if r["status"] == "failed":
                failed += 1
                print(f"[{a.split}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
            else:
                print(f"[{a.split}] part {r['part']:03d} {r['status']}: {r.get('scenarios', '-')} scenarios, {r['rows']} rows, "
                      f"{r['seconds']:.0f} s", flush=True)
    print(f"[{a.split}] done in {time.perf_counter() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
