"""Stage 30: candidates of the replica (map-free) cut-in detector on the 9.1 s windows.

    python scripts/s30_replica.py --split training [--parts 0-13] [--workers 3] [--force]
    python scripts/s30_replica.py --split training_20s --dev-only --min-run 0 --tag _dev    # for the reconciliation

For every scenario that passes the conference paper's filter (SDC stored speed >= 5 m/s for >= 50 consecutive
steps) the candidate entries of womdcut.replica are written, for both frame axes, to
$WOMD_FAST_ROOT/derived/<run>/replica/<split>/part-NNN.parquet; the scenarios themselves (uid, shard, filter,
the SDC's object id and the mined objects_of_interest) go to .../replica_scenes/<split>/part-NNN.parquet.
Lowest priority.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import events, ingest, paths, replica, splits, store
from womdcut.scenario import FLAG_LEN_MISMATCH

MIN_RUN = 50    # steps of SDC speed >= 5 m/s


def part_paths(split: str, part: int, tag: str = "") -> tuple[Path, Path]:
    root = events.default_root()
    name = f"part-{int(part):03d}.parquet"
    return root / f"replica{tag}" / split / name, root / f"replica{tag}_scenes" / split / name


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def build_part(task: tuple) -> dict:
    split, part, force = task[:3]
    min_run, dev_only, tag = task[3:] if len(task) > 3 else (MIN_RUN, False, "")
    cand_path, scene_path = part_paths(split, part, tag)
    paths.assert_not_in_repo(cand_path)
    if not force and cand_path.exists() and scene_path.exists():
        return {"part": part, "status": "skipped", "scenarios": pq.read_metadata(scene_path).num_rows,
                "kept": -1, "candidates": pq.read_metadata(cand_path).num_rows, "seconds": 0.0}
    t0 = time.perf_counter()
    rows: list[dict] = []
    scenes: list[dict] = []
    for s in store.read_part(split, part, with_map=False):
        if dev_only and not splits.is_dev(split, s.shard):
            continue
        i = s.sdc_track_index
        run = 0
        if 0 <= i < s.n_tracks:
            v = np.hypot(s.vel[i, :, 0], s.vel[i, :, 1])
            run = _longest_run(s.valid[i] & (v >= 5.0))
        keep = run >= min_run and not (s.flags & FLAG_LEN_MISMATCH)
        n_before = len(rows)
        if keep:
            for axis in ("target", "sdc"):
                rows += replica.candidates(s, axis=axis, prefilter=True)
        ooi = [int(x) for x in s.objects_of_interest]
        scenes.append({"uid": int(s.uid), "shard": int(s.shard), "sdc_run_ge5": int(run), "kept": bool(keep),
                       "n_candidates": len(rows) - n_before, "n_steps": int(s.n_steps), "flags": int(s.flags),
                       "sdc_id": int(s.object_id[i]) if 0 <= i < s.n_tracks else -1,
                       "ooi_a": ooi[0] if len(ooi) > 0 else -1, "ooi_b": ooi[1] if len(ooi) > 1 else -1,
                       "n_ooi": len(ooi)})
    scene_path.unlink(missing_ok=True)
    _write(pa.Table.from_pylist(rows) if rows else pa.table({"uid": pa.array([], type=pa.int64())}), cand_path)
    _write(pa.Table.from_pylist(scenes), scene_path)
    return {"part": part, "status": "ok", "scenarios": len(scenes), "kept": int(sum(x["kept"] for x in scenes)),
            "candidates": len(rows), "seconds": round(time.perf_counter() - t0, 1)}


def _safe(task: tuple) -> dict:
    try:
        return build_part(task)
    except Exception as exc:
        return {"part": task[1], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training", choices=list(paths.SPLITS))
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--min-run", type=int, default=MIN_RUN, help="steps of SDC speed >= 5 m/s required (0: no filter)")
    ap.add_argument("--dev-only", action="store_true", help="only scenarios of the development shards")
    ap.add_argument("--tag", default="", help="suffix of the output folders, e.g. _dev")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    parts = store.list_parts(a.split)
    if a.parts is not None:
        parts = [p for p in parts if p in set(a.parts)]
    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(parts) or 1))
    print(f"[{a.split}] {len(parts)} parts, {workers} workers -> {events.default_root() / ('replica' + a.tag)}", flush=True)
    t0 = time.perf_counter()
    failed = 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(_safe, [(a.split, p, a.force, a.min_run, a.dev_only, a.tag) for p in parts]):
            if r["status"] == "failed":
                failed += 1
                print(f"[{a.split}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
            else:
                print(f"[{a.split}] part {r['part']:03d} {r['status']}: {r['scenarios']} scenarios, {r['kept']} pass "
                      f"the speed filter, {r['candidates']} candidate entries, {r['seconds']:.0f} s", flush=True)
    print(f"[{a.split}] done in {time.perf_counter() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
