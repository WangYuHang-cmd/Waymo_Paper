"""Stage 20: lane-change events with followers, leaders and gaps, one output part per store part.

    python scripts/s20_events.py --split training_20s                # every store part
    python scripts/s20_events.py --split training_20s --parts 0-4 --workers 2 --force

Writes $WOMD_FAST_ROOT/derived/<run>/events/<split>/part-NNN.parquet and .../scenes/<split>/part-NNN.parquet
(see womdcut/events.py). Runs at the lowest CPU and I/O priority; parts that are done are skipped unless
--force is given.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time

from womdcut import events, ingest, paths, store


def _run(task: tuple) -> dict:
    split, part, force = task
    try:
        return events.build_part(split, part, force=force)
    except Exception as exc:  # report and go on with the other parts
        return {"split": split, "part": part, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=[*paths.SPLITS, *paths.DERIVED_SPLITS, *paths.EXTERNAL_SPLITS])
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST", help="e.g. 0-9 or 0,3")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    parts = store.list_parts(a.split)
    if a.parts is not None:
        parts = [p for p in parts if p in set(a.parts)]
    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(parts) or 1))
    print(f"[{a.split}] {len(parts)} parts, {workers} workers -> {events.default_root()}", flush=True)
    t0 = time.perf_counter()
    failed = 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_run, [(a.split, p, a.force) for p in parts]):
            if r["status"] == "failed":
                failed += 1
                print(f"[{a.split}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
            else:
                print(f"[{a.split}] part {r['part']:03d} {r['status']}: {r['scenarios']} scenarios, "
                      f"{r['events']} lane changes ({r['valid']} valid), {r['seconds']:.0f} s", flush=True)
    print(f"[{a.split}] done in {time.perf_counter() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":      # required: worker processes re-import this file (forkserver)
    raise SystemExit(main())
