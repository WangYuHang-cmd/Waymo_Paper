"""Stage 10: parse raw WOMD shards into the compact store, one store part per 10 consecutive shards.

    python scripts/s10_parse.py --split training_20s                 # every part whose shards are all on disk
    python scripts/s10_parse.py --split training --shards 0-19       # these shards only (also 0,3,7)
    python scripts/s10_parse.py --split validation --workers 2 --no-map --force

Runs at the lowest CPU and I/O priority. Resumable: parts whose output is complete are skipped unless --force
is given; a part on disk is never replaced by one made from fewer of its shards unless --force is given. Only shards that are on disk
with the size of the cached remote manifest are read; nothing is downloaded. One JSON log per part is written
to $WOMD_DATA_ROOT/logs/ingest/<split>/. The exit status is 1 if a part failed.
"""
from __future__ import annotations

import argparse
import signal
import sys

from womdcut import ingest, paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=list(paths.SPLITS))
    ap.add_argument("--shards", type=ingest.parse_shard_spec, default=None, metavar="LIST",
                    help="shard indices, e.g. 0-19 or 0,3,7 (default: every part whose shards in scope are all on disk)")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS,
                    help=f"worker processes; fewer are used when memory is short (default {ingest.DEFAULT_WORKERS})")
    ap.add_argument("--no-map", action="store_true", help="skip map features and traffic signals")
    ap.add_argument("--force", action="store_true", help="re-ingest parts whose output is complete")
    a = ap.parse_args(argv)
    # `kill <pid>` then ends the run like Ctrl-C does: the worker processes are stopped as well.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    ingest.lower_priority()          # nice 19 and idle I/O, inherited by the workers
    out = ingest.run_ingest(a.split, a.shards, workers=a.workers, with_map=not a.no_map, force=a.force)
    return 1 if out["n_failed"] else 0


if __name__ == "__main__":      # required: worker processes re-import this file (forkserver)
    raise SystemExit(main())
