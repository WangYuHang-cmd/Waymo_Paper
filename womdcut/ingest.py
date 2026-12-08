"""Raw WOMD shards -> compact store (stage s10) and the store index (stage s11).

    <raw>/<split>/<split>.tfrecord-XXXXX-of-YYYYY     raw shards (womdcut.tfrecord)
        | parse_scenario (womdcut.proto_io), one record = one scenario
    <store>/<split>/{tracks,maps}/part-NNN.parquet    one part per 10 consecutive shards (womdcut.store)
    <logs>/ingest/<split>/part-NNN.json               what the part on disk was made from

Conventions
- Shard index: the XXXXX of the file name. Part number: shard index // SHARDS_PER_PART. Record index `rec`:
  0-based position of the record inside its shard. Together with the split they give the scenario key
  (womdcut.scenario.make_uid). Rows of a part are ordered by (shard index, rec).
- A part is written in one piece or not at all: the store writes temporary files and renames them, and any
  error (damaged shard, unparsable record, scenario violating the contract) aborts the part before the rename.
- `part-NNN.json` always describes the output that is on disk; it is written after the output and is the
  record of completeness. A failed attempt writes `part-NNN.error.json` instead and leaves an earlier output
  and its log untouched.
- Memory figures called GB here are GiB (2**30 bytes), as in /proc/meminfo; file sizes are bytes.
"""
from __future__ import annotations

import contextlib
import csv
import fcntl
import json
import math
import multiprocessing as mp
import os
import re
import resource
import shutil
import signal
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from multiprocessing import connection as mp_connection
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import paths, scenario, store
from womdcut.download import SCOPE
from womdcut.proto_io import parse_scenario
from womdcut.scenario import ScenarioArrays
from womdcut.tfrecord import iter_records

__all__ = ["IngestError", "ingest_part", "mem_available_gb", "parse_shard_spec", "plan_parts", "run_ingest",
           "worker_count", "write_split_index"]

SHARDS_PER_PART = 10
MAX_TASKS_PER_CHILD = 2    # parts a worker process ingests before it is replaced by a fresh one
MEM_RESERVE_GB = 3.0       # memory left to the rest of the machine when the number of workers is chosen
MEM_PER_WORKER_GB = 1.2    # budget of one worker
MEM_PAUSE_GB = 2.5         # no new part is started while MemAvailable is below this
_POLL_S = 2.0              # s, how often the parent looks at memory while it waits
STORE_RAW_RATIO = 0.3      # store bytes per raw byte assumed before any part of the split has been written
DEFAULT_WORKERS = 3        # the workstation is shared with projects that take precedence

# name -> bit of every FLAG_* constant of the contract, in definition order
FLAG_BITS = {name[5:].lower(): value for name, value in vars(scenario).items() if name.startswith("FLAG_")}


class IngestError(RuntimeError):
    """A part could not be ingested and nothing was written for it. The message names split, part and shard."""


# ---- small helpers ----------------------------------------------------------------------------

def shard_index(name: str, split: str) -> tuple[int, int] | None:
    """(shard index, number of shards of the split) of a file named `<split>.tfrecord-XXXXX-of-YYYYY`, else None."""
    m = re.fullmatch(re.escape(split) + r"\.tfrecord-(\d{5})-of-(\d{5})", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_shard_spec(text: str) -> list[int]:
    """Shard indices of a command-line list such as "0-19", "0,3,7" or "0-4,10-14" (ranges are inclusive).

    Returns the distinct indices in ascending order; ValueError for anything else.
    """
    out: set[int] = set()
    for item in text.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", item)
        if not m:
            raise ValueError(f"not a shard list: {text!r} (expected e.g. 0-19 or 0,3,7)")
        first = int(m.group(1))
        last = first if m.group(2) is None else int(m.group(2))
        if last < first:
            raise ValueError(f"descending shard range {item.strip()!r} in {text!r}")
        out.update(range(first, last + 1))
    return sorted(out)


def mem_available_gb() -> float:
    """MemAvailable of /proc/meminfo in GiB; +inf where that file cannot be read (not Linux)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20   # the file gives kiB
    except (OSError, ValueError, IndexError):
        pass
    return math.inf


def lower_priority() -> None:
    """Lowest CPU priority (nice 19) and the idle I/O class for this process and for every worker it starts
    afterwards (both settings are inherited). The workstation is shared with jobs that take precedence."""
    try:
        os.nice(19 - os.nice(0))
    except OSError as exc:
        print(f"warning: CPU priority unchanged ({exc})", flush=True)
    try:
        import psutil

        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception as exc:   # psutil missing, or no I/O classes on this platform
        print(f"warning: I/O priority unchanged ({exc})", flush=True)


def worker_count(requested: int, mem_gb: float) -> int:
    """Number of worker processes: max(1, min(requested, floor((mem_gb - 3) / 1.2))), mem_gb = MemAvailable."""
    if math.isinf(mem_gb):
        return max(1, int(requested))
    return max(1, min(int(requested), math.floor((mem_gb - MEM_RESERVE_GB) / MEM_PER_WORKER_GB)))


def _log_path(split: str, part: int, log_dir: Path | None) -> Path:
    base = Path(log_dir) if log_dir is not None else paths.LOGS / "ingest"
    return base / split / f"part-{int(part):03d}.json"


def _write_json(path: Path, obj: dict) -> None:
    """Atomic: the file either has its old content or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def _ranges(numbers: Iterable[int]) -> str:
    """Compact text of a set of integers: "0-3, 7, 9-12"."""
    out: list[str] = []
    nums = sorted(set(numbers))
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


# ---- one part ---------------------------------------------------------------------------------

def _refuse_to_drop_shards(log_path: Path, requested: list[int], split: str, part: int) -> None:
    """IngestError if the part on disk was written from shards that this request leaves out.

    Replacing such a part would silently drop the scenarios of those shards (for example after
    `s10_parse.py --shards 3` on a complete part 0); force=True does it on purpose.
    """
    try:
        with open(log_path) as fh:
            log = json.load(fh)
        held = {int(d["shard"]) for d in log["shards"]} if log.get("status") == "ok" else set()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):   # no or unreadable log: nothing to protect
        return
    dropped = held - set(requested)
    if dropped:
        raise IngestError(f"{split} part {part:03d} on disk holds shards {_ranges(dropped)} that this request leaves "
                          f"out; use force=True (--force) to replace it with shards {_ranges(requested)} only")


class _Counters:
    """Filled by _scenarios while store.write_part consumes it."""

    def __init__(self) -> None:
        self.records: list[int] = []                 # records read from each finished shard, in shard order
        self.flags = dict.fromkeys(FLAG_BITS, 0)     # scenarios carrying each flag bit
        self.n_flagged = 0                           # scenarios with any flag bit
        self.shard: int | None = None                # shard being read (None before the first, after the last)
        self.path: Path | None = None
        self.rec = 0                                 # index of the record being read = records already parsed


def _scenarios(split: str, shards: list[tuple[int, Path]], with_map: bool, c: _Counters) -> Iterator[ScenarioArrays]:
    """Every scenario of `shards`, in (shard index, record index) order; one record in memory at a time."""
    for shard, path in shards:
        c.shard, c.path, c.rec = shard, path, 0
        for data in iter_records(path):
            s = parse_scenario(data, split, shard, c.rec, with_map=with_map)
            for name, bit in FLAG_BITS.items():
                if s.flags & bit:
                    c.flags[name] += 1
            c.n_flagged += s.flags != 0
            c.rec += 1
            yield s
        c.records.append(c.rec)
    c.shard, c.path, c.rec = None, None, 0


def _part_shards(split: str, part: int, shard_paths: Iterable[str | os.PathLike[str]]) -> list[tuple[int, Path]]:
    """(shard index, path) in ascending index order; ValueError unless every file name belongs to this part."""
    if split not in scenario.SPLIT_CODES:
        raise ValueError(f"unknown split {split!r}")
    by_index: dict[int, Path] = {}
    for p in map(Path, shard_paths):
        found = shard_index(p.name, split)
        if found is None:
            raise ValueError(f"{p.name!r} is not a shard name of {split} (<split>.tfrecord-XXXXX-of-YYYYY)")
        index = found[0]
        if index // SHARDS_PER_PART != part:
            raise ValueError(f"shard {index} ({p.name}) belongs to part {index // SHARDS_PER_PART}, not {part}")
        if index in by_index:
            raise ValueError(f"shard {index} of {split} is given twice: {by_index[index]} and {p}")
        by_index[index] = p
    if not by_index:
        raise ValueError(f"no shards given for part {part} of {split}")
    return sorted(by_index.items())


def _inputs_key(inputs: list[dict]) -> list[tuple]:
    return [(d["shard"], d["name"], d["bytes"]) for d in inputs]


def _complete(log_path: Path, inputs: list[dict], with_map: bool, tracks_path: Path, maps_path: Path) -> dict | None:
    """The log of the part's existing output if that output is complete for this request, else None.

    Complete means: the log reports success for exactly these shards (index, name, size in bytes), it covers
    maps when they are requested, and the files on disk are the ones the log describes (existence, size and
    row count; a maps file exists if and only if the log has one).
    """
    try:
        with open(log_path) as fh:
            log = json.load(fh)
        if log["status"] != "ok" or _inputs_key(log["shards"]) != _inputs_key(inputs):
            return None
        if (with_map and not log["has_maps"]) or bool(log["has_maps"]) != maps_path.exists():
            return None
        files = [(tracks_path, log["tracks_bytes"])] + ([(maps_path, log["maps_bytes"])] if log["has_maps"] else [])
        for path, size in files:
            if path.stat().st_size != size or pq.read_metadata(path).num_rows != log["scenarios_written"]:
                return None
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException):   # no or unreadable log / part file
        return None
    return log


def _same_uids(tracks_path: Path, maps_path: Path) -> bool:
    """True if the maps file is row-aligned with the tracks file (same uid in every row)."""
    try:
        tracks = pq.read_table(tracks_path, columns=["uid"]).column("uid").to_numpy()
        maps = pq.read_table(maps_path, columns=["uid"]).column("uid").to_numpy()
    except (OSError, ValueError, KeyError, pa.ArrowException):
        return False
    return tracks.shape == maps.shape and bool((tracks == maps).all())


@contextlib.contextmanager
def _part_lock(log_path: Path) -> Iterator[None]:
    """Exclusive advisory lock of one part (`part-NNN.lock` next to its log), held while the part is written.

    IngestError if another process holds it. The kernel releases the lock when the holder exits, however it
    exits. On a file system without flock the part runs unprotected.
    """
    lock_path = log_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise IngestError(f"{lock_path.stem} of {lock_path.parent.name} is being ingested by another process "
                              f"(lock {lock_path})") from None
        except OSError:
            pass
        yield


def ingest_part(split: str, part: int, shard_paths: Iterable[str | os.PathLike[str]],
                store_root: Path | None = None, with_map: bool = True, force: bool = False, *,
                log_dir: Path | None = None) -> dict:
    """Parse the raw shards of one part and write them as one store part.

    split        name of the split; must be the prefix of every shard file name.
    part         part number; every shard index must satisfy index // 10 == part.
    shard_paths  raw TFRecord files named `<split>.tfrecord-XXXXX-of-YYYYY`, in any order. They need not be
                 all 10 shards of the part; the part then holds what is given.
    store_root   root of the compact store (default womdcut.paths.STORE).
    with_map     False skips map features and traffic signals; only the tracks file is written.
    force        True re-ingests even when the existing output is complete.
    log_dir      directory of the logs (default womdcut.paths.LOGS / "ingest").

    Scenario keys: record number r (0-based) of shard i becomes uid = make_uid(split, i, r); rows of the part
    are ordered by (i, r). Scenarios are streamed, so memory stays at one store row group (16 scenarios).

    Idempotent: when the part on disk was made from exactly these shards (same names and sizes) and has maps
    if `with_map`, nothing is read or written and the stored log is returned with status "skipped".
    Without `force`, a request that leaves out shards the part on disk was made from raises IngestError and
    changes nothing (replacing the part would drop their scenarios); the same or a larger set of shards is
    ingested as usual.
    All or nothing: a truncated or corrupted shard, an unparsable record or a scenario that violates the
    contract raises IngestError (the original exception is its __cause__) and no part file is created or
    changed; an output of an earlier successful run stays as it was, with its log.
    With with_map=False an existing maps file is kept if it is row-aligned with the new tracks file (same
    uids) and removed otherwise, because every reader rejects a maps file of other scenarios.

    Returns the log, a JSON-serialisable dict that is also written to `<log_dir>/<split>/part-NNN.json`:
      status ("ok" or "skipped"), split, part, with_map (argument of the run that wrote the output),
      has_maps (a maps file of these scenarios is on disk), stale_maps_removed,
      shards (list of {shard, name, bytes, records}), records_read, scenarios_written,
      flag_counts (scenarios carrying each FLAG_* bit, by lower-case name), n_flagged,
      bytes_in (raw shard files), bytes_out (files written by the run), tracks_bytes, maps_bytes (part files
      on disk), tracks_path, maps_path (None without maps), seconds (wall clock of the run),
      peak_rss_mb (peak resident memory, in MiB, of the process since it started: a worker ingests up to
      MAX_TASKS_PER_CHILD parts), finished (local time, ISO), log_path.
    A failure writes {status: "failed", error, ...} to `part-NNN.error.json`, removed by the next success.
    """
    part = int(part)
    shards = _part_shards(split, part, shard_paths)
    tracks_path = store.part_path(split, part, "tracks", store_root)
    maps_path = store.part_path(split, part, "maps", store_root)
    log_path = _log_path(split, part, log_dir)
    error_path = log_path.with_suffix(".error.json")
    t0 = time.perf_counter()
    counters = _Counters()
    with _part_lock(log_path):
        if not force:
            _refuse_to_drop_shards(log_path, [i for i, _ in shards], split, part)
        try:
            inputs = [{"shard": i, "name": p.name, "bytes": p.stat().st_size} for i, p in shards]
            if not force:
                done = _complete(log_path, inputs, with_map, tracks_path, maps_path)
                if done is not None:
                    return {**done, "status": "skipped"}
            with contextlib.closing(_scenarios(split, shards, with_map, counters)) as scenarios:
                info = store.write_part(scenarios, split, part, store_root)
            n_records = sum(counters.records)
            if info["tracks_rows"] != n_records:
                raise RuntimeError(f"{n_records} records read but {info['tracks_rows']} scenarios written")
            has_maps = info["maps_path"] is not None
            stale = False
            if not has_maps and maps_path.exists():      # left by an earlier run with maps
                has_maps = _same_uids(tracks_path, maps_path)
                if not has_maps:
                    maps_path.unlink()
                    stale = True
            log = {
                "status": "ok", "split": split, "part": part, "with_map": bool(with_map), "has_maps": has_maps,
                "stale_maps_removed": stale,
                "shards": [{**d, "records": n} for d, n in zip(inputs, counters.records, strict=True)],
                "records_read": n_records, "scenarios_written": info["tracks_rows"],
                "flag_counts": counters.flags, "n_flagged": int(counters.n_flagged),
                "bytes_in": sum(d["bytes"] for d in inputs),
                "bytes_out": info["tracks_bytes"] + info["maps_bytes"],
                "tracks_bytes": info["tracks_bytes"], "maps_bytes": maps_path.stat().st_size if has_maps else 0,
                "tracks_path": str(tracks_path), "maps_path": str(maps_path) if has_maps else None,
                "seconds": round(time.perf_counter() - t0, 3),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),   # kiB on Linux
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "log_path": str(log_path),
            }
            _write_json(log_path, log)
            error_path.unlink(missing_ok=True)
        except Exception as exc:
            where = "" if counters.path is None else f", shard {counters.shard:05d} ({counters.path}), record {counters.rec}"
            message = f"{split} part {part:03d}{where}: {type(exc).__name__}: {exc}"
            with contextlib.suppress(OSError):           # the log is secondary; report the real error
                _write_json(error_path, {
                    "status": "failed", "split": split, "part": part, "with_map": bool(with_map), "error": message,
                    "shards": [str(p) for _, p in shards], "records_read": sum(counters.records) + counters.rec,
                    "seconds": round(time.perf_counter() - t0, 3), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
            raise IngestError(message) from exc
    return log


# ---- which parts can be ingested ----------------------------------------------------------------

def _local_shards(split: str, raw_dir: Path) -> dict[int, tuple[Path, int, int]]:
    """Shard index -> (path, size in bytes, number of shards named in the file name) of the files in raw_dir."""
    out: dict[int, tuple[Path, int, int]] = {}
    if not raw_dir.is_dir():
        return out
    with os.scandir(raw_dir) as entries:
        for entry in entries:
            found = shard_index(entry.name, split)
            if found is None or not entry.is_file():
                continue
            index, total = found
            if index in out:
                raise ValueError(f"{raw_dir} holds two files for shard {index} of {split}: "
                                 f"{out[index][0].name} and {entry.name}")
            out[index] = (Path(entry.path), entry.stat().st_size, total)
    return out


def _manifest_shards(manifest: Path, split: str) -> dict[int, tuple[str, int]] | None:
    """Shard index -> (file name, size in bytes) from the cached remote listing; None if there is no such file."""
    if not manifest.is_file():
        return None
    out: dict[int, tuple[str, int]] = {}
    with open(manifest, newline="") as fh:
        for row in csv.reader(fh):                      # name (object path), size, crc32c
            if len(row) != 3 or not row[1].isdigit():
                continue
            name = row[0].rsplit("/", 1)[-1]
            found = shard_index(name, split)
            if found is not None:
                out[found[0]] = (name, int(row[1]))
    return out


def plan_parts(split: str, shard_ids: Iterable[int] | None = None, raw_dir: Path | None = None,
               manifest: Path | None = None) -> tuple[dict[int, list[Path]], dict[int, list[int]]]:
    """Decide from the files on disk which parts can be ingested. Nothing is fetched or written.

    raw_dir   directory of the split's shards (default womdcut.paths.RAW / split).
    manifest  cached remote listing with rows name,size,crc32c (default womdcut.paths.MANIFESTS /
              "remote_<split>.csv"); used only if the file exists.
    shard_ids explicit shard indices, or None for every shard in scope.

    A shard is usable when its file exists and, if there is a manifest, has the name and size listed there
    (a file that is still being downloaded is therefore not usable).
    Scope when shard_ids is None: the shards of the manifest, or without one the indices 0..Y-1 of the
    `-of-Y` in the local file names, limited to the first womdcut.download.SCOPE[split] when that is set.
    A part is then planned only if all its shards in scope are usable. With explicit shard_ids a part is
    planned with those of the listed shards that are usable.

    Returns (parts, missing):
      parts    part number -> paths of the shards to ingest, ascending shard index
      missing  part number -> wanted shard indices that are not usable (for an explicit list such a part can
               also be in `parts`)
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else paths.RAW / split
    manifest = Path(manifest) if manifest is not None else paths.MANIFESTS / f"remote_{split}.csv"
    local = _local_shards(split, raw_dir)
    listed = _manifest_shards(manifest, split)
    if listed is None:
        usable = {i: path for i, (path, _, _) in local.items()}
    else:
        usable = {i: path for i, (path, size, _) in local.items() if listed.get(i) == (path.name, size)}

    if shard_ids is not None:
        wanted = sorted({int(i) for i in shard_ids})
    else:
        if listed is not None:
            universe = sorted(listed)
        else:
            totals = {total for _, _, total in local.values()}
            if len(totals) > 1:
                raise ValueError(f"{raw_dir}: file names disagree on the number of shards of {split}: {sorted(totals)}")
            universe = list(range(totals.pop())) if totals else []
        limit = SCOPE.get(split)
        wanted = [i for i in universe if limit is None or i < limit]

    parts: dict[int, list[Path]] = {}
    missing: dict[int, list[int]] = {}
    for i in wanted:
        if i in usable:
            parts.setdefault(i // SHARDS_PER_PART, []).append(usable[i])
        else:
            missing.setdefault(i // SHARDS_PER_PART, []).append(i)
    if shard_ids is None:
        for part in missing:
            parts.pop(part, None)
    return dict(sorted(parts.items())), dict(sorted(missing.items()))


# ---- worker processes ---------------------------------------------------------------------------

def _run_part(task: dict) -> dict:
    """ingest_part(**task) in a worker; a failure comes back as {"status": "failed", "error": ...}."""
    try:
        return ingest_part(**task)
    except Exception as exc:
        error = str(exc) if isinstance(exc, IngestError) else f"{type(exc).__name__}: {exc}"
        return {"status": "failed", "split": task["split"], "part": task["part"], "error": error}


def _exit_on_signal(signum: int, frame) -> None:
    raise SystemExit(128 + signum)


def _worker_main(conn: mp_connection.Connection, func: Callable[[dict], dict]) -> None:
    """Body of a worker process: run up to MAX_TASKS_PER_CHILD tasks received over `conn`, one at a time."""
    # A terminated worker unwinds like an interrupted one, so the store removes its temporary files.
    signal.signal(signal.SIGTERM, _exit_on_signal)
    with conn:
        for _ in range(MAX_TASKS_PER_CHILD):
            try:
                task = conn.recv()
            except EOFError:        # the parent closed its end: no more work
                return
            conn.send(func(task))


class _Worker:
    """One worker process and the parent's end of its pipe."""

    def __init__(self, ctx: mp.context.BaseContext, func: Callable[[dict], dict]) -> None:
        self.conn, child_conn = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child_conn, func), daemon=True)
        self.proc.start()
        child_conn.close()          # the child holds the only other copy, so its death shows as EOF on self.conn
        self.task: dict | None = None
        self.n_done = 0

    def stop(self, kill: bool) -> None:
        self.conn.close()           # an idle worker sees EOF and returns
        if kill:
            self.proc.terminate()
        self.proc.join(10)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()


def _run_tasks(tasks: list[dict], n_workers: int, func: Callable[[dict], dict] = _run_part) -> Iterator[tuple[dict, dict]]:
    """Run func(task) for every task in worker processes and yield (task, result) as tasks finish.

    The workers are started with the forkserver method. There are at most n_workers of them, each runs one
    task at a time, and each is replaced by a fresh process after MAX_TASKS_PER_CHILD tasks (the behaviour of
    multiprocessing.Pool(n_workers, maxtasksperchild=2)). Unlike Pool, a worker that dies while it runs a task
    (for instance killed by the kernel for lack of memory) is noticed: its task yields the result
    {"status": "failed", "error": "worker process died ..."} and the remaining tasks go on.
    No task is started while MemAvailable is below MEM_PAUSE_GB; tasks that are running continue and workers
    without a task are released. Closing the generator early terminates the workers.
    `func` must be a module-level function and its results must be picklable.
    """
    ctx = mp.get_context("forkserver")
    todo = deque(tasks)
    idle: list[_Worker] = []
    busy: dict[mp_connection.Connection, _Worker] = {}
    paused = False
    try:
        while todo or busy:
            while todo and len(busy) < n_workers:
                mem = mem_available_gb()
                if mem < MEM_PAUSE_GB:
                    if not paused:
                        print(f"[ingest] MemAvailable {mem:.1f} GB is below {MEM_PAUSE_GB} GB: "
                              f"no new part is started until it recovers ({len(busy)} running)", flush=True)
                    paused = True
                    while idle:                 # their memory is of more use to the running parts
                        idle.pop().stop(kill=False)
                    break
                paused = False
                task = todo.popleft()
                worker = idle.pop() if idle else _Worker(ctx, func)
                try:
                    worker.conn.send(task)
                except OSError:             # an idle worker that died in the meantime
                    worker.stop(kill=True)
                    worker = _Worker(ctx, func)
                    worker.conn.send(task)
                worker.task = task
                busy[worker.conn] = worker
            if not busy:
                time.sleep(_POLL_S)
                continue
            for conn in mp_connection.wait(list(busy), timeout=_POLL_S):
                worker = busy.pop(conn)
                try:
                    result = conn.recv()
                except (EOFError, OSError):
                    worker.stop(kill=False)
                    result = {"status": "failed", "error": f"worker process died (exit code {worker.proc.exitcode}) "
                                                           "before it reported a result"}
                else:
                    worker.n_done += 1
                    if worker.n_done < MAX_TASKS_PER_CHILD:
                        idle.append(worker)
                    else:
                        worker.stop(kill=False)
                yield worker.task, result
    finally:
        for worker in idle:
            worker.stop(kill=False)
        for worker in busy.values():    # only when the caller stops early or an error ends the loop
            worker.stop(kill=True)


# ---- driver -------------------------------------------------------------------------------------

def _store_on_ssd(store_root: Path | None) -> bool:
    root = Path(store_root) if store_root is not None else paths.STORE
    try:
        root.resolve().relative_to(paths.FAST.resolve())
    except ValueError:
        return False
    return True


def _store_raw_ratio(split: str, log_dir: Path | None) -> float:
    """Store bytes per raw byte over the parts of `split` written so far (STORE_RAW_RATIO when there are none)."""
    out = raw = 0
    for path in _log_path(split, 0, log_dir).parent.glob("part-*.json"):
        if path.name.endswith(".error.json"):
            continue
        try:
            with open(path) as fh:
                log = json.load(fh)
            if log.get("status") == "ok":
                out, raw = out + int(log["bytes_out"]), raw + int(log["bytes_in"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out / raw if raw > 0 and out > 0 else STORE_RAW_RATIO


def _fit_ssd_budget(tasks: list[dict], split: str, store_root: Path | None,
                    log_dir: Path | None) -> tuple[list[dict], list[int]]:
    """When the store lies on the SSD (inside womdcut.paths.FAST), keep the tasks, in order, whose estimated
    output fits womdcut.paths.fast_budget_gb(); returns (tasks kept, part numbers left out). The estimate of a
    part is its raw bytes times the store/raw ratio of the parts already written."""
    if not tasks or not _store_on_ssd(store_root):
        return tasks, []
    ratio = _store_raw_ratio(split, log_dir)
    budget = paths.fast_budget_gb()
    kept: list[dict] = []
    left: list[int] = []
    used = 0.0
    for task in tasks:
        need = ratio * sum(Path(p).stat().st_size for p in task["shard_paths"]) / 1e9
        if not left and used + need <= budget:
            kept.append(task)
            used += need
        else:
            left.append(task["part"])
    return kept, left


def run_ingest(split: str, shard_ids: Iterable[int] | None = None, workers: int = DEFAULT_WORKERS, with_map: bool = True,
               force: bool = False, *, raw_dir: Path | None = None, store_root: Path | None = None,
               log_dir: Path | None = None, manifest: Path | None = None) -> dict:
    """Ingest every part of `split` that is ready (see plan_parts), in parallel, one task per part.

    shard_ids  explicit shard indices (parts are then ingested with whichever of them are usable), or None
               for all shards in scope (a part is then ingested only when all its shards are usable).
    workers    requested number of worker processes. The number used is
               W = max(1, min(workers, floor((MemAvailable_GB - 3) / 1.2))), at most the number of parts.
    with_map, force  as in ingest_part. Without `force`, parts whose output is complete are not started.
    raw_dir, store_root, log_dir, manifest  locations; the defaults are those of womdcut.paths (raw_dir is
               the directory that holds the shard files of this split).

    Prints one line per part that was run, and summary lines for parts that were complete or not ready.
    When the store lies on the SSD, parts whose estimated output does not fit womdcut.paths.fast_budget_gb()
    are not started (listed in "over_budget").
    Returns {"split", "workers", "seconds", "n_ok", "n_skipped", "n_failed", "parts": [the dict of
    ingest_part or {"status": "failed", "split", "part", "error"} for every planned part, by part number],
    "missing": {part: shard indices that are absent or have the wrong size}, "over_budget": [part numbers]}.
    """
    t0 = time.perf_counter()
    explicit = shard_ids is not None
    parts, missing = plan_parts(split, shard_ids, raw_dir, manifest)
    tag = f"[{split}]"
    if missing:
        blocked = sorted(set(missing) - set(parts))
        short = sorted(set(missing) & set(parts))
        if blocked:
            print(f"{tag} not ready (shards absent or of the wrong size): "
                  f"{len(blocked)} parts ({_ranges(blocked)})", flush=True)
        if short:
            print(f"{tag} ingested without their unusable shards "
                  f"({_ranges(i for p in short for i in missing[p])}): parts {_ranges(short)}", flush=True)

    results: dict[int, dict] = {}
    tasks: list[dict] = []
    for part, shard_paths in parts.items():
        if not force:
            inputs = [{"shard": shard_index(p.name, split)[0], "name": p.name, "bytes": p.stat().st_size}
                      for p in shard_paths]
            done = _complete(_log_path(split, part, log_dir), inputs, with_map,
                             store.part_path(split, part, "tracks", store_root),
                             store.part_path(split, part, "maps", store_root))
            if done is not None:
                results[part] = {**done, "status": "skipped"}
                continue
        tasks.append({"split": split, "part": part, "shard_paths": [str(p) for p in shard_paths],
                      "store_root": None if store_root is None else str(store_root), "with_map": with_map,
                      "force": force, "log_dir": None if log_dir is None else str(log_dir)})
    if results:
        print(f"{tag} already complete: {len(results)} parts ({_ranges(results)})", flush=True)
    tasks, over_budget = _fit_ssd_budget(tasks, split, store_root, log_dir)
    if over_budget:
        print(f"{tag} SSD budget exhausted: {len(over_budget)} parts not started ({_ranges(over_budget)}); free space "
              f"on the SSD or raise WOMD_FAST_CAP_GB, then run again", flush=True)

    mem = mem_available_gb()
    n_workers = min(worker_count(workers, mem), max(1, len(tasks)))
    scope = "listed shards" if explicit else "shards in scope"
    print(f"{tag} {len(tasks)} parts to ingest from the {scope}, {n_workers} workers "
          f"(requested {workers}, MemAvailable {mem:.1f} GB)", flush=True)

    n_run = 0
    with contextlib.closing(_run_tasks(tasks, n_workers)) as finished:
        for task, r in finished:
            part = task["part"]
            results[part] = r = {"split": split, "part": part, **r}
            n_run += 1
            head = f"{tag} part {part:03d} ({n_run}/{len(tasks)})"
            if r["status"] == "failed":
                print(f"{head} FAILED: {r['error']}", flush=True)
            else:
                print(f"{head} {r['status']}: {len(r['shards'])} shards, {r['scenarios_written']} scenarios, "
                      f"{r['bytes_in'] / 1e9:.2f} GB in, {r['bytes_out'] / 1e9:.2f} GB out, {r['seconds']:.0f} s, "
                      f"peak {r['peak_rss_mb']:.0f} MB, {r['n_flagged']} flagged", flush=True)

    counts = {status: sum(r["status"] == status for r in results.values()) for status in ("ok", "skipped", "failed")}
    seconds = time.perf_counter() - t0
    print(f"{tag} done in {seconds:.0f} s: {counts['ok']} ingested, {counts['skipped']} already complete, "
          f"{counts['failed']} failed" + (f", {len(set(missing) - set(parts))} not ready" if missing else ""),
          flush=True)
    return {"split": split, "workers": n_workers, "seconds": seconds, "n_ok": counts["ok"],
            "n_skipped": counts["skipped"], "n_failed": counts["failed"],
            "parts": [results[p] for p in sorted(results)], "missing": missing, "over_budget": over_budget}


# ---- index --------------------------------------------------------------------------------------

def write_split_index(split: str, store_root: Path | None = None, fast_dir: Path | None = None) -> dict:
    """Build `<store_root>/index/<split>.parquet` from the parts on disk and mirror it on the SSD.

    The copy goes to `fast_dir` (default womdcut.paths.FAST_STORE / "index") under the same file name when
    womdcut.paths.fast_ok allows the extra bytes. When it does not, an older copy there is removed, so that
    the SSD never holds an index that disagrees with the store.
    When the store itself lies on the SSD the two paths are the same file: nothing is copied or removed and
    `fast_path` is the index path.

    Returns {"split", "path", "fast_path" (None if not copied), "rows" (scenarios), "parts", "bytes"}.
    """
    path = store.write_index(split, store_root)
    index = store.read_index(split, store_root)
    size = path.stat().st_size
    fast_path = (Path(fast_dir) if fast_dir is not None else paths.FAST_STORE / "index") / path.name
    paths.assert_not_in_repo(fast_path)
    if fast_path.resolve() == path.resolve():     # the store itself is on the SSD: nothing to copy
        pass
    elif paths.fast_ok(size / 1e9):
        fast_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = fast_path.with_name(fast_path.name + ".tmp")
        try:
            shutil.copyfile(path, tmp)
            os.replace(tmp, fast_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    else:
        fast_path.unlink(missing_ok=True)
        fast_path = None
    return {"split": split, "path": str(path), "fast_path": None if fast_path is None else str(fast_path),
            "rows": index.num_rows, "parts": len(set(index.column("part").to_pylist())), "bytes": size}
