"""Stage 60: nuPlan logs -> 20 s segments in the format of the Waymo store, split nuplan_seg (rules: womdcut/nuplan.py).

    python scripts/s60_nuplan_ingest.py --archive mini [--logs REGEX] [--parts 0-7] [--workers 1] [--force] [--list]
                                        [--margin 200] [--connector-neighbours] [--root DIR] [--source PATH] [--tmp DIR]

Reads $WOMD_DATA_ROOT/raw/nuplan_v1_1/nuplan-v1.1_<archive>.zip and nuplan-maps-v1.1.zip next to it. Nothing is downloaded.
One log database at a time is extracted to --tmp (default $WOMD_FAST_ROOT/external/nuplan/tmp) and deleted once it has been
read. For an archive that is fetched log by log, --source names the directory of scripts/s59_nuplan_fetch.py (databases and
the listing zipdir_<archive>.json); its files are used in place and not deleted. A part whose logs are not all there is not
started. --list prints the logs of the chosen parts (one line per part: number, bytes, names with commas, as s59 --logs takes
them) and stops. For val (parts 100-272; test: 300-468), one part at a time:

    python scripts/s59_nuplan_fetch.py --split val --out DIR --list > /dev/null            # writes DIR/zipdir_val.json
    for p in $(seq 100 272); do
      logs=$(python scripts/s60_nuplan_ingest.py --archive val --source DIR --parts $p --list | cut -d' ' -f3)
      python scripts/s59_nuplan_fetch.py --split val --out DIR --logs "$logs" &&
      python scripts/s60_nuplan_ingest.py --archive val --source DIR --parts $p && rm DIR/*.db || break
    done

Writes under --root (default $WOMD_DATA_ROOT/external/nuplan):
    maps/<map_version>.npz                     lanes and connectors of a city (nuplan.save_city), made once
    store/nuplan_seg/{tracks,maps}/part-NNN.parquet      one part per LOGS_PER_PART consecutive logs of the archive
    store/index/nuplan_seg.parquet             womdcut.store index over every part on disk
    links/segments/part-NNN.parquet            one row per segment (nuplan.link_row): uid -> archive, log, log token,
                                               drive, vehicle, city, date, segment number, start time
    links/tracks/part-NNN.parquet              one row per vehicle track (nuplan.track_rows): object id -> track token
    links/nuplan_seg.parquet                   links/segments of every part on disk
    logs/part-NNN.json                         what the part was made from: settings, one entry per log with its counts,
                                               run time and peak memory

--logs keeps the logs whose name matches the regular expression, --parts those of the listed parts; the scenario keys do not
depend on either. --connector-neighbours turns on rule M5 of womdcut/nuplan.py and goes with a --root of its own: only the
segments' maps differ. Resumable: a part whose log file describes the same logs and settings (adapter version, options, list of
all logs of the archive) and whose files are on disk is skipped. A part that holds logs which the request leaves out, or was
made with other settings, is only replaced with --force. A part is written in one piece or not at all; one that fails is
reported and the others go on (exit status 1).

s20 and s22 read this store with WOMD_STORE_ROOT=<root>/store and write their tables under WOMD_FAST_ROOT/derived. Lowest
CPU and I/O priority; one fresh worker process per part.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import ingest, nuplan, paths, store
from womdcut.scenario import ScenarioArrays

RAW = paths.DATA / "raw" / "nuplan_v1_1"
MAPS_ZIP = "nuplan-maps-v1.1.zip"
SEGMENTS = pa.schema([("uid", pa.uint32()), ("scenario_id", pa.string()), ("archive", pa.string()), ("log", pa.string()),
                      ("log_token", pa.string()), ("drive", pa.string()), ("vehicle", pa.string()), ("city", pa.string()),
                      ("date", pa.string()), ("segment", pa.int32()), ("stretch", pa.int32()), ("start_us", pa.int64()),
                      ("duration_s", pa.float64()), ("n_steps", pa.int32())])            # nuplan.link_row
TRACKS = pa.schema([("archive", pa.string()), ("log", pa.string()), ("object_id", pa.int32()), ("track_token", pa.string()),
                    ("length", pa.float64()), ("width", pa.float64()), ("height", pa.float64())])      # nuplan.track_rows


def _peak_mb(reset: bool = False) -> float:
    """Peak resident memory (MiB) of this process since the last reset (Linux; 0 where /proc is missing)."""
    try:
        with open("/proc/self/status") as fh:
            peak = next(int(line.split()[1]) / 1024 for line in fh if line.startswith("VmHWM"))
        if reset:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
        return round(peak, 1)
    except (OSError, StopIteration):
        return 0.0


def _write_table(rows: list[dict], schema: pa.Schema, path: Path) -> None:
    if any(r.keys() != set(schema.names) for r in rows):
        raise ValueError(f"rows of {path.name} do not have the columns {schema.names}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def files_of(root: Path, part: int) -> dict[str, Path]:
    """The files of one part under `root`."""
    name = f"part-{part:03d}"
    return {"tracks": store.part_path(nuplan.SPLIT, part, "tracks", root / "store"),
            "maps": store.part_path(nuplan.SPLIT, part, "maps", root / "store"),
            "segments": root / "links" / "segments" / f"{name}.parquet",
            "track_tokens": root / "links" / "tracks" / f"{name}.parquet"}


def log_path(root: Path, part: int) -> Path:
    return root / "logs" / f"part-{part:03d}.json"


def read_part_log(root: Path, part: int) -> dict | None:
    """The log of a part on disk if it describes the files that are there, else None."""
    try:
        log = json.loads(log_path(root, part).read_text())
        if log["status"] != "ok" or any(p.stat().st_size != log["bytes"][k] for k, p in files_of(root, part).items()):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return log


def ensure_maps(root: Path, maps_zip: Path, tmp: Path) -> None:
    """maps/<map_version>.npz of every city of the maps archive that has none yet."""
    with zipfile.ZipFile(maps_zip) as z:
        members = {m.group(1): i.filename for i in z.infolist()
                   if (m := re.search(r"(?:^|/)([^/]+)/[^/]+/map\.gpkg$", i.filename))}
    for name, member in sorted(members.items()):
        out = root / "maps" / f"{name}.npz"
        if out.exists():
            nuplan.load_city(out)                  # refuses a file of another version of the adapter
            continue
        t0 = time.perf_counter()
        with nuplan.extracted(maps_zip, member, tmp / f"{name}.gpkg") as gpkg:
            city = nuplan.read_city(gpkg, name)
        nuplan.save_city(city, out)
        print(f"[maps] {name}: {int((~city.connector).sum())} lanes, {int(city.connector.sum())} connectors -> {out} "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)


def build_part(task: dict) -> dict:
    """Convert the logs of one part. task: part, archive, source, logs [(name, slot, bytes)], settings, root, tmp.
    Returns the part's log (also written to logs/part-NNN.json, last of all files)."""
    part, root, tmp = task["part"], Path(task["root"]), Path(task["tmp"]) / f"part-{task['part']:03d}"
    settings, files = task["settings"], files_of(root, part)
    t_start = time.perf_counter()
    source = nuplan.Archive(task["source"])
    cities: dict[str, nuplan.CityMap] = {}
    segments: list[dict] = []
    tokens: list[dict] = []
    logs: list[dict] = []

    def scenarios() -> Iterator[ScenarioArrays]:
        for name, slot, size in task["logs"]:
            t0 = time.perf_counter()
            _peak_mb(reset=True)
            with source.log_file(name, tmp) as db:
                t1 = time.perf_counter()
                log = nuplan.read_log(db)
            t2 = time.perf_counter()
            if log.name != name:
                raise nuplan.NuPlanError(f"{name}.db holds the log {log.name}")
            if log.map_version not in cities:
                cities[log.map_version] = nuplan.load_city(root / "maps" / f"{log.map_version}.npz")
            for k in range(log.n_segments):
                yield nuplan.segment(log, k, cities[log.map_version], part, slot, settings["margin"],
                                     settings["connector_neighbours"])
                segments.append(nuplan.link_row(log, k, task["archive"], part, slot))
            tokens.extend(nuplan.track_rows(log, task["archive"]))
            logs.append({"log": name, "slot": slot, "bytes": size, "city": nuplan.CITIES.get(log.map_version, log.map_version),
                         **nuplan.time_summary(log), "vehicle_tracks": len(log.track_token), "boxes_10hz": int(log.boxes.size),
                         "extract_s": round(t1 - t0, 2), "read_s": round(t2 - t1, 2),
                         "total_s": round(time.perf_counter() - t0, 2), "peak_rss_mb": _peak_mb()})

    log_path(root, part).unlink(missing_ok=True)       # the part counts as done only once every file is written
    try:
        with contextlib.closing(scenarios()) as it:
            written = store.write_part(it, nuplan.SPLIT, part, root / "store")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _write_table(segments, SEGMENTS, files["segments"])
    _write_table(tokens, TRACKS, files["track_tokens"])
    res = {"status": "ok", "split": nuplan.SPLIT, "part": part, "archive": task["archive"], "settings": settings,
           "adapter_sha256": hashlib.sha256(Path(nuplan.__file__).read_bytes()).hexdigest(), "logs": logs,
           "segments": written["tracks_rows"], "bytes": {k: p.stat().st_size for k, p in files.items()},
           "seconds": round(time.perf_counter() - t_start, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = log_path(root, part)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_log = out.with_name(out.name + ".tmp")
    tmp_log.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp_log, out)
    return res


def _run(task: dict) -> dict:
    try:
        return build_part(task)
    except Exception as exc:  # report and go on with the other parts
        return {"status": "failed", "part": task["part"], "error": f"{type(exc).__name__}: {exc}"}


def chosen(a: argparse.Namespace, archive: nuplan.Archive) -> dict[int, list[tuple[str, int, int]]]:
    """part -> (log, slot, bytes) of the logs that --logs and --parts leave."""
    out: dict[int, list[tuple[str, int, int]]] = {}
    for name, (part, slot) in nuplan.log_slots(a.archive, archive.names()).items():
        if (a.logs is None or re.search(a.logs, name)) and (a.parts is None or part in a.parts):
            out.setdefault(part, []).append((name, slot, archive.size(name)))
    return dict(sorted(out.items()))


def plan(a: argparse.Namespace, archive: nuplan.Archive, settings: dict) -> tuple[list[dict], list[int], list[str]]:
    """(tasks, parts already complete, refusals) for the request."""
    tasks, done, refused = [], [], []
    for part, logs in chosen(a, archive).items():
        old = read_part_log(a.root, part)
        if old is not None and not a.force:
            held = [(d["log"], d["slot"], d["bytes"]) for d in old["logs"]]
            if held == logs and old["settings"] == settings:
                done.append(part)
                continue
            if old["settings"] != settings or set(held) - set(logs):
                refused.append(f"part {part:03d} on disk was made with other settings or holds logs that this request leaves "
                               "out; use --force to replace it")
                continue
        absent = [name for name, *_ in logs if not archive.at_hand(name)]
        if absent:
            refused.append(f"part {part:03d} not started: {len(absent)} of its {len(logs)} logs are not in {archive.path}, "
                           f"e.g. {absent[0]}")
            continue
        tasks.append({"part": part, "archive": a.archive, "source": str(archive.path), "logs": logs, "settings": settings,
                      "root": str(a.root), "tmp": str(a.tmp)})
    return tasks, done, refused


def write_links(root: Path) -> int:
    """links/nuplan_seg.parquet from the parts of links/segments; returns its number of rows."""
    parts = sorted((root / "links" / "segments").glob("part-*.parquet"))
    table = pa.concat_tables([pq.read_table(p) for p in parts])
    out = root / "links" / f"{nuplan.SPLIT}.parquet"
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)
    return table.num_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", required=True, choices=list(nuplan.ARCHIVE_PARTS))
    ap.add_argument("--logs", default=None, metavar="REGEX", help="only logs whose name matches")
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST", help="e.g. 0-7 or 100,103")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="convert parts again that are complete or differ")
    ap.add_argument("--list", action="store_true", help="print the logs of the chosen parts and stop")
    ap.add_argument("--margin", type=float, default=nuplan.MAP_MARGIN, help="m, reach of the map around the ego's path")
    ap.add_argument("--connector-neighbours", action="store_true", help="rule M5: connectors like WOMD's lanes in junctions")
    ap.add_argument("--root", type=Path, default=paths.DATA / "external" / "nuplan")
    ap.add_argument("--source", type=Path, default=None, help="the archive: its zip, or the output directory of s59")
    ap.add_argument("--maps", type=Path, default=RAW / MAPS_ZIP, help="the maps archive")
    ap.add_argument("--tmp", type=Path, default=paths.FAST / "external" / "nuplan" / "tmp")
    a = ap.parse_args(argv)
    for p in (a.root, a.tmp):
        paths.assert_not_in_repo(p)
    archive = nuplan.Archive(a.source if a.source is not None else RAW / f"nuplan-v1.1_{a.archive}.zip")
    if a.list:
        for part, logs in chosen(a, archive).items():
            print(part, sum(size for *_, size in logs), ",".join(name for name, *_ in logs))
        return 0
    ingest.lower_priority()
    settings = {"adapter_version": nuplan.ADAPTER_VERSION, "margin": a.margin,
                "connector_neighbours": a.connector_neighbours, "archive_logs": len(archive.names()),
                "archive_logs_sha256": hashlib.sha256("\n".join(archive.names()).encode()).hexdigest()}
    tag, t0 = f"[{nuplan.SPLIT}/{a.archive}]", time.perf_counter()
    tasks, done, refused = plan(a, archive, settings)
    for line in refused:
        print(f"{tag} {line}", flush=True)
    if done:
        print(f"{tag} already complete: {len(done)} parts", flush=True)
    failed = len(refused)
    if tasks:
        ensure_maps(a.root, a.maps, a.tmp)
        workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(tasks)))
        print(f"{tag} {len(tasks)} parts, {sum(len(t['logs']) for t in tasks)} logs, {workers} workers -> {a.root}", flush=True)
        with mp.get_context("forkserver").Pool(workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_run, tasks):
                if r["status"] == "failed":
                    failed += 1
                    print(f"{tag} part {r['part']:03d} FAILED: {r['error']}", flush=True)
                    continue
                print(f"{tag} part {r['part']:03d} ok: {len(r['logs'])} logs, {r['segments']} segments, "
                      f"{sum(r['bytes'].values()) / 1e6:.0f} MB, {r['seconds']:.0f} s, "
                      f"peak {max((d['peak_rss_mb'] for d in r['logs']), default=0):.0f} MB", flush=True)
    if store.list_parts(nuplan.SPLIT, a.root / "store"):
        store.write_index(nuplan.SPLIT, a.root / "store")
        print(f"{tag} index and links: {write_links(a.root)} segments", flush=True)
    print(f"{tag} done in {time.perf_counter() - t0:.0f} s, {failed} parts failed or refused", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":      # required: worker processes re-import this file (forkserver)
    raise SystemExit(main())
