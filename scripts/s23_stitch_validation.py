"""Stage 23: the 9.1 s windows of the validation split stitched into pseudo-segments, the store split validation_seg
(analysis plan, section 9; the rules are those of womdcut/stitch.py).

    python scripts/s23_stitch_validation.py [--parts 0-14] [--workers 3] [--force] [--report PATH]

1. Links: womdcut.stitch.groups over every window of the store split `validation`, written to stitch.links_path()
   (one row per window; the columns are documented in groups()).
2. Pseudo-segments, one task per part of `validation` (with --parts, those parts only): the kept groups whose anchor
   (role 2) lies in the part, by pseudo-segment uid, i.e. in the order of the anchors' rows. The windows of a group
   are loaded with womdcut.store.load_scenario, maps included: rule S11 takes the signal rows of the steps a window
   owns from that window's map, and the store cannot load those rows alone. stitch.stitch_windows makes the
   pseudo-segment, and womdcut.store.write_part writes the part's pseudo-segments as the part of the same number of
   validation_seg, so that every pseudo-segment lies in exactly one part, the one of its anchor. A group that raises
   stitch.StitchError is left out and counted by reason. A part of the run that holds no anchor of a kept group gets
   no part of validation_seg (an earlier one is deleted). Then womdcut.store.write_index('validation_seg') over every
   part on disk.
3. Report (JSON, counts only) to --report, written atomically and only by a run over every part of `validation` in
   which no part failed (otherwise the run says why and writes none), so that it describes the whole store:
     parts            the parts of `validation` that hold the anchor of a kept group (all stitched by this run)
     groups           the report of stitch.groups (every window of the split)
     stitch_errors    groups left out, by StitchError reason
     qa               the QA counts of stitch_windows summed over the stitched groups (same_map_ids: the number of
                      groups for which it holds)
     pseudo_segments  pseudo-segments in validation_seg (its index, every part on disk), by part ("NNN") and in total
     steps            those pseudo-segments by number of steps
     drives           womdcut.drives.summary of womdcut.drives.components('validation_seg') over every pseudo-segment on
                      disk (the split has no development subset: all are in the sample)
     provenance       the code of the run, taken before any work (provenance()): git HEAD, the code files that differ
                      from it or are untracked, the sha256 of womdcut/*.py and of the CODE scripts, library versions
Nothing is overwritten without --force: when the link table, the report, the index of validation_seg, a part of the
run or a derived part of the run (DERIVED: the tables that s20 and s22 build from the part of validation_seg of the
same number) exists, the run stops before any work. A run with --force first deletes the report and the derived
parts of the run, so that s20 and s22 must rebuild them from the new pseudo-segments. Locations come from the
environment (env.sh): WOMD_STORE_ROOT for the store, WOMD_FAST_ROOT for the link table and the derived tables. Lowest
CPU and I/O priority; one fresh worker process per part.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import subprocess
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from womdcut import drives, events, ingest, manifest, paths, stitch, store
from womdcut.scenario import ScenarioArrays

Group = tuple[list[int], list[int], list[int]]      # window uids, offsets and roles of one group, by offset
REPO = Path(__file__).resolve().parents[1]
DERIVED = ("events", "scenes", "opportunity", "opportunity_dev")    # tables of validation_seg built by s20 and s22
CODE = ("s20_events.py", "s22_opportunity.py", "s23_stitch_validation.py")    # scripts that build the sample's tables


def derived_parts(parts: list[int]) -> list[Path]:
    """The parts of the DERIVED tables of validation_seg for `parts`: events.default_root() / <table> /
    validation_seg / part-NNN.parquet."""
    root = events.default_root()
    return [root / table / stitch.SPLIT / f"part-{p:03d}.parquet" for p in parts for table in DERIVED]


def outputs(parts: list[int], report: Path) -> list[Path]:
    """Files a run over `parts` writes or makes stale: the link table, the report, the index and the parts of
    validation_seg, and the derived parts of `parts`."""
    files = [stitch.links_path(), report, store.index_path(stitch.SPLIT)]
    return (files + [store.part_path(stitch.SPLIT, p, kind) for p in parts for kind in ("tracks", "maps")]
            + derived_parts(parts))


def provenance(repo: Path = REPO) -> dict:
    """The code of a run from the git checkout `repo`: git_head (the commit of HEAD); changed (the files under
    scripts/ and womdcut/ and the top-level *.py files that differ from HEAD or are untracked, sorted); sha256 (of
    every womdcut/*.py file and of the CODE scripts, by path relative to repo); software (womdcut.manifest.software(),
    the library versions)."""
    def git(*args: str) -> list[str]:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout.splitlines()

    spec = ("--", "scripts", "womdcut", ":(glob)*.py")
    changed = git("diff", "--name-only", "HEAD", *spec) + git("ls-files", "--others", "--exclude-standard", *spec)
    files = sorted((repo / "womdcut").glob("*.py")) + [repo / "scripts" / name for name in CODE]
    return {"git_head": git("rev-parse", "HEAD")[0], "changed": sorted(set(changed)),
            "sha256": {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "software": manifest.software()}


def write_links(table: pd.DataFrame) -> None:
    """The table of stitch.groups to stitch.links_path(), atomically."""
    path = stitch.links_path()
    paths.assert_not_in_repo(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(pa.Table.from_pandas(table, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def tasks(table: pd.DataFrame, parts: list[int]) -> list[tuple[int, list[Group]]]:
    """(part, its kept groups by pseudo-segment uid) for every part of `parts` that holds the anchor of a kept group."""
    kept = table[table["kept"] & table["part"].isin(parts)].sort_values(["seg_uid", "offset"])
    out: dict[int, list[Group]] = {}
    for (part, _), g in kept.groupby(["part", "seg_uid"], sort=True):
        out.setdefault(int(part), []).append((g["window_uid"].tolist(), g["offset"].tolist(), g["role"].tolist()))
    return sorted(out.items())


def stitch_part(task: tuple[int, list[Group]]) -> dict:
    """Stitch the groups of one part and write them as that part of validation_seg. Returns {"part", "status",
    "pseudo_segments", "stitch_errors" (by reason), "qa" (summed), "seconds", "peak_rss_mb"}."""
    part, groups = task
    t0 = time.perf_counter()
    index = store.read_index(stitch.SOURCE)
    errors: Counter = Counter()
    qa: Counter = Counter()

    def pseudo_segments() -> Iterator[ScenarioArrays]:
        for uids, offsets, roles in groups:
            windows = [store.load_scenario(u, index=index) for u in uids]
            try:
                seg, counts = stitch.stitch_windows(windows, offsets, roles)
            except stitch.StitchError as exc:
                errors[exc.reason] += 1
                print(f"[{stitch.SPLIT}] part {part:03d}: windows {uids} left out ({exc})", flush=True)
                continue
            qa.update({k: int(v) for k, v in counts.items()})
            yield seg

    written = store.write_part(pseudo_segments(), stitch.SPLIT, part)
    return {"part": part, "status": "ok", "pseudo_segments": written["tracks_rows"], "stitch_errors": dict(errors),
            "qa": dict(qa), "seconds": round(time.perf_counter() - t0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}


def _run(task: tuple[int, list[Group]]) -> dict:
    try:
        return stitch_part(task)
    except Exception as exc:  # report and go on with the other parts
        return {"part": task[0], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def report(groups_report: dict, results: list[dict], code: dict) -> dict:
    """The report of the module docstring from the report of stitch.groups, the results of stitch_part for every part
    that holds the anchor of a kept group, the provenance of the run, and the index of validation_seg."""
    errors: Counter = Counter()
    qa: Counter = Counter()
    for r in results:
        errors.update(r["stitch_errors"])
        qa.update(r["qa"])
    index = store.read_index(stitch.SPLIT)
    by_part = Counter(index.column("part").to_pylist())
    steps = Counter(index.column("n_steps").to_pylist())
    d = drives.components(stitch.SPLIT)
    return {"parts": sorted(r["part"] for r in results), "groups": groups_report,
            "stitch_errors": dict(sorted(errors.items())), "qa": dict(sorted(qa.items())),
            "pseudo_segments": {"by_part": {f"{p:03d}": n for p, n in sorted(by_part.items())},
                                "total": index.num_rows},
            "steps": {str(n): steps[n] for n in sorted(steps)},
            "drives": drives.summary(d, np.ones(len(d), dtype=bool)), "provenance": code}


def write_report(res: dict, path: Path) -> None:
    """res as JSON to path, atomically: a failed write leaves no file of its own and the previous one as it was."""
    paths.assert_not_in_repo(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=1)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=ingest.parse_shard_spec, default=None, metavar="LIST", help="e.g. 0-14 or 0,3")
    ap.add_argument("--workers", type=int, default=ingest.DEFAULT_WORKERS)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    ap.add_argument("--report", type=Path, default=paths.RESULTS / "validation" / "stitch_report.json")
    a = ap.parse_args(argv)
    paths.assert_not_in_repo(a.report)                  # before --force deletes it
    ingest.lower_priority()
    every = store.list_parts(stitch.SOURCE)
    parts = every if a.parts is None else [p for p in every if p in set(a.parts)]
    existing = [str(p) for p in outputs(parts, a.report) if p.exists()]
    if existing and not a.force:
        print("refusing to overwrite without --force:", *existing, sep="\n  ", flush=True)
        return 2
    code = provenance()
    if a.force:
        stale = [p for p in (a.report, *derived_parts(parts)) if p.exists()]
        for p in stale:
            p.unlink()
        print(f"[{stitch.SPLIT}] --force: deleted {len(stale)} files, the report and the derived parts of the run "
              "(run s20 and s22 again)", flush=True)

    t0 = time.perf_counter()
    table, groups_report = stitch.groups(stitch.read_windows())
    write_links(table)
    todo = tasks(table, parts)
    print(f"[{stitch.SPLIT}] links: {groups_report['kept_windows']} of {groups_report['windows']} windows in "
          f"{int(table.loc[table['kept'], 'seg_uid'].nunique())} kept groups -> {stitch.links_path()} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    del table
    for p in sorted(set(parts) - {part for part, _ in todo}):       # no kept anchor in the part any more
        for kind in ("tracks", "maps"):
            store.part_path(stitch.SPLIT, p, kind).unlink(missing_ok=True)

    workers = max(1, min(a.workers, ingest.worker_count(a.workers, ingest.mem_available_gb()), len(todo) or 1))
    print(f"[{stitch.SPLIT}] {len(todo)} parts, {workers} workers -> {paths.STORE / stitch.SPLIT}", flush=True)
    results, failed = [], 0
    with mp.get_context("forkserver").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_run, todo):
            if r["status"] == "failed":
                failed += 1
                print(f"[{stitch.SPLIT}] part {r['part']:03d} FAILED: {r['error']}", flush=True)
                continue
            results.append(r)
            print(f"[{stitch.SPLIT}] part {r['part']:03d} ok: {r['pseudo_segments']} pseudo-segments, "
                  f"{sum(r['stitch_errors'].values())} groups left out, {r['seconds']:.0f} s, "
                  f"peak {r['peak_rss_mb']} MB", flush=True)
    if store.list_parts(stitch.SPLIT):
        store.write_index(stitch.SPLIT)
    if failed:
        print(f"[{stitch.SPLIT}] {failed} parts failed: no report", flush=True)
        return 1
    if parts != every:
        print(f"[{stitch.SPLIT}] the run covered parts {parts}, not every part of {stitch.SOURCE}: no report (it "
              "describes the whole store; run over every part to write it)", flush=True)
        return 0
    res = report(groups_report, results, code)
    write_report(res, a.report)
    print(json.dumps({k: res[k] for k in ("stitch_errors", "pseudo_segments", "steps", "drives")}, indent=1))
    print(f"[{stitch.SPLIT}] done in {time.perf_counter() - t0:.0f} s -> {a.report}", flush=True)
    return 0


if __name__ == "__main__":      # required: worker processes re-import this file (forkserver)
    raise SystemExit(main())
