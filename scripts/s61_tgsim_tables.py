"""Stage 61: TGSIM highway sites -> normalised trajectory tables and road geometry (womdcut/tgsim.py).

    python scripts/s61_tgsim_tables.py [--sites 6a6e-vfvi 7zjf-a4zf ...] [--force]

Reads the released files <data>/external/tgsim/<site>.csv (US DOT, public domain) and writes, per site,
    <fast>/external/tgsim/parquet/<site>.parquet         one row per run, vehicle and 0.1 s step (womdcut.tgsim.COLUMNS)
    <fast>/external/tgsim/parquet/<site>_road.parquet    reference line and lane centrelines of every run, and how far its
                                                         positions spread about them
    <fast>/external/tgsim/parquet/<site>_counts.json     rows read, dropped and marked; per run the lanes, how well fixed
                                                         lanes describe the positions (tgsim.lateral_quality), the lane
                                                         spacing and whether the bench may use the run (tgsim.usable)
Nothing is computed about any vehicle's behaviour. One site at a time in one process, at the lowest priority; a site whose
three files exist is skipped unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from womdcut import ingest, tgsim


def lanes_of(road: tgsim.Road) -> list[dict]:
    """The lanes of a road for the log: number from the right, released label, observed stretch (m along the road), end."""
    s = road.s
    return [{"lane": q.lane, "label": q.label, "from_m": round(float(s[q.seen[0]]), 1), "to_m": round(float(s[q.seen[1]]), 1),
             "end": q.end, "offset_m": round(float(np.median(q.d[q.seen[0] - q.first:q.seen[1] - q.first + 1])), 2)}
            for q in road.lanes]


def build(site: str, force: bool = False) -> dict:
    """Tables of one site; returns the content of its counts file."""
    done = tgsim.table_path(site).with_name(f"{site}_counts.json")
    if not force and done.exists() and tgsim.table_path(site).exists() and tgsim.road_path(site).exists():
        return {"site": site, "status": "skipped"}
    t0 = time.perf_counter()
    spec = tgsim.SITES[site]
    table, roads, counts = tgsim.site_tables(tgsim.ROOT / f"{site}.csv", spec)
    done.unlink(missing_ok=True)                                # the site counts as done only once all files are written
    tgsim.write_tables(site, table, roads)
    per_run = table.groupby("run").agg(rows=("step", "size"), vehicles=("vehicle", "nunique"), first=("step", "min"),
                                       last=("step", "max"))
    res = {"site": site, "name": spec.name, "status": "ok", "counts": counts,
           "vehicles": int(per_run["vehicles"].sum()),
           "runs": [{"run": r.run, "rows": int(per_run.loc[r.run, "rows"]), "vehicles": int(per_run.loc[r.run, "vehicles"]),
                     "seconds": round(float(per_run.loc[r.run, "last"] - per_run.loc[r.run, "first"] + 1) * tgsim.STEP_S, 1),
                     "mirrored": r.mirrored, "quality": tgsim.lateral_quality(table[table["run"] == r.run], r),
                     "lane_spacing_m": round(r.spacing_m(), 4), "usable": tgsim.usable(r),
                     "lanes": lanes_of(r)} for r in roads],
           "seconds": round(time.perf_counter() - t0, 1)}
    tmp = done.with_name(done.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    tmp.replace(done)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sites", nargs="+", default=list(tgsim.SITES), choices=list(tgsim.SITES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    for site in a.sites:
        r = build(site, a.force)
        if r["status"] == "skipped":
            print(f"[{site}] skipped: tables exist", flush=True)
            continue
        print(f"[{site}] {r['name']}: {r['counts']}, {r['vehicles']} vehicles, {r['seconds']:.0f} s", flush=True)
        for q in r["runs"]:
            lanes = ", ".join(f"{v['label']}: {v['offset_m']:+.1f} m [{v['from_m']:.0f}-{v['to_m']:.0f} {v['end']}]" for v in q["lanes"])
            print(f"[{site}] run {q['run']}: {q['rows']} rows, {q['vehicles']} vehicles, {q['seconds']:.0f} s"
                  f"{', mirrored' if q['mirrored'] else ''}; {q['quality']}; lane spacing {q['lane_spacing_m']:.2f} m, "
                  f"{'usable' if q['usable'] else 'NOT usable'}; lanes from the right {lanes}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
