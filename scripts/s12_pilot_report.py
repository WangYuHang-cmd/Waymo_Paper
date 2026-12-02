"""Stage 12: format checks on the pilot shards, read straight from the raw TFRecord files.

    python scripts/s12_pilot_report.py [--workers 6] [--n20 20] [--ntrain 10] [--nval 10]

Writes results/pilot/pilot_report.json (all numbers); docs/PILOT_REPORT.md is the written summary.
The script does not use the compact store, so it also serves as an independent cross-check of it.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from womdcut import paths, pilot
from womdcut.download import is_complete, remote_manifest
from womdcut.scenario import make_uid, split_uid


def _iter_records(path):
    try:
        from womdcut.tfrecord import iter_records

        yield from iter_records(path)
        return
    except ImportError:
        pass
    with open(path, "rb") as fh:  # minimal fallback reader (no CRC check)
        while True:
            head = fh.read(12)
            if not head:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = fh.read(n)
            fh.read(4)
            yield data


def probe_shard(task):
    split, shard, path, with_map = task
    from womdcut.proto_io import parse_scenario

    rng = np.random.default_rng(1000 * paths.SPLITS[split][1] + shard)
    out = []
    t0 = time.time()
    for rec, data in enumerate(_iter_records(path)):
        s = parse_scenario(data, split, shard, rec, with_map=with_map)
        p = pilot.probe_tracks(s)
        if with_map:
            p["map"] = pilot.probe_map(s, rng)
        out.append(p)
    return split, shard, out, time.time() - t0, os.path.getsize(path)


def load_records(split: str, shard: int, recs: set[int]) -> dict:
    from womdcut.proto_io import parse_scenario

    got = {}
    for rec, data in enumerate(_iter_records(paths.raw_shard(split, shard))):
        if rec in recs:
            got[rec] = parse_scenario(data, split, shard, rec, with_map=False)
            if len(got) == len(recs):
                break
    return got


def available(split: str, n: int) -> list[tuple[int, Path]]:
    objs = remote_manifest(split)[:n]
    dest = paths.RAW / split
    return [(i, dest / o.basename) for i, o in enumerate(objs) if is_complete(o, dest)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n20", type=int, default=20)
    ap.add_argument("--ntrain", type=int, default=10)
    ap.add_argument("--nval", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=40, help="window/segment pairs compared state by state")
    a = ap.parse_args()

    plan = {"training_20s": (a.n20, True), "training": (a.ntrain, False), "validation": (a.nval, True)}
    tasks = []
    for split, (n, with_map) in plan.items():
        have = available(split, n)
        print(f"{split}: {len(have)}/{n} pilot shards complete on disk", flush=True)
        tasks += [(split, i, str(p), with_map) for i, p in have]
    if not tasks:
        print("no pilot shards on disk yet")
        return 1

    probes: dict[str, list] = {s: [] for s in plan}
    timing: dict[str, list] = {s: [] for s in plan}
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=4) as pool:
        for split, shard, out, sec, nbytes in pool.imap_unordered(probe_shard, tasks):
            probes[split] += out
            timing[split].append((shard, len(out), sec, nbytes))
            print(f"  {split} shard {shard}: {len(out)} scenarios, {sec:.0f} s", flush=True)
    print(f"probed {sum(len(v) for v in probes.values())} scenarios in {time.time() - t0:.0f} s", flush=True)

    rep: dict = {"date": str(date.today()), "womd": paths.WOMD_VERSION, "shards": {}, "tracks": {}, "maps": {}}
    for split in plan:
        tm = timing[split]
        if not tm:
            continue
        rep["shards"][split] = {
            "n_shards": len(tm), "scenarios": int(sum(x[1] for x in tm)),
            "scenarios_per_shard": pilot._q([x[1] for x in tm], qs=(0, 50, 100)),
            "raw_mb_per_scenario": float(sum(x[3] for x in tm) / 1e6 / max(sum(x[1] for x in tm), 1)),
            "parse_seconds_per_scenario": float(sum(x[2] for x in tm) / max(sum(x[1] for x in tm), 1)),
            "with_map": plan[split][1],
        }
        rep["tracks"][split] = pilot.aggregate_tracks(probes[split])
        if plan[split][1]:
            rep["maps"][split] = pilot.aggregate_maps([p.get("map", {}) for p in probes[split]])

    # ---- linkage --------------------------------------------------------------------------------
    fps = {s: {p["uid"]: p["fp_sdc"] for p in probes[s]} for s in plan}
    fpd = {s: {p["uid"]: p["fp_dims"] for p in probes[s]} for s in plan}
    link: dict = {}
    w2s = pilot.link_to_segments(fps["training_20s"], fps["training"])
    w2s_dims = pilot.link_to_segments(fpd["training_20s"], fpd["training"])
    agree = sum(1 for u, v in w2s.items() if u in w2s_dims and w2s_dims[u][:2] == v[:2])
    n_win = max(len(fps["training"]), 1)
    link["train_windows"] = len(fps["training"])
    link["segments_20s"] = len(fps["training_20s"])
    link["windows_matched_to_20s"] = len(w2s)
    link["matched_share"] = len(w2s) / n_win
    link["expected_share_if_same_segments_and_shuffled"] = rep["shards"].get("training_20s", {}).get("n_shards", 0) / 1000
    link["offset_hist"] = dict(sorted(Counter(v[1] for v in w2s.values()).items()))
    link["n_match_quantiles"] = pilot._q([v[2] for v in w2s.values()], qs=(0, 5, 50, 100))
    link["windows_per_matched_segment"] = dict(sorted(Counter(Counter(v[0] for v in w2s.values()).values()).items()))
    link["dims_fingerprint_matches"] = len(w2s_dims)
    link["dims_agree_with_sdc"] = agree
    link["dims_only"] = len(set(w2s_dims) - set(w2s))
    for name, split in (("train", "training"), ("val", "validation")):
        la = pilot.link_among(fps[split])
        sizes = Counter(Counter(la["group_of"].values()).values())
        link[f"{name}_window_pairs"] = len(la["pairs"])
        link[f"{name}_group_sizes"] = dict(sorted(sizes.items()))
        link[f"{name}_pair_offset_abs_hist"] = dict(sorted(Counter(abs(v[0]) for v in la["pairs"].values()).items()))
        link[f"{name}_pair_conflicts"] = la["conflicts"]
        dsh = [abs(split_uid(x)[1] - split_uid(y)[1]) for (x, y) in la["pairs"]]
        link[f"{name}_pairs_same_shard_share"] = float(np.mean([d == 0 for d in dsh])) if dsh else None
        drec = [abs(split_uid(x)[2] - split_uid(y)[2]) for (x, y) in la["pairs"] if split_uid(x)[1] == split_uid(y)[1]]
        link[f"{name}_same_shard_adjacent_records_share"] = float(np.mean([d == 1 for d in drec])) if drec else None
    link["val_windows_matched_to_train_20s"] = len(pilot.link_to_segments(fps["training_20s"], fps["validation"]))
    link["val_windows"] = len(fps["validation"])
    rep["linkage"] = link

    # ---- are windows exact slices of segments? ----------------------------------------------------
    cmp_rows = []
    items = sorted(w2s.items(), key=lambda kv: -kv[1][2])[:a.pairs]
    need: dict[tuple[str, int], set[int]] = {}
    for wuid, (suid, _off, _n, _tot) in items:
        for uid in (wuid, suid):
            sp, sh, rc = split_uid(uid)
            need.setdefault((sp, sh), set()).add(rc)
    loaded = {}
    for (sp, sh), recs in need.items():
        for rc, s in load_records(sp, sh, recs).items():
            loaded[make_uid(sp, sh, rc)] = s
    for wuid, (suid, off, _n, _tot) in items:
        if wuid in loaded and suid in loaded:
            cmp_rows.append(pilot.compare_window_to_segment(loaded[wuid], loaded[suid], off))
    if cmp_rows:
        tot = {k: sum(r.get(k, 0) for r in cmp_rows) for k in
               ("win_tracks", "id_found", "same_valid", "same_pos", "same_size", "same_heading", "same_vel",
                "win_tracks_active", "seg_tracks_active")}
        rep["window_vs_segment"] = {
            "pairs_compared": len(cmp_rows), **tot,
            "id_found_share": tot["id_found"] / max(tot["win_tracks"], 1),
            "same_valid_share": tot["same_valid"] / max(tot["id_found"], 1),
            "same_pos_share": tot["same_pos"] / max(tot["same_valid"], 1),
            "same_size_share": tot["same_size"] / max(tot["same_valid"], 1),
            "same_heading_share": tot["same_heading"] / max(tot["same_valid"], 1),
            "same_vel_share": tot["same_vel"] / max(tot["same_valid"], 1),
            "max_pos_dev_m": max(r.get("max_pos_dev", 0.0) for r in cmp_rows),
            "fp_dims_equal_share": float(np.mean([r.get("fp_dims_equal", False) for r in cmp_rows])),
            "fp_sdc_equal_share": float(np.mean([r.get("fp_sdc_equal", False) for r in cmp_rows])),
            "track_count_equal_share": float(np.mean([r["win_tracks_active"] == r["seg_tracks_active"] for r in cmp_rows])),
            "win_tracks_eq_active_share": float(np.mean([r["win_tracks"] == r["win_tracks_active"] for r in cmp_rows])),
            "ooi_equal_share": float(np.mean([r.get("ooi_equal", False) for r in cmp_rows])),
            "window_cti": dict(Counter(r["win_cti"] for r in cmp_rows)),
            "overlap_steps": dict(Counter(r["overlap"] for r in cmp_rows)),
        }
    rep["chain_20s"] = pilot.chain_segments(probes["training_20s"])

    # ---- conference-paper scenario filter ---------------------------------------------------------
    tr = rep["tracks"].get("training", {})
    if tr.get("n"):
        per_shard = rep["shards"]["training"]["scenarios"] / rep["shards"]["training"]["n_shards"]
        pr = tr["filter_pass_50"]
        rep["conference_filter"] = {
            "pass_rate_9s_windows": pr, "windows_per_shard": per_shard,
            "implied_windows_for_25906": 25906 / pr if pr else None,
            "implied_shards_for_25906": 25906 / pr / per_shard if pr else None,
            "pass_rate_20s_segments": rep["tracks"].get("training_20s", {}).get("filter_pass_50"),
        }

    out_dir = paths.RESULTS / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pilot_report.json", "w") as fh:
        json.dump(pilot.to_jsonable(rep), fh, indent=1)
    print(f"wrote {out_dir / 'pilot_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
