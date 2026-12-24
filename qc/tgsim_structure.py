"""Structure checks of the TGSIM adapter (womdcut/tgsim.py). Structure, geometry and kinematics only: nothing here compares a
reference vehicle, or an automated vehicle, with other vehicles, and no lane change is related to who follows.

    python qc/tgsim_structure.py [--sections sites dev womd] [--out results/external/tgsim_structure.json]

Needs the tables of scripts/s61_tgsim_tables.py. Each section replaces its block of the output file; the others are kept.

sites   every site: rows read, dropped and marked (the counts files of s61); per run the distance between neighbouring lane
        centrelines, how well fixed lanes describe the positions (tgsim.lateral_quality), the share of large vehicles per lane
        (lorries keep out of the leftmost lanes: a check of the documented lane order, which decides what is left) and, where
        a centreline file is released, its lateral difference from ours. No scene and no lane change.
dev     the development site only (tgsim.DEV_SITE):
        box_centre    queues at standstill: spacing of consecutive vehicles of a lane regressed on their two box lengths
                      (positions at the box centre give 0.5 and 0.5, at the front bumper 1 for the leader and 0)
        flicker       durations of the stays between two stays in one other lane, before flicker is removed
        census        every change of lane label against the lane changes that womdcut.events finds: scenes of all vehicles
                      in view, one every 10 s, each judged on its middle 10 s, so that every instant counts once
        scenes        SCENES windows drawn with SEED: vehicles per scene, steps associated with a lane and agreement with the
                      label, our filtered speed against the released speed, run time; single counts of lane changes, of
                      opportunity rows and of lane changes in front of the reference vehicle
womd    development segments of training_20s (womdcut.splits.is_dev), WOMD_PARTS store parts drawn with SEED: distance at
        which vehicles are recorded; for the segments whose SDC drives on a freeway lane also vehicles per segment, distance
        of neighbouring lanes, box sizes, spread in the lane and noise of the raw positions about our filter, next to the same
        numbers of the development site.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import events, gaps, ingest, paths, splits, store, tgsim
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanechange as lc
from womdcut import lanegraph as lg
from womdcut import opportunity as op
from womdcut.scenario import LANE_FREEWAY, ScenarioArrays

SEED = 20261221
SCENES = 200
WOMD_PARTS = 40
MATCH_S = 3.0          # s, a lane change and a change of label this close, of one vehicle and between the same lanes, match
Q = (0.05, 0.25, 0.5, 0.75, 0.95)


def quantiles(v, digits: int = 3, q: tuple[float, ...] = Q) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return {"n": int(v.size)} | ({f"q{100 * p:g}": round(float(x), digits) for p, x in zip(q, np.quantile(v, q), strict=True)}
                                 if v.size else {})


def robust_sd(v) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4)


# ---- every site: loading and lane geometry --------------------------------------------------------

def spacing(road: tgsim.Road) -> dict[str, dict]:
    """Distance (m) between the centrelines of consecutive lanes over the stations where both are observed."""
    out = {}
    for right, left in zip(road.lanes[:-1], road.lanes[1:], strict=True):
        a, b = max(right.seen[0], left.seen[0]), min(right.seen[1], left.seen[1])
        if left.lane == right.lane + 1 and b > a:
            gap = left.d[a - left.first:b - left.first + 1] - right.d[a - right.first:b - right.first + 1]
            out[f"{right.label}|{left.label}"] = quantiles(gap, 2) | {
                "neighbours_m": round(sum(j - i for i, j in road.shared(right, left)) * tgsim.STATION_M, 1)}
    return out


def released_centrelines(site: str) -> dict[int, Path]:
    """run -> released centreline file (I-294 L1 lists one file twice; run 1 has none)."""
    found = {}
    for p in sorted((tgsim.ROOT / "centerlines" / site).glob("*Run_*.csv")):
        found[int(p.name.split("Run_")[1].split("-")[0])] = p
    return found


def section_sites() -> dict:
    out = {}
    for site, spec in tgsim.SITES.items():
        counts = json.loads(tgsim.table_path(site).with_name(f"{site}_counts.json").read_text())
        roads, files = tgsim.read_roads(site), released_centrelines(site)
        t = pq.read_table(tgsim.table_path(site), columns=["run", "lane", "large"]).to_pandas()
        large = t.groupby(["run", "lane"])["large"].mean().round(4)
        runs = {}
        for r in counts["runs"]:
            road = roads[r["run"]]
            runs[r["run"]] = {**{k: r[k] for k in ("rows", "vehicles", "seconds", "mirrored")}, **r["quality"], "lanes": r["lanes"],
                              "large_vehicle_share_from_the_right": {q["label"]: float(large[r["run"], q["lane"]]) for q in r["lanes"]},
                              "spacing_m": spacing(road),
                              "released_centreline_minus_ours_m":
                                  tgsim.compare_centreline(road, files[r["run"]]) if r["run"] in files else None}
        diff = [q for r in runs.values() for q in r["released_centreline_minus_ours_m"] or [] if "median" in q]
        out[site] = {"name": spec.name, "expected_rows": spec.rows, "counts": counts["counts"], "vehicles": counts["vehicles"],
                     "median_spacing_m": round(float(np.median([v["q50"] for r in runs.values() for v in r["spacing_m"].values()])), 3),
                     "released_centrelines": {"lanes_compared": len(diff),
                                              "abs_median_difference_m": quantiles([abs(q["median"]) for q in diff], 2)},
                     "runs": runs}
        print(f"[sites] {site}: {counts['counts']}", flush=True)
    return out


# ---- development site -----------------------------------------------------------------------------

def dev_table() -> pd.DataFrame:
    return pq.read_table(tgsim.table_path(tgsim.DEV_SITE)).to_pandas()


def box_centre(t: pd.DataFrame, v_max: float = 0.3) -> dict:
    """Robust regression of the standstill spacing (median per pair) on the two box lengths; Huber weights."""
    d = t.sort_values(["run", "step", "lane", "s"], kind="stable")
    size = t.groupby(["run", "vehicle"])["length"].median().rename("size")
    d = d.join(size, on=["run", "vehicle"])
    ahead = d.shift(-1)
    pair = (ahead["run"] == d["run"]) & (ahead["step"] == d["step"]) & (ahead["lane"] == d["lane"]) \
        & (d["speed"] < v_max) & (ahead["speed"] < v_max) & ~d["astray"] & (ahead["astray"] == False)  # noqa: E712
    p = pd.DataFrame({"run": d["run"], "rear": d["vehicle"], "front": ahead["vehicle"], "spacing": ahead["s"] - d["s"],
                      "rear_length": d["size"], "front_length": ahead["size"]})[pair]
    p = p[p["spacing"] < 45.0].groupby(["run", "rear", "front"]).median()
    x = np.column_stack([np.ones(len(p)), p["front_length"], p["rear_length"]])
    y, w = p["spacing"].to_numpy(), np.ones(len(p))
    for _ in range(50):
        b = np.linalg.lstsq(x * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        r = y - x @ b
        w = np.minimum(1.0, 1.345 * robust_sd(r) / np.maximum(np.abs(r), 1e-9))
    gap = y - 0.5 * (p["front_length"] + p["rear_length"])
    return {"pairs": len(p), "constant_m": round(float(b[0]), 2), "leader_length_coefficient": round(float(b[1]), 2),
            "follower_length_coefficient": round(float(b[2]), 2), "bumper_gap_if_centre_m": quantiles(gap, 2)}


def flicker_durations(t: pd.DataFrame) -> dict:
    """Stays between two stays in one other lane, on the released labels (s)."""
    d = t.sort_values(["run", "vehicle", "step"], kind="stable")
    key = d["run"].to_numpy().astype(np.int64) * 1_000_000 + d["vehicle"].to_numpy()
    first, _ = tgsim.starts(key, d["step"].to_numpy())
    label = d["label"].to_numpy()
    begin = np.flatnonzero(first | np.append(True, label[1:] != label[:-1]))
    last = np.append(begin[1:], label.size) - 1
    owner, lab = key[begin], label[begin]
    dur = (d["step"].to_numpy()[last] - d["step"].to_numpy()[begin] + 1) * tgsim.STEP_S
    back = (owner[1:-1] == owner[:-2]) & (owner[1:-1] == owner[2:]) & (lab[:-2] == lab[2:])
    v = dur[1:-1][back]
    edges = [0.0, 0.55, 1.05, 2.05, 4.05, 10.05, 1e9]
    return {"changes_of_label": int((~first[begin]).sum()), "returns": int(v.size),
            "by_duration_s": dict(zip(("<=0.5", "0.6-1", "1.1-2", "2.1-4", "4.1-10", ">10"),
                                      np.histogram(v, edges)[0].tolist(), strict=True))}


def label_changes(s: ScenarioArrays) -> list[dict]:
    """Changes of the lane number (flicker removed) between consecutive valid steps of each vehicle of a scene."""
    out = []
    lane = s.extra["lane"]
    for i in range(s.n_tracks):
        k = np.flatnonzero(s.valid[i])
        q = lane[i, k]
        for j in np.flatnonzero(q[1:] != q[:-1]):
            out.append({"object_id": int(s.object_id[i]), "from": int(q[j]), "to": int(q[j + 1]), "step": int(k[j + 1]),
                        "gap": int(k[j + 1] - k[j]), "before": int((k <= k[j]).sum()), "after": int((k >= k[j + 1]).sum())})
    return out


def census(runs: list[int], every_s: float = 10.0) -> dict:
    """Changes of label against detected lane changes over the whole development site (module docstring)."""
    labels, found = [], []
    for run in runs:
        r = tgsim.load_run(tgsim.DEV_SITE, run)
        step, vehicle = r.rows["step"], r.rows["vehicle"]
        for k0 in range(int(step[0]), int(step[-1]) - tgsim.STEPS + 2, round(every_s * 10)):
            ids, n = np.unique(vehicle[r.between(k0, k0 + tgsim.STEPS)], return_counts=True)
            s = tgsim.scene(r, int(ids[np.argmax(n)]), k0 / 10, radius=np.inf)      # everything in view
            ev = [{"object_id": e["object_id"], "from": e["lane_from"] - tgsim.FEATURE_BASE, "to": e["lane_to"] - tgsim.FEATURE_BASE,
                   "t_switch": e["t_switch"], "t_x": e["t_x"], "valid": e["valid"], "shift": e["shift_m"],
                   "dwell": min(e["dwell_before_s"], e["dwell_after_s"])} for e in events.scenario_events(s)[0]]
            lab = label_changes(s)
            lo, hi = 5.0, 5.0 + every_s
            for q in lab:
                if not lo <= q["step"] / 10 < hi:
                    continue
                near = [e for e in ev if (e["object_id"], e["from"], e["to"]) == (q["object_id"], q["from"], q["to"])
                        and abs(e["t_switch"] - q["step"] / 10) <= MATCH_S]
                best = min(near, key=lambda e: abs(e["t_switch"] - q["step"] / 10), default=None)
                t = q["step"] / 10 + k0 / 10
                labels.append({**q, "run": run, "time": t, "found": best is not None, "valid": bool(best and best["valid"]),
                               "switch_minus_label": best["t_switch"] - q["step"] / 10 if best else np.nan,
                               "crossing_minus_label": best["t_x"] - q["step"] / 10 if best else np.nan,
                               "dwell": best["dwell"] if best else np.nan, "shift": best["shift"] if best else np.nan,
                               **tgsim.touched(r, [q["object_id"]], t - 3.0, t + 3.0)})
            for e in ev:
                if lo <= e["t_switch"] < hi:
                    same = any((q["object_id"], q["from"], q["to"]) == (e["object_id"], e["from"], e["to"])
                               and abs(e["t_switch"] - q["step"] / 10) <= MATCH_S for q in lab)
                    t = e["t_switch"] + k0 / 10
                    found.append({**e, "run": run, "time": t, "label": same,
                                  **tgsim.touched(r, [e["object_id"]], t - 3.0, t + 3.0)})
        print(f"[dev] census run {run}: {len(labels)} changes of label, {len(found)} detected so far", flush=True)
    a, b = pd.DataFrame(labels), pd.DataFrame(found)
    a["testable"] = (a["gap"] == 1) & (a["before"] >= 10) & (a["after"] >= 10) & ((a["to"] - a["from"]).abs() == 1)
    marked, marked_b = a[list(tgsim.MASKS)].any(axis=1), b[list(tgsim.MASKS)].any(axis=1)
    clean = a[a["testable"] & ~marked]
    ok = a[a["testable"] & a["valid"]]
    return {"table": (a, b), "summary": {
        "changes_of_label": len(a), "testable": int(a["testable"].sum()), "testable_and_found": int((a["testable"] & a["found"]).sum()),
        "testable_and_valid": int((a["testable"] & a["valid"]).sum()),
        "testable_unmarked": len(clean), "testable_unmarked_found": int(clean["found"].sum()),
        "testable_unmarked_valid": int(clean["valid"].sum()),
        "detected": len(b), "detected_valid": int(b["valid"].sum()), "detected_valid_with_label": int((b["valid"] & b["label"]).sum()),
        "detected_valid_unmarked": int((b["valid"] & ~marked_b).sum()),
        "detected_valid_unmarked_with_label": int((b["valid"] & ~marked_b & b["label"]).sum()),
        "detected_valid_marked_by_mask": {m: int((b["valid"] & b[m]).sum()) for m in tgsim.MASKS},
        "crossing_minus_label_s": quantiles(ok["crossing_minus_label"], 2) | {
            side: quantiles(ok.loc[(ok["to"] > ok["from"]) == (side == "left"), "crossing_minus_label"], 2) for side in ("left", "right")},
        "share_within_0.5_s": round(float((ok["crossing_minus_label"].abs() <= 0.5).mean()), 3),
        "share_within_1_s": round(float((ok["crossing_minus_label"].abs() <= 1.0).mean()), 3)}}


def scene_measures(s: ScenarioArrays) -> dict:
    """Arrays of one scene for the sums below: association, filtered and released speed, noise about the filter."""
    k, g = km.smooth(s), lg.build(s.map)
    a = la.associate(s, g, k)
    veh = s.is_vehicle[:, None]
    est = k.ok & veh
    raw = s.xyz[..., :2].astype(np.float64) - k.pos
    c, n = np.cos(k.heading), np.sin(k.heading)
    moving = est & ~k.edge & (k.speed > 2.0)
    return {"k": k, "g": g, "a": a, "est": est, "moving": moving, "along": (raw[..., 0] * c + raw[..., 1] * n)[moving],
            "across": (-raw[..., 0] * n + raw[..., 1] * c)[moving]}


def section_scenes(n: int) -> dict:
    """Drawn scenes of the development site (module docstring)."""
    cand = pd.concat([tgsim.candidate_windows(tgsim.load_run(tgsim.DEV_SITE, r)) for r in tgsim.read_roads(tgsim.DEV_SITE)],
                     ignore_index=True)
    w = tgsim.draw_windows(cand, n, SEED).sort_values(["run", "t0"])
    acc: dict[str, list] = {k: [] for k in ("tracks", "tracks_clip_states", "speed_diff", "speed_rel", "d", "along", "across", "length",
                                            "width", "build_s", "events_s", "rows_s")}
    n_est = n_on = n_agree = n_judged = rows = changes = ahead = marked = 0
    for i, q in enumerate(w.itertuples(index=False)):
        r = tgsim.load_run(q.site, q.run)
        t0 = time.perf_counter()
        s = tgsim.scene(r, q.vehicle, q.t0, rec=i)
        t1 = time.perf_counter()
        store.validate_scenario(s)
        ev, _ = events.scenario_events(s)
        t2 = time.perf_counter()
        m = scene_measures(s)
        k, a, est = m["k"], m["a"], m["est"]
        good = [e for e in lc.detect(s, m["g"], k, a) if e["valid"]]
        for e in good:
            e["lag_track"] = gaps.measure(s, m["g"], k, a, e, anchors=("t_x",))["lag_track"]
        t3 = time.perf_counter()
        rows += len(op.rows(s, m["g"], k, a, good, keep_other=1.0))
        t4 = time.perf_counter()
        changes += len(good)
        for e in good:
            if e["lag_track"] == s.sdc_track_index:
                ahead += 1
                who = [e["object_id"], s.object_id[e["lag_track"]]]
                marked += any(tgsim.touched(r, who, q.t0 + e["t_x"] - 3.0, q.t0 + e["t_x"] + 3.0).values())
        on = est & (a.lane >= 0)
        mapped = np.isin(s.extra["lane"], [z.lane for z in r.road.lanes])
        number = np.where(on, m["g"].lane_id[np.maximum(a.lane, 0)] - tgsim.FEATURE_BASE, -9)
        n_est, n_on = n_est + int(est.sum()), n_on + int(on.sum())
        n_judged, n_agree = n_judged + int((on & mapped).sum()), n_agree + int((number == s.extra["lane"])[on & mapped].sum())
        rel = np.hypot(s.vel[..., 0], s.vel[..., 1])
        ok = est & ~k.edge
        acc["speed_diff"].append((k.speed - rel)[ok])
        acc["speed_rel"].append(rel[ok])
        acc["d"].append(a.d[on])
        acc["along"].append(m["along"])
        acc["across"].append(m["across"])
        acc["tracks"].append([s.n_tracks])
        acc["length"].append(k.length)
        acc["width"].append(k.width)
        acc["build_s"].append([t1 - t0])
        acc["events_s"].append([t2 - t1])
        acc["rows_s"].append([t4 - t3])
        if (i + 1) % 50 == 0:
            print(f"[dev] {i + 1} scenes", flush=True)
    v = {key: np.concatenate(x) for key, x in acc.items() if x}
    dv, vr = v["speed_diff"], v["speed_rel"]
    return {"candidate_cars": int(cand[["run", "vehicle"]].drop_duplicates().shape[0]), "candidate_starts": int(cand["starts"].sum()),
            "scenes": len(w), "seed": SEED, "radius_m": tgsim.RECORD_M, "vehicles_per_scene": quantiles(v["tracks"], 1),
            "vehicle_steps": n_est, "share_on_a_lane": round(n_on / n_est, 5), "share_same_lane_as_label": round(n_agree / n_judged, 5),
            "spread_in_lane_m": robust_sd(v["d"]),
            "speed_ours_minus_released_mps": quantiles(dv, 3, (0.01, *Q, 0.99)) | {"robust_sd": robust_sd(dv)},
            "speed_ratio_above_5_mps": quantiles((dv[vr > 5] + vr[vr > 5]) / vr[vr > 5], 4),
            "noise_about_filter_m": {"along": robust_sd(v["along"]), "across": robust_sd(v["across"])},
            "box_length_m": quantiles(v["length"], 2), "box_width_m": quantiles(v["width"], 2),
            "single_counts": {"valid_lane_changes": changes, "opportunity_rows": rows, "lane_changes_ahead_of_reference": ahead,
                              "of_these_touching_marked_rows": marked},
            "seconds_per_scene": {"build": quantiles(v["build_s"], 3), "events": quantiles(v["events_s"], 2),
                                  "opportunity": quantiles(v["rows_s"], 2)}}


def section_dev(n: int, tables: Path | None) -> dict:
    t = dev_table()
    out = {"site": tgsim.DEV_SITE, "box_centre": box_centre(t), "flicker": flicker_durations(t)}
    print(f"[dev] {out}", flush=True)
    del t
    c = census(sorted(tgsim.read_roads(tgsim.DEV_SITE)))
    out["census"] = c["summary"]
    if tables is not None:                                       # per vehicle: local only, never in the repository
        paths.assert_not_in_repo(tables)
        tables.mkdir(parents=True, exist_ok=True)
        for name, d in zip(("census_labels", "census_detected"), c["table"], strict=True):
            d.to_parquet(tables / f"{name}.parquet")
    print(f"[dev] {out['census']}", flush=True)
    out["scenes"] = section_scenes(n)
    return out


# ---- WOMD development segments ---------------------------------------------------------------------

def section_womd(n_parts: int) -> dict:
    parts = store.list_parts("training_20s")
    chosen = np.sort(np.random.default_rng(SEED).choice(parts, size=min(n_parts, len(parts)), replace=False))
    acc: dict[str, list] = {k: [] for k in ("tracks", "spacing", "length", "width", "d", "along", "across")}
    far, steps, n_seg = [], Counter(), 0
    for p in chosen:
        for s in store.read_part("training_20s", int(p)):
            if not splits.is_dev("training_20s", s.shard) or s.map is None or s.flags & 1 or s.sdc_track_index < 0:
                continue
            n_seg += 1
            steps[s.n_steps] += 1
            veh = s.is_vehicle & (np.arange(s.n_tracks) != s.sdc_track_index)
            dist = np.hypot(*(s.xyz[veh, :, :2] - s.xyz[s.sdc_track_index][None, :, :2]).transpose(2, 0, 1))
            dist = dist[np.isfinite(dist)]
            if dist.size:
                far.append(np.quantile(dist, [0.99, 1.0]))
            g = lg.build(s.map)
            if not (g.lane_type == LANE_FREEWAY).any():
                continue
            m = scene_measures(s)
            k, a = m["k"], m["a"]
            lane = a.lane[s.sdc_track_index]
            if (lane >= 0).sum() < 100 or (g.lane_type[lane[lane >= 0]] == LANE_FREEWAY).mean() < 0.9:
                continue
            fwy = a.lane >= 0
            fwy &= g.lane_type[np.maximum(a.lane, 0)] == LANE_FREEWAY
            on = fwy.any(axis=1) & s.is_vehicle
            on[s.sdc_track_index] = False
            acc["tracks"].append([int(veh.sum())])
            acc["length"].append(k.length[on])
            acc["width"].append(k.width[on])
            acc["d"].append(a.d[fwy & on[:, None]])
            keep = np.broadcast_to(on[:, None], m["moving"].shape)[m["moving"]]
            acc["along"].append(m["along"][keep])
            acc["across"].append(m["across"][keep])
            for own, other, i, j in zip(g.nb_lane, g.nb_other, g.nb_self_start, g.nb_self_end, strict=True):
                if g.lane_type[own] == LANE_FREEWAY and g.lane_type[other] == LANE_FREEWAY and j > i:
                    mid = g.xy[g.pt_start[own] + min((i + j) // 2, g.n_pts[own] - 1)]
                    b = g.xy[g.pt_start[other]:g.pt_start[other] + g.n_pts[other]]
                    acc["spacing"].append([np.hypot(*(b - mid).T).min()])
    v = {key: np.concatenate(x) for key, x in acc.items() if x}
    far = np.array(far)
    return {"parts": chosen.tolist(), "seed": SEED, "segments": n_seg, "steps": dict(steps.most_common(4)),
            "vehicle_distance_from_sdc_m": {"q99_of_states": quantiles(far[:, 0], 1), "farthest_state": quantiles(far[:, 1], 1),
                                            "maximum": round(float(far[:, 1].max()), 1)},
            "freeway": {"segments": len(acc["tracks"]), "vehicles_per_segment": quantiles(v["tracks"], 1),
                        "lane_spacing_m": quantiles(v["spacing"], 2), "box_length_m": quantiles(v["length"], 2),
                        "box_width_m": quantiles(v["width"], 2), "spread_in_lane_m": robust_sd(v["d"]),
                        "noise_about_filter_m": {"along": robust_sd(v["along"]), "across": robust_sd(v["across"])}}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sections", nargs="+", default=["sites", "dev", "womd"], choices=["sites", "dev", "womd"])
    ap.add_argument("--scenes", type=int, default=SCENES)
    ap.add_argument("--womd-parts", type=int, default=WOMD_PARTS)
    ap.add_argument("--tables", type=Path, default=None, help="directory outside the repository for the rows of the census")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "external" / "tgsim_structure.json")
    a = ap.parse_args(argv)
    ingest.lower_priority()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    run = {"sites": section_sites, "dev": lambda: section_dev(a.scenes, a.tables), "womd": lambda: section_womd(a.womd_parts)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for name in a.sections:
        t0 = time.perf_counter()
        res[name] = run[name]()
        res[name]["seconds"] = round(time.perf_counter() - t0, 1)
        tmp = a.out.with_name(a.out.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=int) + "\n")
        tmp.replace(a.out)
        print(f"[{name}] done in {res[name]['seconds']} s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
