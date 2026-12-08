"""Stage 41: first look at the map-based lane-change events, on the DEVELOPMENT subset only.

    python scripts/s41_dev_first_look.py [--split training_20s]

Exploratory. Counts and exposure use all scenarios (they are not outcome comparisons); every statistic of the
accepted gap is computed on the development shards only (womdcut.splits). Writes results/dev/first_look.json.

Cut-in view used here: valid lane change, cutter not the SDC, no junction lane, a follower in the target lane
whose bumper gap along the lane at t_x is in (0, 25] m. Mining status: `pair` when both the cutter and the
follower are the scenario's objects_of_interest (the interacting pair Waymo mined the scenario for), `one` when
exactly one of them is, `none` otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import events, paths

COLS = ["uid", "dev", "valid", "is_sdc", "junction", "lag_track", "lag_is_sdc", "lead_track", "lag_gap_path_x",
        "lag_gap_frame_x", "lag_thw_x", "lag_v_rear_x", "cutter_v_x", "lag_closing_x", "t_on_censored", "came_from",
        "lag_in_ooi", "cutter_in_ooi", "t_x", "sdc_dist_lag_x", "side"]


def describe(g: pd.DataFrame) -> dict:
    x = g["lag_gap_path_x"].to_numpy()
    if len(g) < 15:
        return {"n": len(g)}
    q = np.percentile(x, [25, 50, 75])
    return {"n": len(g), "gap_q25": round(float(q[0]), 2), "gap_median": round(float(q[1]), 2),
            "gap_q75": round(float(q[2]), 2), "gap_frame_median": round(float(g["lag_gap_frame_x"].median()), 2),
            "share_under_5m": round(float((x < 5).mean()), 3), "share_5_to_9m": round(float(((x >= 5) & (x < 9)).mean()), 3),
            "thw_median": round(float(g["lag_thw_x"].median()), 2),
            "follower_speed_median": round(float(g["lag_v_rear_x"].median()), 2),
            "cutter_speed_median": round(float(g["cutter_v_x"].median()), 2),
            "share_follower_closing": round(float((g["lag_closing_x"] > 0).mean()), 3),
            "share_t_x_within_1p5s_of_10p5s": round(float(((g["t_x"] - 10.5).abs() <= 1.5).mean()), 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training_20s")
    a = ap.parse_args(argv)
    root = events.default_root()
    ev = pd.concat([pq.read_table(p, columns=COLS).to_pandas()
                    for p in sorted(glob.glob(str(root / "events" / a.split / "part-*.parquet")))], ignore_index=True)
    sc = pd.concat([pq.read_table(p).to_pandas()
                    for p in sorted(glob.glob(str(root / "scenes" / a.split / "part-*.parquet")))], ignore_index=True)
    res: dict = {"split": a.split, "note": "exploratory; gap statistics from the development subset only"}
    res["all_data_counts"] = {
        "scenarios": len(sc), "excluded_misaligned_timestamps": int(sc["excluded"].sum()),
        "vehicle_hours": round(float(sc["veh_seconds"].sum() / 3600), 0),
        "share_of_vehicle_time_on_a_lane": round(float(sc["veh_seconds_on_lane"].sum() / sc["veh_seconds"].sum()), 3),
        "vehicle_km_moving": round(float(sc["veh_km"].sum()), 0), "sdc_km": round(float(sc["sdc_km"].sum()), 0),
        "lane_switches_to_a_neighbour": len(ev), "valid_lane_changes": int(ev["valid"].sum()),
        "valid_per_vehicle_km": round(float(ev["valid"].sum() / sc["veh_km"].sum()), 3),
        "valid_by_the_sdc": int((ev["valid"] & ev["is_sdc"]).sum()),
        "sdc_lane_changes_per_km": round(float((ev["valid"] & ev["is_sdc"]).sum() / sc["sdc_km"].sum()), 3),
    }
    v = ev[ev["valid"] & ~ev["is_sdc"]]
    base = v[(v["lag_track"] >= 0) & ~v["junction"] & np.isfinite(v["lag_gap_path_x"])]
    view = base[(base["lag_gap_path_x"] > 0) & (base["lag_gap_path_x"] <= 25)]
    res["all_data_counts"].update({
        "valid_cutter_not_sdc": len(v), "with_follower_non_junction": len(base),
        "cut_in_view_gap_0_25m": len(view), "cut_in_view_sdc_follower": int(view["lag_is_sdc"].sum()),
        "cut_in_view_dev": int(view["dev"].sum()), "cut_in_view_dev_sdc_follower": int((view["dev"] & view["lag_is_sdc"]).sum()),
    })
    d = view[view["dev"]].copy()
    d["mined"] = np.where(d["cutter_in_ooi"] & d["lag_in_ooi"], "pair", np.where(d["cutter_in_ooi"] | d["lag_in_ooi"], "one", "none"))
    out: dict = {}
    for grp, g in (("sdc_follower", d[d["lag_is_sdc"]]), ("other_follower", d[~d["lag_is_sdc"]])):
        out[grp] = {"all": describe(g)}
        for m in ("pair", "one", "none"):
            out[grp][f"mined_{m}"] = describe(g[g["mined"] == m])
        mv = g[g["lag_v_rear_x"] >= 5.0]
        for m in ("pair", "one", "none"):
            out[grp][f"moving_follower_mined_{m}"] = describe(mv[mv["mined"] == m])
        out[grp]["share_mined_pair"] = round(float((g["mined"] == "pair").mean()), 3)
        bands = {}
        for lo, hi in ((0, 2), (2, 6), (6, 10), (10, 14), (14, 18), (18, 60)):
            b = g[(g["lag_v_rear_x"] >= lo) & (g["lag_v_rear_x"] < hi)]
            bands[f"{lo}-{hi}"] = {"n": len(b), "gap_median": round(float(b["lag_gap_path_x"].median()), 2) if len(b) else None}
        out[grp]["by_follower_speed_mps"] = bands
        hist = np.histogram(g["lag_gap_path_x"], np.arange(0, 26, 1.0))[0]
        out[grp]["gap_histogram_1m_bins_percent"] = [round(100 * float(h) / len(g), 1) for h in hist]
    res["development_subset"] = out
    out_dir = paths.RESULTS / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "first_look.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res["all_data_counts"], indent=1))
    for grp in ("sdc_follower", "other_follower"):
        print(grp, "share of mined pairs:", out[grp]["share_mined_pair"])
        for k in ("all", "mined_pair", "mined_one", "mined_none", "moving_follower_mined_none"):
            print(f"   {k:28s} {out[grp][k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
