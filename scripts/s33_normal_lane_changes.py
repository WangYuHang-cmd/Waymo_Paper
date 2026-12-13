"""Stage 33: what the replica detector shows when it keeps ordinary lane changes.

    python scripts/s33_normal_lane_changes.py [--boot 1000]

The replication (s31) found that the readings matching the published event counts and 0.60 s duration call
the manoeuvre complete after about 0.3 m of lateral motion, which drops ordinary lane changes. This script takes
the other 288 readings: completion within 1.0 m or 0.5 m of the target's axis, or when the lateral speed falls
below 0.2 m/s.

Part 1, the paper's data (9.1 s training windows, shards 0-134, SDC speed filter): for every reading the median
gap at entry for SDC and other targets and their difference, before and after removing duplicate events of
overlapping windows. For four representative readings (threshold 1.85 m; completion within 0.5 m or by lateral
speed; frame of the target's heading or of the SDC's heading, the latter being the paper's stated
"AV-centric" frame) also cluster-bootstrap intervals and the difference by target speed.

Part 2, development 20 s segments (exploratory, scripts/s30_replica.py --dev-only): every event is classified by
the map-based lane changes within 3 s of its entry (A: the cutter changed into a lane in which the target is the
nearest follower; B: the cutter changed lane, the target is not its follower; C: only the target changed lane;
D: neither), and split by whether cutter and target are the segment's mined objects_of_interest.

The seven replication criteria of docs/REPLICATION.md are evaluated on de-duplicated events (and, for
comparison, on all events as in s31). Window intervals resample 9.1 s windows; overlapping windows of one segment
are correlated, so these intervals are somewhat too narrow.

Writes results/replication/normal_lc.json, normal_lc_readings.csv (one row per reading) and normal_lc_criteria.csv
(the criteria per reading) under results/replication/ (aggregates only).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import events, paths, replica

WINDOW = 3.0
DT = 0.1
SPEED_BANDS = ((0, 20), (20, 40), (40, 65), (65, 200))      # target speed, km/h
REPRESENTATIVE = [replace(replica.CENTER, thr=1.85, stab=stab, axis=axis)
                  for stab in ("y05", "v") for axis in ("target", "sdc")]

_spec = importlib.util.spec_from_file_location("s31", Path(__file__).resolve().parent / "s31_replication.py")
s31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s31)


def med(x: pd.Series) -> float:
    return float(np.median(x)) if len(x) else math.nan


def group_stats(e: pd.DataFrame, tag: str = "") -> dict:
    av, hd = e[e["target_is_sdc"]], e[~e["target_is_sdc"]]
    out = {f"n_av{tag}": len(av), f"n_hdv{tag}": len(hd), f"gap_av{tag}": med(av["gap"]), f"gap_hdv{tag}": med(hd["gap"])}
    out[f"diff{tag}"] = out[f"gap_av{tag}"] - out[f"gap_hdv{tag}"]
    return out


def readings_on_windows(cand: pd.DataFrame, readings: list) -> pd.DataFrame:
    rows = []
    for st in readings:
        ev = replica.select(cand, st)
        dd = ev.drop_duplicates("phys_key")
        av, hd = dd[dd["target_is_sdc"]], dd[~dd["target_is_sdc"]]
        r = {**asdict(st), "label": st.label(), **group_stats(ev), **group_stats(dd, "_dedup"),
             "duration": med(dd["duration"]), "lt5_av": float((av["gap"] < 5).mean()), "lt5_hdv": float((hd["gap"] < 5).mean()),
             "speed_av": med(av["cutin_speed_kmh"]), "speed_hdv": med(hd["cutin_speed_kmh"]),
             "target_speed_av": med(av["target_speed_kmh"]), "target_speed_hdv": med(hd["target_speed_kmh"]),
             "closing_share_av": float((av["closing"] > 0).mean()), "closing_share_hdv": float((hd["closing"] > 0).mean())}
        m = dd[(dd["target_speed_kmh"] >= 40) & (dd["target_speed_kmh"] <= 65)]
        r.update({f"{k}_matched": v for k, v in group_stats(m).items()})
        for tag, e in (("dedup", dd), ("raw", ev)):
            crit = s31.criteria(s31.outcome_stats(e))
            r[f"passed_{tag}"] = int(sum(crit.values()))
            if tag == "dedup":
                r.update({k.split()[0]: bool(v) for k, v in crit.items()})
        rows.append(r)
    return pd.DataFrame(rows)


def speed_bands(dd: pd.DataFrame) -> dict:
    out = {}
    for lo, hi in SPEED_BANDS:
        b = dd[(dd["target_speed_kmh"] >= lo) & (dd["target_speed_kmh"] < hi)]
        out[f"{lo}-{hi} km/h"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in group_stats(b).items()}
    return out


def classify(ev: pd.DataFrame, lcs: pd.DataFrame) -> pd.Series:
    """Class A / B / C / D of every replica event (see the module docstring), vectorised."""
    e = ev.reset_index(drop=True).assign(_row=lambda d: np.arange(len(d)), _t=lambda d: d["t_e"] * DT)
    lc = lcs[["uid", "object_id", "lag_id", "t_x"]]
    m = e[["_row", "uid", "cutter_id", "target_id", "_t"]].merge(lc, left_on=["uid", "cutter_id"], right_on=["uid", "object_id"])
    m = m[(m["t_x"] - m["_t"]).abs() <= WINDOW]
    a_rows = set(m.loc[m["lag_id"] == m["target_id"], "_row"])
    b_rows = set(m["_row"])
    m2 = e[["_row", "uid", "target_id", "_t"]].merge(lc, left_on=["uid", "target_id"], right_on=["uid", "object_id"])
    c_rows = set(m2.loc[(m2["t_x"] - m2["_t"]).abs() <= WINDOW, "_row"])
    cls = np.where(e["_row"].isin(a_rows), "A", np.where(e["_row"].isin(b_rows), "B",
                                                         np.where(e["_row"].isin(c_rows), "C", "D")))
    return pd.Series(cls, index=ev.index)


def dev_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = events.default_root()
    cand = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "replica_dev" / "training_20s" / "part-*.parquet")))
                      if pq.read_metadata(p).num_columns > 1], ignore_index=True)
    scenes = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "replica_dev_scenes" / "training_20s" / "part-*.parquet")))
                        if pq.read_metadata(p).num_columns > 0], ignore_index=True)
    cols = ["uid", "dev", "object_id", "lag_id", "t_x", "valid", "junction", "is_sdc", "lag_is_sdc", "lag_gap_path_x",
            "lag_v_rear_x", "cutter_in_ooi", "lag_in_ooi"]
    lcs = pd.concat([pq.read_table(p, columns=cols).to_pandas() for p in sorted(glob.glob(str(root / "events" / "training_20s" / "part-*.parquet")))],
                    ignore_index=True)
    return cand, scenes, lcs[lcs["dev"] & np.isfinite(lcs["t_x"])]


def reading_on_dev(st, cand: pd.DataFrame, scenes: pd.DataFrame, lcs: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    keep = set(scenes.loc[scenes["sdc_run_ge5"] >= 50, "uid"])
    ev = replica.select(cand[cand["uid"].isin(keep)], st)
    ev["cls"] = classify(ev, lcs)
    ooi = scenes.set_index("uid")[["ooi_a", "ooi_b"]]
    o = ooi.reindex(ev["uid"]).to_numpy()
    c_in = (ev["cutter_id"].to_numpy()[:, None] == o).any(axis=1)
    t_in = (ev["target_id"].to_numpy()[:, None] == o).any(axis=1)
    ev["pair"] = c_in & t_in
    ev["one"] = c_in ^ t_in
    out: dict = {"label": st.label(), "events": len(ev)}
    mv = ev[ev["target_speed_kmh"] >= 7.2]                     # moving targets (2 m/s)
    for name, g in (("av", mv[mv["target_is_sdc"]]), ("hdv", mv[~mv["target_is_sdc"]])):
        out[f"{name}_n_moving"] = len(g)
        out[f"{name}_share_A_moving"] = float((g["cls"] == "A").mean()) if len(g) else math.nan
        out[f"{name}_gap_moving"] = med(g["gap"])
        out[f"{name}_share_stationary_target"] = float((ev.loc[ev["target_is_sdc"] == (name == "av"), "target_speed_kmh"] < 7.2).mean())
    out["diff_moving"] = out["av_gap_moving"] - out["hdv_gap_moving"]
    for name, g in (("av", ev[ev["target_is_sdc"]]), ("hdv", ev[~ev["target_is_sdc"]])):
        sh = g["cls"].value_counts(normalize=True)
        out.update({f"{name}_n": len(g), **{f"{name}_share_{c}": float(sh.get(c, 0.0)) for c in "ABCD"},
                    f"{name}_share_pair": float(g["pair"].mean()) if len(g) else math.nan,
                    f"{name}_gap_all": med(g["gap"]), f"{name}_gap_A": med(g.loc[g["cls"] == "A", "gap"]),
                    f"{name}_gap_notA": med(g.loc[g["cls"] != "A", "gap"]),
                    f"{name}_gap_A_nonpair": med(g.loc[(g["cls"] == "A") & ~g["pair"], "gap"]),
                    f"{name}_n_A_nonpair": int(((g["cls"] == "A") & ~g["pair"]).sum()),
                    f"{name}_gap_A_pair": med(g.loc[(g["cls"] == "A") & g["pair"], "gap"]),
                    f"{name}_gap_nonpair": med(g.loc[~g["pair"], "gap"])})
    for name, g in (("av", ev[ev["target_is_sdc"]]), ("hdv", ev[~ev["target_is_sdc"]])):
        out[f"{name}_gap_A_one"] = med(g.loc[(g["cls"] == "A") & g["one"], "gap"])
        out[f"{name}_gap_A_neither"] = med(g.loc[(g["cls"] == "A") & ~g["pair"] & ~g["one"], "gap"])
        out[f"{name}_n_A_neither"] = int(((g["cls"] == "A") & ~g["pair"] & ~g["one"]).sum())
    for k in ("all", "A", "notA", "A_nonpair", "A_pair", "nonpair", "A_one", "A_neither"):
        out[f"diff_{k}"] = out[f"av_gap_{k}"] - out[f"hdv_gap_{k}"]
    view = lcs[lcs["valid"] & ~lcs["is_sdc"] & ~lcs["junction"] & (lcs["lag_id"] >= 0) & (lcs["lag_gap_path_x"] > 0)
               & (lcs["lag_gap_path_x"] <= 25) & lcs["uid"].isin(keep)]
    hits = set(zip(ev["uid"], ev["cutter_id"], ev["target_id"], strict=True))
    found = np.array([(u, c, t) in hits for u, c, t in zip(view["uid"], view["object_id"], view["lag_id"], strict=True)])
    sdc = view["lag_is_sdc"].to_numpy()
    out["recall_av"] = float(found[sdc].mean()) if sdc.any() else math.nan
    out["recall_hdv"] = float(found[~sdc].mean()) if (~sdc).any() else math.nan
    gap = view["lag_gap_path_x"].to_numpy()
    for lo in (0, 5, 10, 15, 20):
        band = (gap > lo) & (gap <= lo + 5)
        out[f"recall_av_{lo}_{lo + 5}"] = float(found[band & sdc].mean()) if (band & sdc).any() else math.nan
        out[f"recall_hdv_{lo}_{lo + 5}"] = float(found[band & ~sdc].mean()) if (band & ~sdc).any() else math.nan
    return out, ev


def boot_diff(ev: pd.DataFrame, mask: pd.Series, n_boot: int, seed: int = 7) -> list[float]:
    """95% percentile interval of the median-gap difference (SDC minus other) among `mask`, resampling segments."""
    e = ev[mask]
    if e["target_is_sdc"].sum() < 15 or (~e["target_is_sdc"]).sum() < 15:
        return [math.nan, math.nan]
    return s31.cluster_bootstrap(e, n_boot, seed)["gap_diff_ci"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    normal = [st for st in replica.family() if st.stab != "y15"]
    res: dict = {"readings": len(normal), "representative": [st.label() for st in REPRESENTATIVE]}

    # ---- part 1: the paper's windows
    cand, scenes = s31.load("training", 134)
    tab = readings_on_windows(cand, normal)
    summ = {}
    for (axis, stab), g in tab.groupby(["axis", "stab"]):
        summ[f"{axis}/{stab}"] = {"readings": len(g), "diff_median": round(float(g["diff"].median()), 2),
                                  "diff_range": [round(float(g["diff"].min()), 2), round(float(g["diff"].max()), 2)],
                                  "diff_dedup_median": round(float(g["diff_dedup"].median()), 2),
                                  "share_negative_dedup": round(float((g["diff_dedup"] < 0).mean()), 2),
                                  "n_av_dedup_median": int(g["n_av_dedup"].median()), "n_hdv_dedup_median": int(g["n_hdv_dedup"].median()),
                                  "duration_median": round(float(g["duration"].median()), 2)}
    res["windows_by_axis_and_completion"] = summ
    res["windows_all_normal"] = {"diff_median": round(float(tab["diff"].median()), 2),
                                 "diff_dedup_median": round(float(tab["diff_dedup"].median()), 2),
                                 "share_negative_dedup": round(float((tab["diff_dedup"] < 0).mean()), 3),
                                 "diff_dedup_range": [round(float(tab["diff_dedup"].min()), 2), round(float(tab["diff_dedup"].max()), 2)]}
    rep = {}
    for st in REPRESENTATIVE:
        ev = replica.select(cand, st)
        dd = ev.drop_duplicates("phys_key")
        o = s31.outcome_stats(dd)
        ci = s31.cluster_bootstrap(dd, a.boot)
        rep[st.label()] = {"events_before_dedup": len(ev), "duplicates": len(ev) - len(dd),
                           **{k: (round(o[k], 3) if isinstance(o[k], float) else o[k]) for k in
                              ("n_av", "n_hdv", "gap_av", "gap_hdv", "gap_diff", "lt5_av", "lt5_hdv", "b5_10_av", "b5_10_hdv",
                               "speed_av", "speed_hdv", "closing_share_av", "closing_share_hdv", "duration_av", "duration_hdv",
                               "matched_diff", "cliffs_delta")},
                           "gap_diff_ci": [round(x, 2) for x in ci["gap_diff_ci"]], "by_target_speed": speed_bands(dd)}
    res["windows_representative"] = rep

    # ---- part 2: development 20 s segments, reconciled with the map-based lane changes
    dcand, dscenes, lcs = dev_tables()
    dev_rows = []
    rep_dev = {}
    for st in normal:
        row, ev = reading_on_dev(st, dcand, dscenes, lcs)
        dev_rows.append(row)
        if st in REPRESENTATIVE:
            ci = {"all": boot_diff(ev, ev["cls"].notna(), a.boot), "A": boot_diff(ev, ev["cls"] == "A", a.boot),
                  "A_nonpair": boot_diff(ev, (ev["cls"] == "A") & ~ev["pair"], a.boot),
                  "A_neither": boot_diff(ev, (ev["cls"] == "A") & ~ev["pair"] & ~ev["one"], a.boot),
                  "moving": boot_diff(ev, ev["target_speed_kmh"] >= 7.2, a.boot)}
            rep_dev[st.label()] = {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
                                   "ci": {k: [round(x, 2) for x in v] for k, v in ci.items()}}
    dev = pd.DataFrame(dev_rows)
    res["dev_representative"] = rep_dev
    res["dev_all_normal"] = {k: round(float(dev[k].median()), 3) for k in
                             ("diff_all", "diff_A", "diff_notA", "diff_A_nonpair", "diff_A_pair", "av_share_A", "hdv_share_A",
                              "av_share_D", "hdv_share_D", "hdv_share_C", "av_share_pair", "hdv_share_pair", "recall_av", "recall_hdv")}
    res["dev_all_normal"]["share_readings_diff_all_negative"] = round(float((dev["diff_all"] < 0).mean()), 3)
    passing = set(tab.loc[tab["passed_dedup"] == 7, "label"])
    res["windows_criteria"] = {
        "passing_all_seven_dedup": len(passing), "passing_all_seven_raw": int((tab["passed_raw"] == 7).sum()),
        "passing_by_axis_and_completion": {f"{ax}/{sb}": f"{int((g['passed_dedup'] == 7).sum())} of {len(g)}"
                                           for (ax, sb), g in tab.groupby(["axis", "stab"])},
        "passing_by_threshold": {str(th): f"{int((g['passed_dedup'] == 7).sum())} of {len(g)}" for th, g in tab.groupby("thr")},
        "passing_by_proximity": {pr: f"{int((g['passed_dedup'] == 7).sum())} of {len(g)}" for pr, g in tab.groupby("prox")},
        "passing_n_av_range": [int(tab.loc[tab["passed_dedup"] == 7, "n_av_dedup"].min()), int(tab.loc[tab["passed_dedup"] == 7, "n_av_dedup"].max())],
        "passing_n_hdv_range": [int(tab.loc[tab["passed_dedup"] == 7, "n_hdv_dedup"].min()), int(tab.loc[tab["passed_dedup"] == 7, "n_hdv_dedup"].max())],
        "passing_duration_range": [float(tab.loc[tab["passed_dedup"] == 7, "duration"].min()), float(tab.loc[tab["passed_dedup"] == 7, "duration"].max())],
    }
    dp = dev[dev["label"].isin(passing)]
    res["dev_passing_readings"] = {
        "readings": len(dp),
        **{f"{k}_median": round(float(dp[k].median()), 3) for k in ("diff_all", "diff_moving", "diff_A", "diff_A_pair", "diff_A_one", "diff_A_neither",
                                                                    "av_share_A", "hdv_share_A", "av_share_A_moving", "hdv_share_A_moving",
                                                                    "av_share_pair", "hdv_share_pair", "hdv_share_stationary_target",
                                                                    "av_share_stationary_target", "recall_av", "recall_hdv")},
        **{f"{k}_range": [round(float(dp[k].min()), 3), round(float(dp[k].max()), 3)] for k in ("diff_all", "diff_A", "diff_A_neither")},
        "recall_by_gap_band_median": {f"{lo}-{lo + 5} m": [round(float(dp[f"recall_av_{lo}_{lo + 5}"].median()), 2),
                                                           round(float(dp[f"recall_hdv_{lo}_{lo + 5}"].median()), 2)] for lo in (0, 5, 10, 15, 20)},
    }
    res["dev_all_normal"]["share_readings_diff_A_nonpair_negative"] = round(float((dev["diff_A_nonpair"] < 0).mean()), 3)
    res["dev_by_axis"] = {axis: {k: round(float(g[k].median()), 3) for k in
                                 ("diff_all", "diff_A", "diff_A_nonpair", "av_share_A", "hdv_share_A", "recall_av", "recall_hdv")}
                          for axis, g in dev.groupby(dev["label"].str.contains("axis=sdc").map({True: "sdc", False: "target"}))}
    # the map-based contrast in the same segments, for reference (valid cut-ins outside junctions, gap 0-25 m)
    keep = set(dscenes.loc[dscenes["sdc_run_ge5"] >= 50, "uid"])
    v = lcs[lcs["valid"] & ~lcs["is_sdc"] & ~lcs["junction"] & (lcs["lag_id"] >= 0) & (lcs["lag_gap_path_x"] > 0)
            & (lcs["lag_gap_path_x"] <= 25) & lcs["uid"].isin(keep)]
    v = v.assign(gap=v["lag_gap_path_x"], target_is_sdc=v["lag_is_sdc"])
    pair = v["cutter_in_ooi"] & v["lag_in_ooi"]
    one = v["cutter_in_ooi"] ^ v["lag_in_ooi"]
    ref = {}
    for name, g in (("all", v), ("not_pair", v[~pair]), ("pair", v[pair]), ("one_mined", v[one]), ("neither_mined", v[~pair & ~one])):
        av, hd = g[g["lag_is_sdc"]], g[~g["lag_is_sdc"]]
        ref[name] = {"n_av": len(av), "n_hdv": len(hd), "gap_av": round(med(av["gap"]), 2), "gap_hdv": round(med(hd["gap"]), 2),
                     "diff": round(med(av["gap"]) - med(hd["gap"]), 2),
                     "diff_ci": [round(x, 2) for x in boot_diff(g, g["gap"].notna(), a.boot)]}
    res["dev_map_based_reference"] = ref

    out_dir = paths.RESULTS / "replication"
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.merge(dev, on="label", how="left").to_csv(out_dir / "normal_lc_readings.csv", index=False, float_format="%.4f")
    tab[["label", "axis", "stab", "thr", "n_pre", "prox", "target_moving", "n_av_dedup", "n_hdv_dedup", "gap_av_dedup", "gap_hdv_dedup",
         "diff_dedup", "duration", "passed_dedup", "passed_raw", "R1", "R2", "R3", "R4", "R5", "R6", "R7"]].to_csv(
        out_dir / "normal_lc_criteria.csv", index=False, float_format="%.4f")
    with open(out_dir / "normal_lc.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
