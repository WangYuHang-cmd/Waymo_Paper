"""Stage 32: what the replica detector's events are, according to the map-based lane changes.

    python scripts/s32_reconcile.py [--labels center "thr=2.25,stab=v,target_moving=True,axis=sdc"]

Uses the development shards of the 20 s segments: the replica candidates written by
`s30_replica.py --split training_20s --dev-only --min-run 0 --tag _dev`, the centre setting chosen by
`s31_replication.py` (and any other reading of `replica.family()` named by its label), and the map-based event table of `s20_events.py`. Each replica event (target T, cutter C,
entry step) is put in one class, looking at the map-based lane changes of the same scenario within WINDOW
seconds of the entry:
    A  C changed into a lane in which T is the nearest follower           (a cut-in in front of T)
    B  C changed lane, but the nearest follower in its new lane is not T  (another vehicle is in between, or T
       is not in that lane)
    C  C did not change lane, T did                                       (the target moved under the cutter)
    D  neither changed lane                                               (turns, curves, frame rotation)
Aggregates go to results/replication/reconciliation.json, one block per reading.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import events, paths, replica

WINDOW = 3.0    # s
DT = 0.1


def classify(rep: pd.DataFrame, lane_changes: pd.DataFrame) -> pd.Series:
    """Class A / B / C / D of every replica event (see the module docstring). `lane_changes`: map-based events
    with columns uid, object_id, lag_id, t_x, valid."""
    by_uid = {uid: g for uid, g in lane_changes.groupby("uid")}
    out = []
    for r in rep.itertuples():
        g = by_uid.get(r.uid)
        cls = "D"
        if g is not None:
            near = g[(g["t_x"] - r.t_e * DT).abs() <= WINDOW]
            mine = near[near["object_id"] == r.cutter_id]
            if (mine["lag_id"] == r.target_id).any():
                cls = "A"
            elif len(mine):
                cls = "B"
            elif (near["object_id"] == r.target_id).any():
                cls = "C"
        out.append(cls)
    return pd.Series(out, index=rep.index)


def reconcile(centre: replica.Setting, cand: pd.DataFrame, scenes: pd.DataFrame, lcs: pd.DataFrame) -> dict:
    """Classes, gaps by class and recall of one reading (see the module docstring)."""
    res: dict = {"setting": centre.label(), "development_segments": int(len(scenes))}
    for name, keep in (("all_segments", scenes["uid"]), ("speed_filter", scenes.loc[scenes["sdc_run_ge5"] >= 50, "uid"])):
        ev = replica.select(cand[cand["uid"].isin(set(keep))], centre).drop_duplicates("phys_key")
        ev["cls"] = classify(ev, lcs)
        block: dict = {"segments": int(len(keep)), "events": int(len(ev))}
        for grp, g in (("sdc_target", ev[ev["target_is_sdc"]]), ("other_target", ev[~ev["target_is_sdc"]])):
            shares = g["cls"].value_counts(normalize=True)
            block[grp] = {"n": int(len(g)), **{f"share_{c}": round(float(shares.get(c, 0.0)), 3) for c in "ABCD"},
                          "gap_median_all": round(float(g["gap"].median()), 2) if len(g) else None,
                          "gap_median_class_A": round(float(g.loc[g["cls"] == "A", "gap"].median()), 2) if (g["cls"] == "A").any() else None,
                          "gap_median_not_A": round(float(g.loc[g["cls"] != "A", "gap"].median()), 2) if (g["cls"] != "A").any() else None}
        res[name] = block
    all_ev = replica.select(cand, centre)
    hits = set(zip(all_ev["uid"], all_ev["cutter_id"], all_ev["target_id"], strict=True))
    view = lcs[lcs["valid"] & ~lcs["is_sdc"] & ~lcs["junction"] & (lcs["lag_id"] >= 0) & (lcs["lag_gap_path_x"] > 0) & (lcs["lag_gap_path_x"] <= 25)]
    found = np.array([(u, c, t) in hits for u, c, t in zip(view["uid"], view["object_id"], view["lag_id"], strict=True)])
    res["recall_of_map_based_cut_ins"] = {
        "n": int(len(view)), "found_by_replica": round(float(found.mean()), 3),
        "sdc_follower": {"n": int(view["lag_is_sdc"].sum()), "found": round(float(found[view["lag_is_sdc"].to_numpy()].mean()), 3)},
        "other_follower": {"n": int((~view["lag_is_sdc"]).sum()), "found": round(float(found[~view["lag_is_sdc"].to_numpy()].mean()), 3)}}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", nargs="*", default=["center"],
                    help='readings by label ("center" = the protocol\'s centre setting)')
    a = ap.parse_args(argv)
    root = events.default_root()
    with open(paths.RESULTS / "replication" / "replication.json") as fh:
        centre = replica.Setting(**json.load(fh)["centre"]["setting"])
    by_label = {st.label(): st for st in replica.family()}
    cand = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "replica_dev" / "training_20s" / "part-*.parquet")))
                      if pq.read_metadata(p).num_columns > 1], ignore_index=True)
    scenes = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "replica_dev_scenes" / "training_20s" / "part-*.parquet")))
                        if pq.read_metadata(p).num_columns > 0], ignore_index=True)
    cols = ["uid", "dev", "object_id", "lag_id", "t_x", "valid", "junction", "is_sdc", "lag_is_sdc", "lag_gap_path_x", "lag_gap_frame_x",
            "cutter_in_ooi", "lag_in_ooi"]
    lcs = pd.concat([pq.read_table(p, columns=cols).to_pandas() for p in sorted(glob.glob(str(root / "events" / "training_20s" / "part-*.parquet")))],
                    ignore_index=True)
    lcs = lcs[lcs["dev"] & np.isfinite(lcs["t_x"])]
    res: dict = {"window_s": WINDOW, "readings": {}}
    for label in a.labels:
        st = centre if label == "center" else by_label[label]
        key = "centre: " + st.label() if label == "center" else st.label()
        res["readings"][key] = reconcile(st, cand, scenes, lcs)
    out = paths.RESULTS / "replication" / "reconciliation.json"
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
