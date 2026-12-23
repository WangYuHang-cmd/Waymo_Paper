"""Stage 43: how target-lane followers treat lane changes, with and without the SDC. DEVELOPMENT subset only.

    python scripts/s43_dev_interactions.py [--boot 1000]

Exploratory, part of the inventory of behaviours that would show human drivers "bullying" the SDC (docs/BULLYING.md).
Both analyses use the map-based lane changes of scripts/s20_events.py: valid, outside junctions, onset observed, a
target-lane follower F that was already the follower's vehicle at the onset (lag_id_on == lag_id), 0 < gap at onset
<= 40 m. F's behaviour between onset (t_on) and crossing (t_x):

    dv_F        speed change of F along the lane, v_F(t_x) - v_F(t_on), m/s (negative: F slows down)
    yield_gain  distance F gives up compared with keeping its onset speed, about -dv_F * (t_x - t_on) / 2, m
                (trapezoid rule: positive when F slows down and the gap grows beyond what C's own motion gives)

B2  "not letting the AV in": the cutter is the SDC versus a human-driven vehicle, the follower is human in both.
    Bullying would show as a higher dv_F (followers speeding up to close the gap) when the SDC is the cutter.
B4  "the SDC's response": the follower is the SDC versus a human-driven vehicle, the cutter is human in both.
    A larger yield_gain for the SDC would mean it yields more, which makes cutting in front of it cheaper.

Each: group means and medians with segment-clustered bootstrap intervals; regression of dv_F on the group with
the gap and F's speed at onset (splines), closing speed at onset, manoeuvre duration, peak lateral speed, side,
road type and mining status, clustered by segment; strata by mining status (cutter and follower both mined /
one / neither) and by gap at onset. Writes results/dev/interactions.json (aggregates only).
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.formula.api as smf

from womdcut import events, sample

COLS = ["uid", "dev", "valid", "junction", "is_sdc", "lag_is_sdc", "lag_track", "lag_id", "lag_id_on", "t_on", "t_x",
        "t_on_censored", "lag_gap_path_on", "lag_gap_path_x", "lag_v_rear_on", "lag_v_rear_x", "lag_closing_on",
        "peak_v_lat", "side", "lane_type_to", "cutter_in_ooi", "lag_in_ooi", "cutter_v_on", "object_id",
        "sdc_dist_lag_x"]
GAP_BINS = ((0, 10), (10, 20), (20, 40))


def load() -> pd.DataFrame:
    root = events.default_root() / "events" / sample.split()
    ev = pd.concat([pq.read_table(p, columns=COLS).to_pandas() for p in sorted(glob.glob(str(root / "part-*.parquet")))],
                   ignore_index=True)
    sample.check_split(ev["uid"])
    ev = ev[sample.keep(ev["dev"]) & ev["valid"] & ~ev["junction"] & ~ev["t_on_censored"] & (ev["lag_track"] >= 0)
            & (ev["lag_id_on"] == ev["lag_id"]) & (ev["lag_gap_path_on"] > 0) & (ev["lag_gap_path_on"] <= 40)].copy()
    ev = ev[np.isfinite(ev[["lag_v_rear_on", "lag_v_rear_x", "lag_closing_on", "t_x", "t_on"]]).all(axis=1)]
    ev["duration"] = ev["t_x"] - ev["t_on"]
    ev["dv_f"] = ev["lag_v_rear_x"] - ev["lag_v_rear_on"]
    ev["yield_gain"] = -ev["dv_f"] * ev["duration"] / 2.0
    ev["mining"] = np.where(ev["cutter_in_ooi"] & ev["lag_in_ooi"], "pair",
                            np.where(ev["cutter_in_ooi"] | ev["lag_in_ooi"], "one", "neither"))
    return ev


def boot(d: pd.DataFrame, stat, n_boot: int, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    codes, uids = pd.factorize(d["uid"])
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uids) + 1))
    vals = [stat(d.iloc[np.concatenate([order[starts[u]:starts[u + 1]] for u in rng.integers(0, len(uids), len(uids))])])
            for _ in range(n_boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def contrast(d: pd.DataFrame, group: str, n_boot: int) -> dict:
    a, b = d[d[group]], d[~d[group]]
    if len(a) < 15 or len(b) < 15:
        return {"n_sdc": len(a), "n_hdv": len(b)}

    def diff(x: pd.DataFrame) -> float:
        return float(x.loc[x[group], "dv_f"].mean() - x.loc[~x[group], "dv_f"].mean())

    return {"n_sdc": len(a), "n_hdv": len(b),
            "dv_f_mean": [round(float(a["dv_f"].mean()), 3), round(float(b["dv_f"].mean()), 3)],
            "dv_f_median": [round(float(a["dv_f"].median()), 3), round(float(b["dv_f"].median()), 3)],
            "diff_mean_dv_f": round(diff(d), 3), "diff_ci": boot(d, diff, n_boot),
            "yield_gain_median": [round(float(a["yield_gain"].median()), 3), round(float(b["yield_gain"].median()), 3)],
            "share_follower_speeds_up_0.5": [round(float((a["dv_f"] > 0.5).mean()), 3), round(float((b["dv_f"] > 0.5).mean()), 3)],
            "share_follower_slows_0.5": [round(float((a["dv_f"] < -0.5).mean()), 3), round(float((b["dv_f"] < -0.5).mean()), 3)],
            "gap_on_median": [round(float(a["lag_gap_path_on"].median()), 2), round(float(b["lag_gap_path_on"].median()), 2)],
            "follower_speed_on_median": [round(float(a["lag_v_rear_on"].median()), 2), round(float(b["lag_v_rear_on"].median()), 2)],
            "closing_on_median": [round(float(a["lag_closing_on"].median()), 2), round(float(b["lag_closing_on"].median()), 2)],
            "duration_median": [round(float(a["duration"].median()), 2), round(float(b["duration"].median()), 2)]}


def regression(d: pd.DataFrame, group: str) -> dict:
    x = d.assign(g=d[group].astype(int), freeway=(d["lane_type_to"] == 1).astype(int), left=(d["side"] == "left").astype(int))
    out = {}
    for name, f in (("basic", "dv_f ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration"),
                    ("full", "dv_f ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration"
                             " + peak_v_lat + left + freeway + C(mining)")):
        m = smf.ols(f, data=x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
        b, se = float(m.params["g"]), float(m.bse["g"])
        out[name] = {"coef_dv_f": round(b, 3), "ci": [round(b - 1.96 * se, 3), round(b + 1.96 * se, 3)], "n": int(m.nobs)}
    return out


def analyse(d: pd.DataFrame, group: str, n_boot: int) -> dict:
    return {"all": contrast(d, group, n_boot), "regression": regression(d, group),
            "by_mining": {m: contrast(d[d["mining"] == m], group, n_boot) for m in ("pair", "one", "neither")},
            "by_gap_on": {f"{lo}-{hi} m": contrast(d[(d["lag_gap_path_on"] > lo) & (d["lag_gap_path_on"] <= hi)], group, n_boot)
                          for lo, hi in GAP_BINS},
            "mining_share": {"sdc": d.loc[d[group], "mining"].value_counts(normalize=True).round(3).to_dict(),
                             "hdv": d.loc[~d[group], "mining"].value_counts(normalize=True).round(3).to_dict()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out_file = sample.output_file("interactions.json")      # refuses before any work if a confirmation result exists
    ev = load()
    res = {"note": sample.describe(), "events": len(ev)}
    b2 = ev[~ev["lag_is_sdc"]].copy()
    b2["cutter_is_sdc"] = b2["is_sdc"]
    res["B2_not_letting_the_sdc_in"] = analyse(b2, "cutter_is_sdc", a.boot)
    b4 = ev[~ev["is_sdc"]].copy()
    b4["follower_is_sdc"] = b4["lag_is_sdc"]
    res["B4_sdc_response"] = analyse(b4, "follower_is_sdc", a.boot)
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
