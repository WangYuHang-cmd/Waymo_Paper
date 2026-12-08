"""Stage 31: replication of the conference results, following docs/REPLICATION.md.

    python scripts/s31_replication.py [--split training] [--max-shard 134] [--boot 2000]

Reads the candidates of scripts/s30_replica.py and writes aggregates only:
    results/replication/replication.json   centre setting, its statistics, the seven criteria, de-duplication
    results/replication/family.csv         one row per reading of the rules (counts, medians, difference)
The centre setting is chosen from event counts, duration and left/right split BEFORE any gap is computed.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from dataclasses import asdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from womdcut import events, paths, replica

PUB = {"n_av": 706, "n_hdv": 3172, "duration": 0.60, "left_share": 297 / 706, "gap_av": 7.58, "gap_hdv": 9.57,
       "lt5_av": 0.091, "lt5_hdv": 0.144, "lt10_av": 0.680, "lt10_hdv": 0.518, "speed_av": 51.70, "speed_hdv": 37.72,
       "closing_share_av": 0.086, "matched_gap_av": 7.51, "matched_gap_hdv": 9.25, "n_scenarios": 25906}


def load(split: str, max_shard: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = events.default_root()
    scenes = pd.concat([pq.read_table(p, columns=["uid", "shard", "kept", "sdc_run_ge5", "ooi_a", "ooi_b", "n_ooi"]).to_pandas()
                        for p in sorted(glob.glob(str(root / "replica_scenes" / split / "part-*.parquet")))])
    scenes = scenes[scenes["shard"] <= max_shard]
    cand = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "replica" / split / "part-*.parquet")))])
    cand = cand[cand["uid"].isin(set(scenes.loc[scenes["kept"], "uid"]))].reset_index(drop=True)
    return cand, scenes


def selection_stats(ev: pd.DataFrame) -> dict:
    """The non-outcome statistics used to choose the centre setting (no gap, no speed, no group comparison of
    an outcome)."""
    av = ev[ev["target_is_sdc"]]
    n_av, n_hdv = len(av), len(ev) - len(av)
    out = {"n_av": n_av, "n_hdv": n_hdv, "duration": float(ev["duration"].median()) if len(ev) else math.nan,
           "left_share": float((av["side"] > 0).mean()) if n_av else math.nan}
    if n_av == 0 or n_hdv == 0:
        out["D"] = math.inf
    else:
        out["D"] = (abs(math.log(n_av / PUB["n_av"])) + abs(math.log(n_hdv / PUB["n_hdv"]))
                    + abs(out["duration"] - PUB["duration"]) / 0.1 + abs(out["left_share"] - PUB["left_share"]) / 0.1)
    return out


def departures(st: replica.Setting) -> int:
    """Number of departures from the most literal reading (tie-break of the centre choice)."""
    return int(st.axis != "target") + int(st.prox != "front") + int(st.n_pre != 5) + int(st.target_moving)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


def outcome_stats(ev: pd.DataFrame) -> dict:
    av, hd = ev[ev["target_is_sdc"]], ev[~ev["target_is_sdc"]]
    out: dict = {"n_av": len(av), "n_hdv": len(hd)}
    if len(av) < 5 or len(hd) < 5:
        return out
    for name, g in (("av", av), ("hdv", hd)):
        gap = g["gap"].to_numpy()
        out[f"gap_{name}"] = float(np.median(gap))
        out[f"lt5_{name}"] = float((gap < 5).mean())
        out[f"lt10_{name}"] = float((gap < 10).mean())
        out[f"b5_10_{name}"] = float(((gap >= 5) & (gap < 10)).mean())
        out[f"speed_{name}"] = float(g["cutin_speed_kmh"].median())
        out[f"speed_diff_{name}"] = float(g["speed_diff_kmh"].median())
        out[f"closing_share_{name}"] = float((g["closing"] > 0).mean())
        out[f"ttc_{name}"] = float(g["ttc"].median())
        out[f"n_ttc_{name}"] = int(g["ttc"].notna().sum())
        out[f"duration_{name}"] = float(g["duration"].median())
        out[f"lead_drop_{name}"] = float(g["lead_drop_kmh"].median())
        for k in ("dmin_gap", "dmin_center", "dmin_net"):
            out[f"{k}_{name}"] = float(g[k].median())
        m = g[(g["target_speed_kmh"] >= 40) & (g["target_speed_kmh"] <= 65)]
        out[f"matched_n_{name}"] = len(m)
        out[f"matched_gap_{name}"] = float(m["gap"].median()) if len(m) else math.nan
    out["gap_diff"] = out["gap_av"] - out["gap_hdv"]
    out["matched_diff"] = out["matched_gap_av"] - out["matched_gap_hdv"]
    a, b = av["gap"].to_numpy(), hd["gap"].to_numpy()
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    out.update(mw_u=float(mw.statistic), mw_p=float(mw.pvalue), cohen_d=float((a.mean() - b.mean()) / pooled),
               cliffs_delta=cliffs_delta(a, b), left_av=int((av["side"] > 0).sum()), right_av=int((av["side"] < 0).sum()))
    return out


def cluster_bootstrap(ev: pd.DataFrame, n_boot: int, seed: int = 1) -> dict:
    """Percentile intervals of the group medians and their difference, resampling scenarios (uid)."""
    rng = np.random.default_rng(seed)
    codes, uids = pd.factorize(ev["uid"])
    gap, is_av = ev["gap"].to_numpy(), ev["target_is_sdc"].to_numpy()
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uids) + 1))
    res = np.empty((n_boot, 3))
    for b in range(n_boot):
        pick = rng.integers(0, len(uids), len(uids))
        idx = np.concatenate([order[starts[u]:starts[u + 1]] for u in pick])
        g, a = gap[idx], is_av[idx]
        m_av = np.median(g[a]) if a.any() else np.nan
        m_hd = np.median(g[~a]) if (~a).any() else np.nan
        res[b] = (m_av, m_hd, m_av - m_hd)
    lo, hi = np.nanpercentile(res, [2.5, 97.5], axis=0)
    return {"gap_av_ci": [float(lo[0]), float(hi[0])], "gap_hdv_ci": [float(lo[1]), float(hi[1])],
            "gap_diff_ci": [float(lo[2]), float(hi[2])]}


def criteria(o: dict) -> dict:
    return {
        "R1 median gap difference in [-3.0, -1.0] m": bool(-3.0 <= o["gap_diff"] <= -1.0),
        "R2 group medians within 1.0 m of 7.58 and 9.57": bool(abs(o["gap_av"] - 7.58) <= 1.0 and abs(o["gap_hdv"] - 9.57) <= 1.0),
        "R3 share under 5 m lower for SDC targets": bool(o["lt5_av"] < o["lt5_hdv"]),
        "R4 share in 5-10 m higher for SDC targets by >= 10 points": bool(o["b5_10_av"] - o["b5_10_hdv"] >= 0.10),
        "R5 median cut-in speed higher for SDC targets": bool(o["speed_av"] > o["speed_hdv"]),
        "R6 target faster than cutter in 8.6% +- 5 points of SDC events": bool(abs(o["closing_share_av"] - 0.086) <= 0.05),
        "R7 difference negative for target speeds of 40-65 km/h": bool(o["matched_diff"] < 0),
    }


def mining_breakdown(ev: pd.DataFrame, scenes: pd.DataFrame) -> dict:
    """Reconciliation, computed after the protocol results: the centre events split by whether cutter and target
    are the scenario's mined objects_of_interest ("pair": both, "one": exactly one, "none")."""
    e = ev.merge(scenes[["uid", "ooi_a", "ooi_b", "n_ooi"]], on="uid", how="left")
    c_in = (e["cutter_id"] == e["ooi_a"]) | (e["cutter_id"] == e["ooi_b"])
    t_in = (e["target_id"] == e["ooi_a"]) | (e["target_id"] == e["ooi_b"])
    e["mined"] = np.where(c_in & t_in, "pair", np.where(c_in | t_in, "one", "none"))
    out: dict = {"share_of_scenarios_with_mined_objects": float((scenes.loc[scenes["kept"], "n_ooi"] > 0).mean())}
    for name, g in (("av", e[e["target_is_sdc"]]), ("hdv", e[~e["target_is_sdc"]])):
        out[f"share_pair_{name}"] = float((g["mined"] == "pair").mean()) if len(g) else math.nan
        for m in ("pair", "one", "none"):
            x = g.loc[g["mined"] == m, "gap"].to_numpy()
            out[f"{name}_{m}"] = {"n": int(x.size)} if x.size < 15 else {
                "n": int(x.size), "gap_median": float(np.median(x)), "gap_q25": float(np.percentile(x, 25)),
                "gap_q75": float(np.percentile(x, 75)), "share_5_to_9m": float(((x >= 5) & (x < 9)).mean()),
                "t_e_median_step": float(g.loc[g["mined"] == m, "t_e"].median())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="training")
    ap.add_argument("--max-shard", type=int, default=134)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    cand, scenes = load(a.split, a.max_shard)
    n_scen = int(scenes["kept"].sum())
    print(f"scenarios in shards 0-{a.max_shard}: {len(scenes)}, passing the speed filter: {n_scen} (paper: {PUB['n_scenarios']}); "
          f"candidate rows: {len(cand)}", flush=True)

    # ---- step 1: choose the centre from non-outcome statistics only
    fam = replica.family()
    selected = {st: replica.select(cand, st) for st in fam}
    sel = {st: selection_stats(ev) for st, ev in selected.items()}
    centre = min(fam, key=lambda st: (round(sel[st]["D"], 6), departures(st), fam.index(st)))
    print(f"centre setting: {centre.label()}  ->  {sel[centre]}", flush=True)

    # ---- step 2: outcomes of the centre
    ev = selected[centre]
    out = outcome_stats(ev)
    out.update(cluster_bootstrap(ev, a.boot))
    crit = criteria(out)
    dedup = ev.drop_duplicates("phys_key")
    out_dd = outcome_stats(dedup)
    out_dd.update(cluster_bootstrap(dedup, a.boot))

    # ---- step 3: the whole family
    rows = []
    for st in fam:
        o = outcome_stats(selected[st])
        rows.append({**asdict(st), "label": st.label(), **sel[st],
                     **{k: o.get(k, math.nan) for k in ("gap_av", "gap_hdv", "gap_diff", "lt5_av", "lt5_hdv", "b5_10_av",
                                                        "b5_10_hdv", "speed_av", "speed_hdv", "closing_share_av",
                                                        "matched_diff", "mw_p", "cliffs_delta")},
                     "n_av_dedup": int(selected[st].drop_duplicates("phys_key")["target_is_sdc"].sum())})
    famdf = pd.DataFrame(rows)
    ok = famdf[(famdf["n_av"] >= 100) & (famdf["n_hdv"] >= 100)]
    fam_summary = {
        "settings": len(famdf), "settings_with_100_events_per_group": len(ok),
        "share_negative_difference": float((ok["gap_diff"] < 0).mean()),
        "gap_diff_min_median_max": [float(ok["gap_diff"].min()), float(ok["gap_diff"].median()), float(ok["gap_diff"].max())],
        "gap_av_range": [float(ok["gap_av"].min()), float(ok["gap_av"].max())],
        "gap_hdv_range": [float(ok["gap_hdv"].min()), float(ok["gap_hdv"].max())],
        "n_av_range": [int(ok["n_av"].min()), int(ok["n_av"].max())],
        "n_hdv_range": [int(ok["n_hdv"].min()), int(ok["n_hdv"].max())],
        "published_gap_av_in_range": bool(ok["gap_av"].min() <= PUB["gap_av"] <= ok["gap_av"].max()),
        "published_gap_hdv_in_range": bool(ok["gap_hdv"].min() <= PUB["gap_hdv"] <= ok["gap_hdv"].max()),
        "published_difference_in_range": bool(ok["gap_diff"].min() <= -1.99 <= ok["gap_diff"].max()),
    }

    res = {"data": {"split": a.split, "shards": f"0-{a.max_shard}", "scenarios": len(scenes), "scenarios_kept": n_scen,
                    "scenarios_published": PUB["n_scenarios"]},
           "published": PUB, "centre": {"setting": asdict(centre), "label": centre.label(), "selection": sel[centre]},
           "centre_outcomes": out, "criteria": crit, "criteria_passed": int(sum(crit.values())),
           "centre_dedup": {"events": len(dedup), "duplicates_removed": len(ev) - len(dedup), **out_dd},
           "family": fam_summary, "mining": mining_breakdown(ev, scenes)}
    out_dir = paths.RESULTS / "replication"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "replication.json", "w") as fh:
        json.dump(res, fh, indent=1)
    famdf.to_csv(out_dir / "family.csv", index=False, float_format="%.4f")

    print("\ncentre outcomes (published in brackets):")
    for k, p in (("gap_av", 7.58), ("gap_hdv", 9.57), ("gap_diff", -1.99), ("lt5_av", 0.091), ("lt5_hdv", 0.144),
                 ("lt10_av", 0.680), ("lt10_hdv", 0.518), ("speed_av", 51.70), ("speed_hdv", 37.72),
                 ("speed_diff_av", 6.90), ("speed_diff_hdv", 3.83), ("closing_share_av", 0.086), ("duration_av", 0.60),
                 ("duration_hdv", 0.60), ("lead_drop_av", 2.42), ("lead_drop_hdv", 1.42), ("dmin_center_av", 12.10),
                 ("dmin_center_hdv", 13.21), ("ttc_av", 10.22), ("ttc_hdv", 8.34), ("matched_gap_av", 7.51),
                 ("matched_gap_hdv", 9.25), ("mw_p", 5.76e-8), ("cohen_d", -0.224), ("cliffs_delta", -0.14)):
        print(f"  {k:18s} {out[k]:10.4g}   [{p}]")
    print("  CIs:", out["gap_av_ci"], out["gap_hdv_ci"], out["gap_diff_ci"], " left/right:", out["left_av"], out["right_av"],
          " matched n:", out["matched_n_av"], out["matched_n_hdv"], " ttc n:", out["n_ttc_av"], out["n_ttc_hdv"])
    for k, v in crit.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"after de-duplication: {len(dedup)} events ({len(ev) - len(dedup)} duplicates removed); "
          f"n {out_dd['n_av']} / {out_dd['n_hdv']}; gap {out_dd['gap_av']:.2f} vs {out_dd['gap_hdv']:.2f}, diff {out_dd['gap_diff']:.2f} {out_dd['gap_diff_ci']}")
    print("family:", json.dumps(fam_summary))
    print("mining status of the centre events (reconciliation, not part of the protocol):")
    for k, v in res["mining"].items():
        print(f"  {k}: {v if not isinstance(v, dict) else {a_: (round(b_, 2) if isinstance(b_, float) else b_) for a_, b_ in v.items()}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
