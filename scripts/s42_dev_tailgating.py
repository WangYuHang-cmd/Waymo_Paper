"""Stage 42: do human drivers follow the SDC more closely than other vehicles? DEVELOPMENT subset only.

    python scripts/s42_dev_tailgating.py [--boot 1000]

Exploratory; it shapes the analysis plan, which is then run once on the other 85% and the validation split.
Episodes from scripts/s21_following.py (setting "main": same lane, same leader, no lane change, spacing <= 85 m,
both vehicles >= 5 m/s; primary minimum duration 10 s). Groups: SDC-led (the leader is the SDC) and HDV-led
(neither vehicle is the SDC); SDC-following episodes are the SDC's own headway, a reference for its driving style.

Episode outcomes: median time headway (thw_median), minimum headway, share of time below 1 s and 0.5 s.
Comparisons: raw; by follower speed; within segments (segments with both groups); by mining status (follower and
leader both objects_of_interest / one / neither); regression of log median headway on SDC-led with follower speed
(spline), mean closing speed, road type, junction share and mining status, clustered by segment; measurement
checks (SDC box 0.3 m longer than the car, HDV pairs near the SDC only); minimum-duration and setting variants;
what the follower does next (lane change within 5 s, later cut-in in front of the former leader).
Writes results/dev/tailgating.json (aggregates only).
"""
from __future__ import annotations

import argparse
import glob
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.formula.api as smf

from womdcut import events, paths

BOX_EXCESS = 0.3      # m, plausible excess of the SDC's box over the car's rear (5.29 m box, 4.68 m car)
SPEED_BANDS = ((5, 10), (10, 15), (15, 20), (20, 40))


def load() -> pd.DataFrame:
    root = events.default_root() / "following" / "training_20s"
    df = pd.concat([pq.read_table(p).to_pandas() for p in sorted(glob.glob(str(root / "part-*.parquet")))
                    if pq.read_metadata(p).num_columns > 1], ignore_index=True)
    return df[df["dev"]].copy()


def boot_ci(df: pd.DataFrame, stat, n_boot: int, seed: int = 11) -> list[float]:
    """95% percentile interval of stat(df), resampling segments (uid)."""
    rng = np.random.default_rng(seed)
    codes, uids = pd.factorize(df["uid"])
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uids) + 1))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uids), len(uids))
        idx = np.concatenate([order[starts[u]:starts[u + 1]] for u in pick])
        vals.append(stat(df.iloc[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def contrast(d: pd.DataFrame, n_boot: int, outcome: str = "thw_median") -> dict:
    sdc, hdv = d[d["leader_is_sdc"]], d[~d["leader_is_sdc"]]
    if len(sdc) < 15 or len(hdv) < 15:
        return {"n_sdc_led": len(sdc), "n_hdv_led": len(hdv)}

    def diff(x: pd.DataFrame) -> float:
        a, b = x.loc[x["leader_is_sdc"], outcome], x.loc[~x["leader_is_sdc"], outcome]
        return float(np.median(a) - np.median(b)) if len(a) and len(b) else math.nan

    out = {"n_sdc_led": len(sdc), "n_hdv_led": len(hdv),
           f"{outcome}_sdc_led": round(float(sdc[outcome].median()), 3), f"{outcome}_hdv_led": round(float(hdv[outcome].median()), 3),
           "diff": round(diff(d), 3), "diff_ci": boot_ci(d, diff, n_boot)}
    for lev in ("1", "0.5"):
        col = f"share_thw_lt_{lev}"
        out[f"time_share_below_{lev}s"] = [round(float(sdc[col].mean()), 3), round(float(hdv[col].mean()), 3)]
        out[f"episodes_ever_below_{lev}s"] = [round(float((sdc[col] > 0).mean()), 3), round(float((hdv[col] > 0).mean()), 3)]
    return out


def within_segment(d: pd.DataFrame, n_boot: int) -> dict:
    """Mean over segments of (mean log headway of SDC-led episodes - mean log headway of HDV-led episodes)."""
    x = d.assign(lt=np.log(d["thw_median"]))
    g = x.groupby(["uid", "leader_is_sdc"])["lt"].mean().unstack()
    g = g.dropna()
    if len(g) < 15:
        return {"segments": len(g)}
    delta = (g[True] - g[False]).to_numpy()
    rng = np.random.default_rng(5)
    boots = [float(np.mean(rng.choice(delta, delta.size))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"segments": len(g), "mean_log_ratio": round(float(delta.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "ratio": round(float(np.exp(delta.mean())), 3)}


def regression(d: pd.DataFrame) -> dict:
    x = d.assign(lt=np.log(d["thw_median"]), sdc=d["leader_is_sdc"].astype(int),
                 freeway=(d["lane_type"] == 1).astype(int),
                 limit=d["speed_limit_mph"].fillna(d["speed_limit_mph"].median()))
    x["mining"] = np.where(x["follower_in_ooi"] & x["leader_in_ooi"], "pair",
                           np.where(x["follower_in_ooi"] | x["leader_in_ooi"], "one", "neither"))
    formulas = {
        "speed_only": "lt ~ sdc + bs(v_f_mean, df=4)",
        "full": "lt ~ sdc + bs(v_f_mean, df=4) + closing_mean + freeway + junction_share + limit + C(mining)",
    }
    out = {}
    for name, f in formulas.items():
        m = smf.ols(f, data=x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
        b, se = float(m.params["sdc"]), float(m.bse["sdc"])
        out[name] = {"coef_log": round(b, 4), "ci_log": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
                     "ratio": round(math.exp(b), 3), "ratio_ci": [round(math.exp(b - 1.96 * se), 3), round(math.exp(b + 1.96 * se), 3)],
                     "n": int(m.nobs)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    all_dev = load()
    res: dict = {"note": "exploratory, development subset (15% of shards)", "episodes_dev_all_settings": len(all_dev)}
    main_ = all_dev[(all_dev["config"] == "main") & ~all_dev["follower_is_sdc"]]
    bad = main_["gap_min"] < 0
    res["excluded_negative_gap"] = int(bad.sum())
    main_ = main_[~bad]
    d = main_[main_["duration"] >= 10.0 - 1e-9].copy()
    res["primary"] = {"definition": "setting main, duration >= 10 s", **contrast(d, a.boot)}
    res["primary_thw_min"] = contrast(d, a.boot, "thw_min")
    res["by_follower_speed"] = {f"{lo}-{hi} m/s": contrast(d[(d["v_f_mean"] >= lo) & (d["v_f_mean"] < hi)], a.boot)
                                for lo, hi in SPEED_BANDS}
    res["within_segment"] = within_segment(d, a.boot)
    mining = np.where(d["follower_in_ooi"] & d["leader_in_ooi"], "pair", np.where(d["follower_in_ooi"] | d["leader_in_ooi"], "one", "neither"))
    res["mining_share"] = {"sdc_led": pd.Series(mining[d["leader_is_sdc"].to_numpy()]).value_counts(normalize=True).round(3).to_dict(),
                           "hdv_led": pd.Series(mining[~d["leader_is_sdc"].to_numpy()]).value_counts(normalize=True).round(3).to_dict()}
    res["by_mining"] = {m: contrast(d[mining == m], a.boot) for m in ("pair", "one", "neither")}
    res["regression"] = regression(d)
    # driving style and context of the two groups
    ctx = {}
    for name, g in (("sdc_led", d[d["leader_is_sdc"]]), ("hdv_led", d[~d["leader_is_sdc"]])):
        lim = g["speed_limit_mph"] * 0.44704
        ctx[name] = {"follower_speed_median": round(float(g["v_f_mean"].median()), 2),
                     "leader_speed_median": round(float(g["v_l_mean"].median()), 2),
                     "leader_speed_over_limit_median": round(float((g["v_l_mean"] / lim).median()), 3),
                     "share_follower_closing_in": round(float((g["closing_mean"] > 0.2).mean()), 3),
                     "share_freeway": round(float((g["lane_type"] == 1).mean()), 3),
                     "junction_share_mean": round(float(g["junction_share"].mean()), 3),
                     "leader_min_accel_median": round(float(g["a_l_min"].median()), 2),
                     "duration_median": round(float(g["duration"].median()), 2)}
    res["context"] = ctx
    sdc_follows = all_dev[(all_dev["config"] == "main") & all_dev["follower_is_sdc"] & (all_dev["duration"] >= 10.0 - 1e-9)]
    res["sdc_as_follower"] = {"n": len(sdc_follows), "thw_median": round(float(sdc_follows["thw_median"].median()), 3),
                              "hdv_led_thw_median": res["primary"].get("thw_median_hdv_led")}
    # measurement checks
    adj = d.copy()
    adj.loc[adj["leader_is_sdc"], "thw_median"] += BOX_EXCESS / adj.loc[adj["leader_is_sdc"], "v_f_mean"]
    res["check_sdc_box_0.3m_longer"] = contrast(adj, a.boot)
    near = d[d["leader_is_sdc"] | (d["sdc_dist_mean"] <= 40.0)]
    res["check_hdv_pairs_within_40m_of_sdc"] = contrast(near, a.boot)
    # variants
    res["variants"] = {
        "duration_ge_3s": contrast(main_[main_["duration"] >= 3.0 - 1e-9], a.boot),
        "duration_ge_15s": contrast(main_[main_["duration"] >= 15.0 - 1e-9], a.boot),
        "spacing_le_45m": contrast(all_dev[(all_dev["config"] == "s45") & ~all_dev["follower_is_sdc"] & (all_dev["duration"] >= 10.0 - 1e-9)
                                           & (all_dev["gap_min"] >= 0)], a.boot),
        "speed_ge_3": contrast(all_dev[(all_dev["config"] == "v3") & ~all_dev["follower_is_sdc"] & (all_dev["duration"] >= 10.0 - 1e-9)
                                       & (all_dev["gap_min"] >= 0)], a.boot),
    }
    # what the follower does next (episodes of 3 s or more, so that short close-following spells count)
    nxt = {}
    for name, g in (("sdc_led", main_[main_["leader_is_sdc"]]), ("hdv_led", main_[~main_["leader_is_sdc"]])):
        close = g[g["thw_min"] < 1.0]
        nxt[name] = {"episodes": len(g), "lane_change_within_5s": round(float((g["f_lc_after_s"] <= 5.0).mean()), 4),
                     "cut_in_front_of_former_leader": round(float(g["f_cut_in_front_of_leader"].mean()), 4),
                     "close_episodes": len(close),
                     "close_then_lane_change_within_5s": round(float((close["f_lc_after_s"] <= 5.0).mean()), 4) if len(close) else None,
                     "end_reasons": g["end_reason"].value_counts(normalize=True).round(3).to_dict()}
    res["what_next"] = nxt
    out = paths.RESULTS / "dev"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tailgating.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
