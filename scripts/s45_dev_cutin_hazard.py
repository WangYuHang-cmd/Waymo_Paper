"""Stage 45: do human drivers cut in front of the SDC more readily? Behaviour B1, DEVELOPMENT subset only.

    python scripts/s45_dev_cutin_hazard.py

Exploratory. Opportunity rows of scripts/s22_opportunity.py --dev-only (one row per candidate cutter, side and 0.5 s
instant, eligibility from the past only), human cutters only, the target-lane follower F fully behind the cutter
(lag gap > 0). Outcome y_on: the cutter starts a lane change into that lane in the next 0.5 s.

Weighted logistic regression of y_on on F being the SDC (rows were sampled with weight 1 / 0.25 unless F is the SDC
or the row has an outcome), clustered by segment. The odds ratio approximates the ratio of cut-in hazards, the
event being rare per 0.5 s.
    total    offered gaps (lag gap spline, lead gap spline and presence), the cutter's speed, its own leader's
             headway (and presence), lane end within 100 m, side, road type, junction
    direct   total + F's closing speed (v_F - v_C) and acceleration, the cutter's acceleration
Strata: all rows; without the mined pair (cutter and F both objects of interest); neither mined; without the
segment centre (8.5-12.5 s), where mined interactions sit. Sensitivity: the outcome counted only when F is still
the follower at the crossing. Descriptive: weighted cut-ins per 1,000 opportunity-seconds by lag-gap band.
Writes results/dev/cutin_hazard.json (aggregates only).
"""
from __future__ import annotations

import argparse
import glob
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
import statsmodels.formula.api as smf

from womdcut import events, paths, sample

GAP_BANDS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 60))
TOTAL = ("y ~ sdc + bs(lag_gap, df=5) + bs(lead_gap_f, df=4) + has_lead + bs(v_c, df=4) + own_thw_f + has_own"
         " + lane_end_100 + left + freeway + junction")
DIRECT = TOTAL + " + closing_lag + a_f + a_c_f"


def load() -> pd.DataFrame:
    dev = sample.name() == "dev"
    root = events.default_root() / ("opportunity_dev" if dev else "opportunity") / "training_20s"
    d = pd.concat([pq.read_table(p, filters=[("dev", "==", dev)]).to_pandas() for p in sorted(glob.glob(str(root / "part-*.parquet")))
                   if pq.read_metadata(p).num_columns > 1], ignore_index=True)
    d = d[sample.keep(d["dev"]) & ~d["cutter_is_sdc"] & (d["lag_gap"] > 0) & np.isfinite(d["v_c"]) & np.isfinite(d["v_f"])].copy()
    d["v_c"] = d["v_c"].clip(3.0, 35.0)        # a few tracks jump (up to 83 m/s): keep the speed spline finite
    d["y"] = d["y_on"].astype(int)
    d["sdc"] = d["follower_is_sdc"].astype(int)
    d["has_lead"] = np.isfinite(d["lead_gap"]).astype(int)
    d["lead_gap_f"] = d["lead_gap"].fillna(100.0).clip(-5, 100)
    own_thw = d["own_lead_gap"] / d["v_c"].clip(lower=1.0)
    d["has_own"] = np.isfinite(own_thw).astype(int)
    d["own_thw_f"] = own_thw.fillna(10.0).clip(-1, 10)
    d["lane_end_100"] = (d["lane_end_ahead"] < 100).astype(int)
    d["left"] = (d["side"] == "left").astype(int)
    d["freeway"] = (d["lane_type_a"] == 1).astype(int)
    d["junction"] = d["junction"].astype(int)
    d["a_f"] = d["a_f"].fillna(0.0).clip(-5, 5)
    d["a_c_f"] = d["a_c"].fillna(0.0).clip(-5, 5)
    d["mining"] = np.where(d["cutter_in_ooi"] & d["follower_in_ooi"], "pair",
                           np.where(d["cutter_in_ooi"] | d["follower_in_ooi"], "one", "neither"))
    return d


def fit(d: pd.DataFrame, formula: str, outcome: str = "y") -> dict:
    try:
        return _fit(d, formula, outcome)
    except np.linalg.LinAlgError as exc:          # a degenerate stratum: report instead of failing
        return {"error": f"{type(exc).__name__}: {exc}"}


def _fit(d: pd.DataFrame, formula: str, outcome: str = "y") -> dict:
    x = d.assign(y=d[outcome])
    n_ev = int(x["y"].sum())
    n_ev_sdc = int(x.loc[x["sdc"] == 1, "y"].sum())
    if n_ev_sdc < 5 or n_ev < 30:
        return {"events": n_ev, "events_sdc": n_ev_sdc}
    m = smf.glm(formula, data=x, family=sm.families.Binomial(), freq_weights=x["weight"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    b, se = float(m.params["sdc"]), float(m.bse["sdc"])
    return {"odds_ratio": round(math.exp(b), 3), "ci": [round(math.exp(b - 1.96 * se), 3), round(math.exp(b + 1.96 * se), 3)],
            "events": n_ev, "events_sdc": n_ev_sdc, "rows": len(x)}


def rates(d: pd.DataFrame) -> dict:
    out = {}
    for lo, hi in GAP_BANDS:
        b = d[(d["lag_gap"] > lo) & (d["lag_gap"] <= hi)]
        r = {}
        for name, g in (("sdc", b[b["sdc"] == 1]), ("hdv", b[b["sdc"] == 0])):
            secs = 0.5 * g["weight"].sum()
            r[name] = {"cut_ins": int(g["y"].sum()), "opportunity_s": round(float(secs), 1),
                       "per_1000_s": round(float(1000 * (g["y"] * g["weight"]).sum() / secs), 2) if secs else None}
        out[f"{lo}-{hi} m"] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    d = load()
    res: dict = {"note": sample.describe(), "rows": len(d), "rows_sdc_follower": int(d["sdc"].sum()),
                 "cut_ins": int(d["y"].sum()), "cut_ins_sdc_follower": int(d.loc[d["sdc"] == 1, "y"].sum()),
                 "rates_by_lag_gap": rates(d)}
    strata = {"all": d, "without_mined_pair": d[d["mining"] != "pair"], "neither_mined": d[d["mining"] == "neither"],
              "without_segment_centre": d[(d["t"] < 8.5) | (d["t"] > 12.5)]}
    res["models"] = {name: {"total": fit(x, TOTAL), "direct": fit(x, DIRECT)} for name, x in strata.items()}
    d2 = d.assign(y2=(d["y_on"] & (d["ev_lag_is_f"] == True)).astype(int))  # noqa: E712  (nullable column)
    res["models"]["all_outcome_f_still_behind_at_crossing"] = {"total": fit(d2, TOTAL, "y2"), "direct": fit(d2, DIRECT, "y2")}
    res["mining_share_of_cut_ins"] = {
        "sdc": d.loc[(d["sdc"] == 1) & (d["y"] == 1), "mining"].value_counts(normalize=True).round(3).to_dict(),
        "hdv": d.loc[(d["sdc"] == 0) & (d["y"] == 1), "mining"].value_counts(normalize=True).round(3).to_dict()}
    out = paths.RESULTS / sample.name()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cutin_hazard.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
