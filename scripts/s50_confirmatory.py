"""Stage 50: the confirmatory family of prereg/ANALYSIS_PLAN.md (H1-H5) with Holm's correction.

    WOMD_SAMPLE=confirm python scripts/s50_confirmatory.py   # once, after the plan is frozen (git tag prereg-v1)
    python scripts/s50_confirmatory.py                       # the same code on the development subset (dry run)

H1 (B1)  human drivers start cut-ins in front of the SDC more readily than in front of human followers:
         Mantel-Haenszel odds ratio within segment x lag-gap band x cutter-speed band (s46.mantel_haenszel) over the
         opportunity rows of s45 with the cutter within 60 m of the SDC and neither participant mined.
H2 (B4)  the SDC gives way more while a human cuts in: response = a_during - a_before (s44), SDC vs human followers.
H3 (B4)  the SDC brakes harder after the crossing: f_min_after (s44), SDC vs human followers.
H4 (B4)  the SDC drops back further after the crossing: open_3 (s48), SDC vs human followers.
H5 (B2)  human followers resist the SDC's lane changes more: response (s44) of human followers when the cutter is
         the SDC vs a human.
H2-H5 use the events of s43 with neither participant mined; OLS of the measure on the group indicator with gap and
follower speed at onset (cubic B-splines, 4 df), closing speed at onset and the duration of the lateral approach
(H4 also the headway at the crossing, spline), standard errors clustered by segment. H1: standard error of the log
odds ratio from BOOT segment bootstrap draws. Two-sided p-values from the normal distribution; Holm's step-down over
H1-H5 at ALPHA. Equivalence (two one-sided tests at 0.05: the 90% interval inside the bounds): odds ratio
0.80-1.25; +-0.10 m/s^2 (H2, H3, H5); +-0.10 s (H4). Decision: "difference" if the Holm-adjusted p < ALPHA,
"equivalent" if the 90% interval lies inside the bounds, "inconclusive" otherwise; `bullying_direction` says
whether the estimate points the way the bullying reading predicts (H1 > 1, H2 < 0, H3 < 0, H4 > 0, H5 > 0).
Writes results/<sample>/confirmatory.json with the code version.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from womdcut import paths, sample

_here = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _here / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s46 = _load("s46", "s46_dev_cutin_checks.py")
s48 = _load("s48", "s48_dev_headway_recovery.py")
s44, s43 = s48.s44, s48.s43

ALPHA = 0.05
BOOT = 2000
NEAR = 60.0
BASE = "y ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration"
# id: (behaviour, scale, lower bound, upper bound, sign of the bullying reading)
SPEC = {"H1": ("B1 cut-in readiness, odds ratio", "log", 0.80, 1.25, +1),
        "H2": ("B4 SDC gives way during the cut-in, m/s^2", "linear", -0.10, 0.10, -1),
        "H3": ("B4 SDC's hardest braking after the crossing, m/s^2", "linear", -0.10, 0.10, -1),
        "H4": ("B4 SDC drops back in the 3 s after the crossing, s", "linear", -0.10, 0.10, +1),
        "H5": ("B2 followers resist the SDC's lane change, m/s^2", "linear", -0.10, 0.10, +1)}


def h1() -> dict:
    d = s46.s45.load()
    d = d[(d["sdc_dist"] <= NEAR) & (d["mining"] == "neither")]
    draws: list[float] = []
    r = s46.mantel_haenszel(d, BOOT, draws_out=draws)
    lb = np.log(np.asarray(draws))
    return {"estimate": r["log_odds_ratio"], "se": float(np.std(lb[np.isfinite(lb)], ddof=1)),
            "n_sdc": r["cut_ins_in_those_strata"]["sdc"], "n_hdv": r["cut_ins_in_those_strata"]["hdv"],
            "segments": r["segments_with_both"], "percentile_ci_or": r["ci"]}


def ols(d: pd.DataFrame, group: str, col: str, with_thw0: bool = False) -> dict:
    x = d[(d["mining"] == "neither") & np.isfinite(d[col])]
    if with_thw0:
        x = x[np.isfinite(x["thw_0"])]
    x = x.assign(g=x[group].astype(int), y=x[col])
    m = smf.ols(BASE + (" + bs(thw_0, df=4)" if with_thw0 else ""), data=x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    return {"estimate": float(m.params["g"]), "se": float(m.bse["g"]), "n_sdc": int(x["g"].sum()),
            "n_hdv": int(len(x) - x["g"].sum())}


def holm(p: list[float]) -> list[float]:
    order, out, running = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def decide(res: dict) -> dict:
    ids = list(SPEC)
    for h in ids:
        r = res[h]
        r["p"] = float(2 * norm.sf(abs(r["estimate"] / r["se"])))
    for h, ph in zip(ids, holm([res[h]["p"] for h in ids]), strict=True):
        what, scale, lo, hi, sign = SPEC[h]
        r = res[h]
        b, se = r["estimate"], r["se"]
        ci95, ci90 = [b - 1.96 * se, b + 1.96 * se], [b - 1.645 * se, b + 1.645 * se]
        if scale == "log":
            b, ci95, ci90 = math.exp(b), [math.exp(v) for v in ci95], [math.exp(v) for v in ci90]
        r.update(what=what, value=round(b, 4), ci95=[round(v, 4) for v in ci95], ci90=[round(v, 4) for v in ci90],
                 bounds=[lo, hi], p_holm=ph,
                 decision="difference" if ph < ALPHA else ("equivalent" if lo < ci90[0] and ci90[1] < hi else "inconclusive"),
                 bullying_direction=bool(sign * (math.log(b) if scale == "log" else b) > 0))
    return res


def main() -> int:
    ev = s43.load()
    ev = s44.measure(ev)
    human_cutter = ev[~ev["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    human_follower = ev[~ev["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"])
    hc = s48.measure(human_cutter[[c for c in human_cutter.columns if c not in ("a_before", "a_during", "response")]])
    res = {"H1": h1(),
           "H2": ols(human_cutter, "follower_is_sdc", "response"),
           "H3": ols(human_cutter, "follower_is_sdc", "f_min_after"),
           "H4": ols(hc, "follower_is_sdc", "open_3", with_thw0=True),
           "H5": ols(human_follower, "cutter_is_sdc", "response")}
    out = {"note": sample.describe(), "provenance": sample.provenance(), "alpha": ALPHA, "boot": BOOT,
           "hypotheses": decide(res)}
    d = paths.RESULTS / sample.name()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "confirmatory.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
