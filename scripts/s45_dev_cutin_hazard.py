"""Stage 45: do human drivers cut in front of the SDC more readily? Behaviour B1, DEVELOPMENT subset only.

    python scripts/s45_dev_cutin_hazard.py

Exploratory. Opportunity rows of scripts/s22_opportunity.py (one row per candidate cutter, side, 0.5 s instant and
target-lane follower, eligibility from the past only), human cutters only, the target-lane follower F fully behind the cutter
(lag gap > 0). Outcome y_on: the cutter starts a lane change into that lane in the next 0.5 s.

The opportunity table is the full risk set (s22 --keep-other 1.0, every weight 1), collapsed to one row per
opportunity and one credit per lane change (womdcut.opportunity.one_row_per_opportunity). Logistic regression of y_on on F
being the SDC, clustered by segment, fitted to thin(): every row whose F is the SDC or that has a cut-in, and a fixed
25% of the other rows (weight 4), chosen by a hash of the row's identity (weighted likelihoods stay consistent under
this sampling; it keeps the fits within memory on the confirmation part). Rates use every row. The odds ratio
approximates the ratio of cut-in hazards, the event being rare per 0.5 s.
    total    offered gaps (lag gap spline, lead gap spline and presence), the cutter's speed, its own leader's
             headway (and presence), lane end within 100 m, side, road type, junction
    direct   total + F's closing speed (v_F - v_C) and acceleration, the cutter's acceleration
Strata: all rows; without the mined pair (cutter and F both objects of interest); neither mined; without the
segment centre (8.5-12.5 s), where mined interactions sit. Sensitivity: the outcome counted only when F is still
the follower at the crossing. Descriptive: weighted cut-ins per 1,000 opportunity-seconds by lag-gap band.
Deviation D1 (prereg/DEVIATIONS.md, memory only): rows are read one stored part at a time (parts()), the sums are
accumulated per part, only the thinned rows of the fits are kept, and the logistic fits run statsmodels' algorithm
in row blocks (logit_cluster; identical estimates and standard errors at a fraction of the memory).
Writes results/dev/cutin_hazard.json (aggregates only).
"""
from __future__ import annotations

import argparse
import glob
import json
import math

import numpy as np
import pandas as pd
import patsy
import pyarrow.parquet as pq
import statsmodels.api as sm

from womdcut import events, opportunity, sample

GAP_BANDS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 60))
THIN = 4                  # thin(): one in THIN of the human-follower rows without a cut-in, weight THIN
CHUNK = 200_000           # rows per block of the least-squares and Hessian computations (deviation D1)
LEAN = ["uid", "dev", "t", "cutter_id", "side", "follower_id", "lane_b", "cutter_is_sdc", "follower_is_sdc", "lag_gap",
        "lag_dist", "v_c", "v_f", "y_on", "ev_lag_is_f", "weight", "sdc_dist", "cutter_in_ooi", "follower_in_ooi"]
FULL = LEAN + ["lane_a", "lead_gap", "own_lead_gap", "lane_end_ahead", "lane_type_a", "junction", "a_f", "a_c",
               "closing_lag", "y_x", "leader_b_is_sdc"]       # every column s45-s47 use
TOTAL = ("y ~ sdc + bs(lag_gap, df=5) + bs(lead_gap_f, df=4) + has_lead + bs(v_c, df=4) + own_thw_f + has_own"
         " + lane_end_100 + left + freeway + junction")
DIRECT = TOTAL + " + closing_lag + a_f + a_c_f"


def _part(path: str, cols: list[str], filters: list | None) -> pd.DataFrame:
    """One stored part (its rows that pass `filters`, see _paths): one row per opportunity (duplicates never cross a
    scenario, hence a part), then the analysis rows. Part by part keeps the memory of the confirmation part within a
    few GB."""
    d = pq.read_table(path, columns=cols, filters=filters).to_pandas()
    sample.check_split(d["uid"])
    if not (d["weight"] == 1.0).all():
        raise ValueError("expected the full risk set (scripts/s22_opportunity.py --keep-other 1.0): every weight 1")
    ok = (d["lag_gap"] > 0) & np.isfinite(d["v_c"]) & np.isfinite(d["v_f"])
    d = opportunity.one_row_per_opportunity(d, prefer=ok)     # one row per opportunity, one credit per lane change
    return d[sample.keep(d["dev"]) & ~d["cutter_is_sdc"] & (d["lag_gap"] > 0) & np.isfinite(d["v_c"]) & np.isfinite(d["v_f"])]


def _paths() -> tuple[list[str], list | None]:
    """The stored parts of the sample's opportunity table that hold rows, and the row filter on their `dev` flag:
    opportunity_dev/training_20s and its development rows (dev), opportunity/training_20s and its other rows
    (confirm), opportunity/validation_seg and every row (validation: no development subset, no development table)."""
    s = sample.name()
    root = events.default_root() / ("opportunity_dev" if s == "dev" else "opportunity") / sample.split()
    filters = None if s == "validation" else [("dev", "==", s == "dev")]
    return [p for p in sorted(glob.glob(str(root / "part-*.parquet"))) if pq.read_metadata(p).num_columns > 1], filters


def load(lean: bool = False) -> pd.DataFrame:
    """Opportunity rows of human cutters with F fully behind; `lean` reads only the columns of the odds ratios."""
    paths_, filters = _paths()
    d = pd.concat([_part(p, LEAN if lean else FULL, filters) for p in paths_], ignore_index=True)
    return _derive(d, lean)


def parts(lean: bool = False):
    """The rows of load(), one stored part at a time: the same rows in the same order (deviation D1: memory)."""
    paths_, filters = _paths()
    for p in paths_:
        yield _derive(_part(p, LEAN if lean else FULL, filters).copy(), lean)


def _derive(d: pd.DataFrame, lean: bool) -> pd.DataFrame:
    """Row-wise analysis columns of load()."""
    d["v_c"] = d["v_c"].clip(3.0, 35.0)        # a few tracks jump (up to 83 m/s): keep the speed spline finite
    d["y"] = d["y_on"].astype(int)
    d["sdc"] = d["follower_is_sdc"].astype(int)
    d["mining"] = np.where(d["cutter_in_ooi"] & d["follower_in_ooi"], "pair",
                           np.where(d["cutter_in_ooi"] | d["follower_in_ooi"], "one", "neither"))
    if lean:
        return d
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
    return d


def thin(d: pd.DataFrame) -> pd.DataFrame:
    """Rows for the weighted logistic fits: all rows whose F is the SDC or that have a cut-in, and the human-follower
    rows without one whose identity hash is divisible by THIN (weight THIN). The hash does not depend on the outcome
    or the covariates, and the same row is always kept or dropped."""
    other = ((d["sdc"] == 0) & (d["y"] == 0)).to_numpy()
    h = pd.util.hash_pandas_object(d[["uid", "t", "cutter_id", "follower_id", "lane_a", "lane_b"]], index=False).to_numpy()
    keep = ~other | (h % THIN == 0)
    return d[keep].assign(weight=np.where(other[keep], float(THIN), 1.0))


def fit(d: pd.DataFrame, formula: str, outcome: str = "y") -> dict:
    try:
        return _fit(d, formula, outcome)
    except np.linalg.LinAlgError as exc:          # a degenerate stratum: report instead of failing
        return {"error": f"{type(exc).__name__}: {exc}"}


def _wls(X: np.ndarray, z: np.ndarray, wt: np.ndarray) -> np.ndarray:
    """Weighted least squares by a blockwise QR of the weighted [X | z] (as stable as one QR of all rows)."""
    k, r = X.shape[1], None
    for s in range(0, X.shape[0], CHUNK):
        sw = np.sqrt(wt[s:s + CHUNK])
        a = np.empty((sw.size, k + 1))
        np.multiply(X[s:s + CHUNK], sw[:, None], out=a[:, :k])
        a[:, k] = z[s:s + CHUNK] * sw
        r = np.linalg.qr(a if r is None else np.vstack([r, a]), mode="r")
    return np.linalg.lstsq(r[:k, :k], r[:k, k], rcond=None)[0]


def logit_cluster(y: np.ndarray, X: np.ndarray, w: np.ndarray, groups: np.ndarray, tol: float = 1e-8,
                  maxiter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression with frequency weights w and its cluster-robust covariance, computed as statsmodels'
    GLM(Binomial, freq_weights=w).fit(cov_type="cluster") does (deviation D1: the same algorithm in row blocks, a
    fraction of the memory): IRLS from mu = (y + 0.5) / 2 until the deviance changes by at most tol; covariance
    H^-1 S H^-1' G/(G-1) (n-1)/(n-k), H the observed Hessian at the estimate, S the outer product of the cluster
    sums of the scores. The elementwise functions are statsmodels' own."""
    fam = sm.families.Binomial()
    n, k = X.shape
    mu = fam.starting_mu(y)
    eta = fam.predict(mu)
    dev = [np.inf, fam.deviance(y, mu, 1.0, w, 1.0)]
    for _ in range(maxiter):
        wt = w * fam.weights(mu)
        z = eta + fam.link.deriv(mu) * (y - mu)
        b = _wls(X, z, wt)
        eta = X @ b
        mu = fam.fitted(eta)
        dev.append(fam.deviance(y, mu, 1.0, w, 1.0))
        if np.allclose(dev[-2], dev[-1], atol=tol, rtol=0.0):
            break
    mu = fam.fitted(X @ b)
    score = (y - mu) / fam.link.deriv(mu)
    score /= fam.variance(mu)
    score *= w
    eim = 1 / (fam.link.deriv(mu) ** 2 * fam.variance(mu)) * w
    tmp = fam.variance(mu) * fam.link.deriv2(mu)
    tmp += fam.variance.deriv(mu) * fam.link.deriv(mu)
    tmp = score * tmp / w
    oim = eim * (1 + tmp)
    hess = np.zeros((k, k))
    for s in range(0, n, CHUNK):
        xs = X[s:s + CHUNK]
        hess -= (xs.T * oim[s:s + CHUNK]).dot(xs)
    h_inv = np.linalg.inv(hess)
    n_groups = int(np.unique(groups).size)
    sums = np.column_stack([np.bincount(groups, weights=score * X[:, j]) for j in range(k)])
    cov = h_inv.dot(sums.T.dot(sums)).dot(h_inv.T) * (n_groups / (n_groups - 1.0) * ((n - 1.0) / float(n - k)))
    return b, cov


def glm_cluster(formula: str, x: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Coefficients and cluster-robust standard errors (clusters: segments) of a weighted logistic model."""
    y, X = patsy.dmatrices(formula, x, return_type="matrix")
    names = X.design_info.column_names
    b, cov = logit_cluster(np.asarray(y, dtype=float).ravel(), np.asarray(X, dtype=float),
                           x["weight"].to_numpy(float), pd.factorize(x["uid"])[0])
    return pd.Series(b, index=names), pd.Series(np.sqrt(np.diag(cov)), index=names)


def _fit(d: pd.DataFrame, formula: str, outcome: str = "y") -> dict:
    x = d.assign(y=d[outcome])
    n_ev = int(x["y"].sum())
    n_ev_sdc = int(x.loc[x["sdc"] == 1, "y"].sum())
    if n_ev_sdc < 5 or n_ev < 30:
        return {"events": n_ev, "events_sdc": n_ev_sdc}
    params, bse = glm_cluster(formula, x)
    b, se = float(params["sdc"]), float(bse["sdc"])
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


FIT = ["uid", "t", "y", "y_on", "ev_lag_is_f", "sdc", "weight", "mining", "lag_gap", "lead_gap_f", "has_lead", "v_c",
       "own_thw_f", "has_own", "lane_end_100", "left", "freeway", "junction", "closing_lag", "a_f", "a_c_f"]


def rate_sums(acc: dict, d: pd.DataFrame) -> None:
    """Add the sums behind rates() of the rows d to acc (exact: counts and weights are whole numbers)."""
    for lo, hi in GAP_BANDS:
        b = d[(d["lag_gap"] > lo) & (d["lag_gap"] <= hi)]
        for name, g in (("sdc", b[b["sdc"] == 1]), ("hdv", b[b["sdc"] == 0])):
            a = acc.setdefault((lo, hi, name), [0, 0.0, 0.0])
            a[0] += int(g["y"].sum())
            a[1] += float(g["weight"].sum())
            a[2] += float((g["y"] * g["weight"]).sum())


def rates_from(acc: dict) -> dict:
    out = {}
    for lo, hi in GAP_BANDS:
        r = {}
        for name in ("sdc", "hdv"):
            cut, w, yw = acc.get((lo, hi, name), [0, 0.0, 0.0])
            secs = 0.5 * w
            r[name] = {"cut_ins": cut, "opportunity_s": round(float(secs), 1),
                       "per_1000_s": round(float(1000 * yw / secs), 2) if secs else None}
        out[f"{lo}-{hi} m"] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    out_file = sample.output_file("cutin_hazard.json")      # refuses before any work if a confirmation result exists
    n = {"rows": 0, "rows_sdc_follower": 0, "cut_ins": 0, "cut_ins_sdc_follower": 0}
    acc: dict = {}
    cut, thinned = [], []
    for d in parts():                                         # part by part (deviation D1: memory)
        n["rows"] += len(d)
        n["rows_sdc_follower"] += int(d["sdc"].sum())
        n["cut_ins"] += int(d["y"].sum())
        n["cut_ins_sdc_follower"] += int(d.loc[d["sdc"] == 1, "y"].sum())
        rate_sums(acc, d)
        cut.append(d.loc[d["y"] == 1, ["sdc", "mining"]])
        thinned.append(thin(d)[FIT])
    cut = pd.concat(cut, ignore_index=True)
    dt = pd.concat(thinned, ignore_index=True)
    del thinned
    res: dict = {"note": sample.describe(), **n, "rates_by_lag_gap": rates_from(acc), "rows_in_fits": len(dt)}
    masks = {"all": None, "without_mined_pair": dt["mining"] != "pair", "neither_mined": dt["mining"] == "neither",
             "without_segment_centre": (dt["t"] < 8.5) | (dt["t"] > 12.5)}
    res["models"] = {}
    for name, m in masks.items():                              # one stratum in memory at a time
        x = dt if m is None else dt[m]
        res["models"][name] = {"total": fit(x, TOTAL), "direct": fit(x, DIRECT)}
        del x
    dt["y2"] = (dt["y_on"] & (dt["ev_lag_is_f"] == True)).astype(int)  # noqa: E712  (nullable column)
    res["models"]["all_outcome_f_still_behind_at_crossing"] = {"total": fit(dt, TOTAL, "y2"), "direct": fit(dt, DIRECT, "y2")}
    res["mining_share_of_cut_ins"] = {
        "sdc": cut.loc[cut["sdc"] == 1, "mining"].value_counts(normalize=True).round(3).to_dict(),
        "hdv": cut.loc[cut["sdc"] == 0, "mining"].value_counts(normalize=True).round(3).to_dict()}
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
