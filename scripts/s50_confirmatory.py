"""Stage 50: the confirmatory family of prereg/ANALYSIS_PLAN.md (H1-H5) with Holm's correction.

    WOMD_SAMPLE=confirm python scripts/s50_confirmatory.py   # once, after the plan is frozen (git tag prereg-v1)
    python scripts/s50_confirmatory.py                       # the same code on the development subset (dry run)

H1 (B1)  human drivers start cut-ins in front of the SDC more readily than in front of human followers:
         Mantel-Haenszel odds ratio within segment x lag-gap band x cutter-speed band (s46.mantel_haenszel) over the
         full risk set of s45 (every opportunity row, no sampling weights) with the cutter within 60 m of the SDC
         and neither participant mined (H1_SAMPLE; chosen on the development subset by the authors' rule, plan
         section 7).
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
Secondary, outside the family and uncorrected: the other H1 options of plan section 7 (at most one participant
mined, compared within the same mining role; the same rows pooled across roles, a diagnostic of mining selection),
H1 with the cutter within 30 m of the SDC, rows with exactly one participant mined, all rows including mined pairs;
H4 with the SDC's front moved back by 0.3 m. Writes results/<sample>/confirmatory.json once (womdcut.sample).
Post hoc (deviation D2, prereg/DEVIATIONS.md): some segments of one drive share instants (womdcut.drives); H1-H5
again (a) with every interval clustered by drive instead of by segment and (b) on the independent segments only
(none shares an instant with another kept segment or with a segment of the other subset). The family above is
computed exactly as frozen.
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

from womdcut import drives, sample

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
NEAR_SENSITIVITY = 30.0
MODEL_COLS = ["lag_gap_path_on", "lag_v_rear_on", "lag_closing_on", "duration"]
# H1 options of plan section 7: (rows, extra Mantel-Haenszel strata keys). mining_role: 0 none, 1 cutter, 2 follower.
H1_OPTIONS = {"neither_mined": (lambda d: d["mining"] == "neither", ()),
              "at_most_one_mined_like_with_like": (lambda d: d["mining"] != "pair", ("mining_role",)),
              "at_most_one_mined_pooled": (lambda d: d["mining"] != "pair", ())}   # diagnostic: mixes mining roles
H1_SAMPLE = "neither_mined"      # plan section 7: the like-with-like option with the larger development z
BASE = "y ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration"
# id: (behaviour, scale, lower bound, upper bound, sign of the bullying reading)
SPEC = {"H1": ("B1 cut-in readiness, odds ratio", "log", 0.80, 1.25, +1),
        "H2": ("B4 SDC gives way during the cut-in, m/s^2", "linear", -0.10, 0.10, -1),
        "H3": ("B4 SDC's hardest braking after the crossing, m/s^2", "linear", -0.10, 0.10, -1),
        "H4": ("B4 SDC drops back in the 3 s after the crossing, s", "linear", -0.10, 0.10, +1),
        "H5": ("B2 followers resist the SDC's lane change, m/s^2", "linear", -0.10, 0.10, +1)}


def _mh(d: pd.DataFrame, keys: tuple[str, ...] = ()) -> dict:
    draws: list[float] = []
    r = s46.mantel_haenszel(d, BOOT, draws_out=draws, keys=keys)
    lb = np.log(np.asarray(draws))
    return {"estimate": r["log_odds_ratio"], "se": float(np.std(lb[np.isfinite(lb)], ddof=1)),
            "n_sdc": r["cut_ins_in_those_strata"]["sdc"], "n_hdv": r["cut_ins_in_those_strata"]["hdv"],
            "segments": r["segments_with_both"], "percentile_ci_or": r["ci"]}


def _or(r: dict) -> dict:
    """Odds ratio, normal 95% interval and uncorrected two-sided p of a secondary H1 variant."""
    b, se = r["estimate"], r["se"]
    return {**r, "value": round(math.exp(b), 4), "ci95": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)],
            "p_uncorrected": float(2 * norm.sf(abs(b / se)))}


def _rows(d: pd.DataFrame, option: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Rows and extra strata keys of an H1 option (plan section 7)."""
    rows, keys = H1_OPTIONS[option]
    return d[rows(d)], keys


def h1() -> tuple[dict, dict]:
    """H1 and its secondary variants: Mantel-Haenszel on the full risk set of s45 (human cutters, F fully behind)."""
    d = s46.s45.load(lean=True)
    d["mining_role"] = d["cutter_in_ooi"].astype(int) + 2 * d["follower_in_ooi"].astype(int)   # 0 none, 1 C, 2 F, 3 both
    near, sens = d[d["sdc_dist"] <= NEAR], d[d["sdc_dist"] <= NEAR_SENSITIVITY]
    secondary = {opt: _or(_mh(*_rows(near, opt))) for opt in H1_OPTIONS if opt != H1_SAMPLE}
    secondary["cutter_within_30_m"] = _or(_mh(*_rows(sens, H1_SAMPLE)))
    secondary["one_mined_only"] = _or(_mh(near[near["mining"] == "one"], ("mining_role",)))
    secondary["all_rows_with_mined_pairs"] = _or(_mh(near))
    return _mh(*_rows(near, H1_SAMPLE)), secondary


def ols(d: pd.DataFrame, group: str, col: str, thw0: str | None = None) -> dict:
    """OLS of `col` on the group indicator with BASE (and a spline of the headway column `thw0`), neither-mined."""
    x = d[(d["mining"] == "neither") & np.isfinite(d[[col, *MODEL_COLS]].to_numpy(float)).all(axis=1)]
    if thw0 is not None:
        x = x[np.isfinite(x[thw0])].assign(thw_spline=lambda z: z[thw0])
    x = x.assign(g=x[group].astype(int), y=x[col])
    m = smf.ols(BASE + (" + bs(thw_spline, df=4)" if thw0 is not None else ""), data=x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    return {"estimate": float(m.params["g"]), "se": float(m.bse["g"]), "n_sdc": int(x["g"].sum()),
            "n_hdv": int(len(x) - x["g"].sum())}


def h1_rows() -> tuple[pd.DataFrame, tuple[str, ...]]:
    """The rows and extra strata keys of H1 (H1_SAMPLE, cutter within NEAR of the SDC), as h1() selects them."""
    d = s46.s45.load(lean=True)
    d["mining_role"] = d["cutter_in_ooi"].astype(int) + 2 * d["follower_in_ooi"].astype(int)
    return _rows(d[d["sdc_dist"] <= NEAR], H1_SAMPLE)


def mh_clustered(rows: pd.DataFrame, keys: tuple[str, ...], cluster_of_uid: pd.Series) -> dict:
    """_mh with the bootstrap drawing clusters of segments (cluster_of_uid: uid -> cluster id) instead of segments;
    the strata stay within segment, so the estimate is unchanged (deviation D2). With one cluster per segment this
    equals _mh draw for draw."""
    seg = s46.mh_segments(rows, keys)
    uids = pd.unique(rows["uid"]).astype(np.int64)      # the segment order of mh_segments: first appearance
    code = pd.factorize(cluster_of_uid.reindex(uids).to_numpy())[0]
    if (code < 0).any():
        raise ValueError("a segment of the rows has no cluster")
    n = int(code.max()) + 1 if code.size else 0
    part = {**seg, "num": np.bincount(code, weights=seg["num"], minlength=n),
            "den": np.bincount(code, weights=seg["den"], minlength=n)}
    draws: list[float] = []
    r = s46.mh_combine([part], BOOT, draws_out=draws)
    lb = np.log(np.asarray(draws))
    return {"estimate": r["log_odds_ratio"], "se": float(np.std(lb[np.isfinite(lb)], ddof=1)),
            "n_sdc": r["cut_ins_in_those_strata"]["sdc"], "n_hdv": r["cut_ins_in_those_strata"]["hdv"],
            "segments": r["segments_with_both"], "clusters": n, "percentile_ci_or": r["ci"]}


def overlap(split: str, events_sets: dict[str, pd.DataFrame]) -> dict:
    """Deviation D2 (post hoc): H1-H5 with intervals clustered by drive, and on the independent segments only."""
    drv = drives.components(split)
    in_sample = sample.keep(drv["dev"].to_numpy())
    drive = drv.set_index("uid")["drive"]
    independent = set(drv.loc[in_sample & drv["independent"].to_numpy(), "uid"].tolist())
    hc_ev, hc_hw, hf_ev = events_sets["human_cutter"], events_sets["hc"], events_sets["human_follower"]
    rows, keys = h1_rows()

    def by_drive(d: pd.DataFrame) -> pd.DataFrame:     # ols clusters on the column uid only
        return d.assign(uid=d["uid"].astype(np.int64).map(drive))

    def indep(d: pd.DataFrame) -> pd.DataFrame:
        return d[d["uid"].astype(np.int64).isin(independent)]

    clustered = {"H1": mh_clustered(rows, keys, drive),
                 "H2": ols(by_drive(hc_ev), "follower_is_sdc", "response"),
                 "H3": ols(by_drive(hc_ev), "follower_is_sdc", "f_min_after"),
                 "H4": ols(by_drive(hc_hw), "follower_is_sdc", "open_3", thw0="thw_0"),
                 "H5": ols(by_drive(hf_ev), "cutter_is_sdc", "response")}
    independent_res = {"H1": _mh(indep(rows), keys),
                       "H2": ols(indep(hc_ev), "follower_is_sdc", "response"),
                       "H3": ols(indep(hc_ev), "follower_is_sdc", "f_min_after"),
                       "H4": ols(indep(hc_hw), "follower_is_sdc", "open_3", thw0="thw_0"),
                       "H5": ols(indep(hf_ev), "cutter_is_sdc", "response")}
    return {"note": "post hoc, deviation D2: segments of one drive that share instants (womdcut.drives)",
            "split": split, "min_match_steps": drives.MIN_MATCH, "segments": drives.summary(drv, in_sample),
            "cluster_by_drive": decide(clustered), "independent_segments": decide(independent_res)}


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
    out_file = sample.output_file("confirmatory.json")      # refuses before any work if the result exists
    provenance = {"at_start": sample.provenance()}
    h1_main, h1_secondary = h1()                             # the memory peak first, freed before the event measures
    ev = s43.load()
    ev = s44.measure(ev)
    human_cutter = ev[~ev["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    human_follower = ev[~ev["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"])
    hc = s48.measure(human_cutter[[c for c in human_cutter.columns if c not in ("a_before", "a_during", "response")]])
    res = {"H1": h1_main,
           "H2": ols(human_cutter, "follower_is_sdc", "response"),
           "H3": ols(human_cutter, "follower_is_sdc", "f_min_after"),
           "H4": ols(hc, "follower_is_sdc", "open_3", thw0="thw_0"),
           "H5": ols(human_follower, "cutter_is_sdc", "response")}
    secondary = {"H1": h1_secondary,
                 "H4_sdc_front_back_0_3_m": ols(hc, "follower_is_sdc", "open_3_front", thw0="thw_0_front")}
    hypotheses = decide(res)
    post_hoc = {"overlap_D2": overlap(sample.split(), {"human_cutter": human_cutter, "hc": hc,
                                                       "human_follower": human_follower})}
    provenance["at_end"] = sample.provenance()
    out = {"note": sample.describe(), "provenance": provenance, "alpha": ALPHA, "boot": BOOT, "h1_sample": H1_SAMPLE,
           "hypotheses": hypotheses, "secondary": secondary, "post_hoc": post_hoc}
    with open(out_file, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
