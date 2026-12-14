"""Stage 46: is the higher cut-in hazard in front of the SDC (B1) a measurement or selection artefact? DEVELOPMENT subset.

    python scripts/s46_dev_cutin_checks.py [--boot 1000]

Post hoc: written after scripts/s45_dev_cutin_hazard.py had been run, to test two explanations of its odds ratio
that s45 does not rule out. Same rows, outcome (onset of a cut-in in the next 0.5 s) and TOTAL model as s45.

Measurement. The SDC tracks the vehicles around it; a cutter far from the SDC is tracked worse and some of its lane
changes may go undetected. In s45 every cutter in front of the SDC is within about 60 m of it, while the cutters in
front of human followers are anywhere in the scene.
  near_60, near_30   both groups restricted to cutters within 60 m (30 m) of the SDC; near_60_no_sdc_leader also
                     drops the human-follower rows whose target-lane leader is the SDC. Each also neither-mined.
  gradient           human-follower rows only: odds ratios of the distance bands 30-60, 60-100 and >100 m against
                     0-30 m (TOTAL model with distance bands in place of the SDC indicator), and the weighted rates.
                     A hazard falling with distance means under-detection far from the SDC (or an influence of the
                     SDC on the drivers near it); either way the near rows are the fair comparison.
  identity           share of cut-ins whose follower at the crossing is still F, by group and distance band.
Selection. Segments were mined for interactions and differ in place and traffic.
  within_segment     Mantel-Haenszel odds ratio over strata segment x lag-gap band (0-5, 5-10, 10-20, 20-40, >40 m)
                     x cutter-speed band (<8, 8-15, >15 m/s) on the full risk set (no sampling weights: weights
                     inside the ratio bias it in sparse strata, pre-freeze review 2026-12-14); only strata holding
                     both kinds of rows contribute; 95% interval from bootstrap draws of segments. All rows, near_60
                     rows, the neither-mined stratum, and near_60 neither-mined.
The logistic fits (near, gradient) use s45.thin(); rates and Mantel-Haenszel use every row.
Writes results/dev/cutin_checks.json (aggregates only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from womdcut import sample

_spec = importlib.util.spec_from_file_location("s45", Path(__file__).resolve().parent / "s45_dev_cutin_hazard.py")
s45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s45)

DIST_CUTS = (30.0, 60.0, 100.0)
DIST_NAMES = ("0-30 m", "30-60 m", "60-100 m", ">100 m")
GAP_CUTS = (5.0, 10.0, 20.0, 40.0)
SPEED_CUTS = (8.0, 15.0)


def near(d: pd.DataFrame) -> dict:
    out = {}
    subsets = {"near_60": d[d["sdc_dist"] <= 60], "near_30": d[d["sdc_dist"] <= 30]}
    n60 = subsets["near_60"]
    subsets["near_60_no_sdc_leader"] = n60[~((n60["sdc"] == 0) & n60["leader_b_is_sdc"].astype(bool))]
    for name, x in subsets.items():
        out[name] = {"total": s45.fit(x, s45.TOTAL), "neither_mined": s45.fit(x[x["mining"] == "neither"], s45.TOTAL)}
    return out


def gradient(d: pd.DataFrame) -> dict:
    x = d[(d["sdc"] == 0) & np.isfinite(d["sdc_dist"])].copy()
    x["band"] = np.digitize(x["sdc_dist"], DIST_CUTS)
    out: dict = {"rows": len(x)}
    for b, name in enumerate(DIST_NAMES):
        g = x[x["band"] == b]
        secs = 0.5 * g["weight"].sum()
        out[name] = {"cut_ins": int(g["y"].sum()), "opportunity_s": round(float(secs), 1),
                     "per_1000_s": round(float(1000 * (g["y"] * g["weight"]).sum() / secs), 2) if secs else None}
    xt = s45.thin(x)
    m = smf.glm(s45.TOTAL.replace("y ~ sdc +", "y ~ C(band) +"), data=xt, family=sm.families.Binomial(),
                freq_weights=xt["weight"]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(xt["uid"])[0]})
    for b, name in enumerate(DIST_NAMES[1:], start=1):
        if f"C(band)[T.{b}]" not in m.params:          # empty band (no cutter is beyond about 83 m of the SDC)
            continue
        coef, se = float(m.params[f"C(band)[T.{b}]"]), float(m.bse[f"C(band)[T.{b}]"])
        out[name]["odds_ratio_vs_0_30"] = round(math.exp(coef), 3)
        out[name]["ci"] = [round(math.exp(coef - 1.96 * se), 3), round(math.exp(coef + 1.96 * se), 3)]
    return out


def identity(d: pd.DataFrame) -> dict:
    ev = d[d["y"] == 1].assign(band=lambda z: np.digitize(z["sdc_dist"].fillna(np.inf), DIST_CUTS),
                               same=lambda z: z["ev_lag_is_f"].astype(object).eq(True))
    out = {}
    for g, name in ((1, "sdc"), (0, "hdv")):
        e = ev[ev["sdc"] == g]
        out[name] = {"n": len(e), "share_f_at_crossing": round(float(e["same"].mean()), 3),
                     "by_band": {lab: [int((e["band"] == b).sum()), round(float(e.loc[e["band"] == b, "same"].mean()), 3)]
                                 for b, lab in enumerate(DIST_NAMES) if (e["band"] == b).any()}}
    return out


def mantel_haenszel(d: pd.DataFrame, n_boot: int, seed: int = 20261213, draws_out: list | None = None,
                    keys: tuple[str, ...] = ()) -> dict:
    """Mantel-Haenszel odds ratio (F = SDC vs human) within segment x lag-gap band x cutter-speed band (x `keys`),
    on rows of the full risk set; segment bootstrap (multinomial draws in chunks of 200)."""
    if not (d["weight"] == 1.0).all():
        raise ValueError("Mantel-Haenszel needs the full risk set: sampled rows with weights bias it in sparse strata")
    x = d.assign(gb=np.digitize(d["lag_gap"], GAP_CUTS), vb=np.digitize(d["v_c"], SPEED_CUTS))
    st = x.groupby(["uid", "gb", "vb", *keys], sort=False).ngroup().to_numpy()
    k = int(st.max()) + 1
    y, s = x["y"].to_numpy(float), x["sdc"].to_numpy(float)
    e1 = np.bincount(st, weights=y * s, minlength=k)
    n1 = np.bincount(st, weights=(1 - y) * s, minlength=k)
    e0 = np.bincount(st, weights=y * (1 - s), minlength=k)
    n0 = np.bincount(st, weights=(1 - y) * (1 - s), minlength=k)
    tot = e1 + n1 + e0 + n0
    num, den = e1 * n0 / tot, e0 * n1 / tot
    seg_of_stratum = np.zeros(k, dtype=np.int64)
    seg_of_stratum[st] = pd.factorize(x["uid"])[0]
    n_seg = int(seg_of_stratum.max()) + 1
    seg_num = np.bincount(seg_of_stratum, weights=num, minlength=n_seg)
    seg_den = np.bincount(seg_of_stratum, weights=den, minlength=n_seg)
    rng, p, parts = np.random.default_rng(seed), np.full(n_seg, 1.0 / n_seg), []
    for done in range(0, n_boot, 200):
        draws = rng.multinomial(n_seg, p, size=min(200, n_boot - done))
        parts.append((draws @ seg_num) / (draws @ seg_den))
    boot = np.concatenate(parts) if parts else np.array([])
    if draws_out is not None:
        draws_out.extend(boot.tolist())
    both = (e1 + n1 > 0) & (e0 + n0 > 0)
    return {"odds_ratio": round(float(seg_num.sum() / seg_den.sum()), 3),
            "log_odds_ratio": float(np.log(seg_num.sum() / seg_den.sum())),
            "ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "strata_with_both": int(both.sum()), "segments_with_both": int(np.unique(seg_of_stratum[both]).size),
            "cut_ins_in_those_strata": {"sdc": int(e1[both].sum()), "hdv": int(e0[both].sum())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out_file = sample.output_file("cutin_checks.json")      # refuses before any work if a confirmation result exists
    d = s45.load()
    n60 = d[d["sdc_dist"] <= 60]
    res = {"note": sample.describe() + "; post hoc checks of s45",
           "sdc_rows_beyond_60_m": int(((d["sdc"] == 1) & ~(d["sdc_dist"] <= 60)).sum()),
           "identity": identity(d), "gradient": gradient(d), "near": near(s45.thin(d)),
           "within_segment": {"all": mantel_haenszel(d, a.boot), "near_60": mantel_haenszel(n60, a.boot),
                              "neither_mined": mantel_haenszel(d[d["mining"] == "neither"], a.boot),
                              "near_60_neither_mined": mantel_haenszel(n60[n60["mining"] == "neither"], a.boot)}}
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
