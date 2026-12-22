"""Stage 62: H1 and its companions on nuPlan, where a human drives the sensor vehicle (prereg/EXTERNAL_PLAN.md, section 3).

    WOMD_EXTERNAL=final python scripts/s62_nuplan_h1.py      # once, after the external plan is frozen: nuPlan val + test
    python scripts/s62_nuplan_h1.py                          # dry run: the same code on the WOMD development subset, whose
                                                             # H1-H5 it must reproduce (results/dev/confirmatory.json)
    python scripts/s62_nuplan_h1.py --blind ROOT             # dry run on another nuPlan store (mini) with scrambled labels:
                                                             # the ego's rows are dropped, random followers take its place

Rows, strata and estimator of H1 by the code of s45, s46 and s50; the ego of nuPlan in the place of the SDC; intervals
clustered by drive (womdcut/nuplan_h1.py). The logs that the mini split also contains are left out.
  family       N1: the odds ratio is 1; N2: it equals H1 of WOMD's confirmation part; Holm over the two; the reading that the
               plan attaches to the two decisions
  secondary    H1 within the strata of deviation D3 (distance from the ego, room ahead, own headway); by lag-gap band, and the
               ratio to WOMD with WOMD's mix of lag gaps; cutter within 30 m; opportunities outside junctions; by city; exposure,
               rates and balance of the rows; the responses of H2-H5 with the models of s50, and their difference from WOMD's.
               No correction for multiple tests; labelled secondary
Writes results/external/nuplan_h1.json once (dry runs: results/external/dev/), aggregates only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from womdcut import drives, external, paths
from womdcut import nuplan_h1 as nh

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parent / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s43, s44, s46, s48 = s50.s43, s50.s44, s50.s46, s50.s48

ROOT = paths.FAST / "external" / "nuplan_valtest"         # store/, links/ (s60 --root) and derived/ (s20, s22 with WOMD_FAST_ROOT)
IN_MINI = paths.CODE / "prereg" / "nuplan_logs_in_mini.json"
WOMD = paths.RESULTS / "confirm"
RESPONSES = {"H2": ("follower_is_sdc", "response"), "H3": ("follower_is_sdc", "f_min_after"),
             "H4": ("follower_is_sdc", "open_3"), "H5": ("cutter_is_sdc", "response")}


def h1_sums(parts: Iterable[pd.DataFrame], city: pd.Series | None) -> tuple[dict, dict]:
    """The per-segment Mantel-Haenszel sums of H1 and its secondary versions over the parts of H1's rows, and the sums of the
    balance table. `city`: uid -> city (None: no split by city)."""
    sums: dict = defaultdict(list)
    balance: dict = {}
    for d in parts:
        if d.empty:
            continue
        s46.balance_sums(balance, d)
        d = s46.bands(d).assign(gap=lambda z: np.digitize(z["lag_gap"], s46.GAP_CUTS))
        for name, keys in s46.EXTRA_STRATA.items():
            sums["strata", name].append(nh.segment_sums(s46, d, keys))          # as_H1: no extra key
        cuts = [(("gap", name), d["gap"] == b) for b, name in enumerate(nh.GAP_NAMES)]
        cuts += [(("subset", "cutter_within_30_m"), d["sdc_dist"] <= nh.NEAR_SENSITIVITY),
                 (("subset", "outside_junctions"), d["junction"] == 0)]
        if city is not None:
            where = d["uid"].map(city)
            cuts += [(("city", c), where == c) for c in sorted(city.unique())]
        for key, keep in cuts:
            if keep.any():
                sums[key].append(nh.segment_sums(s46, d[keep]))
    return sums, balance


def responses(cluster: pd.Series, drop: set[int], scramble: np.random.Generator | None = None) -> dict:
    """The estimates of H2-H5 with the models of s50, standard errors clustered by `cluster` (uid -> drive). `scramble`: a dry run
    without the reference vehicle's events; one event in ten gets its label at random."""
    ev = s43.load()
    ev = ev[~ev["uid"].isin(drop)]
    if scramble is not None:
        ev = ev[~ev["is_sdc"] & ~ev["lag_is_sdc"]]
    ev = s44.measure(ev.reset_index(drop=True))
    hc = ev[~ev["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    hf = ev[~ev["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"])
    hw = s48.measure(hc[[c for c in hc.columns if c not in ("a_before", "a_during", "response")]])
    if scramble is not None:
        hc, hw, hf = (d.assign(**{g: scramble.random(len(d)) < 0.1}) for d, g in
                      ((hc, "follower_is_sdc"), (hw, "follower_is_sdc"), (hf, "cutter_is_sdc")))
    out = {}
    for h, d in {"H2": hc, "H3": hc, "H4": hw, "H5": hf}.items():
        group, col = RESPONSES[h]
        r = s50.ols(d.assign(uid=d["uid"].astype(np.int64).map(cluster)), group, col, thw0="thw_0" if h == "H4" else None)
        b, se = r["estimate"], r["se"]
        out[h] = {"what": s50.SPEC[h][0], **r, "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
                  "p_uncorrected": float(2 * norm.sf(abs(b / se)))}
    return out


def womd_reference(folder: Path) -> dict:
    """What the analysis takes from the frozen WOMD results: H1-H5 (log odds ratio or difference, standard error), and H1 by lag-gap band
    (standard error from the 95% percentile interval of its bootstrap)."""
    hyp = json.loads((folder / "confirmatory.json").read_text())["hypotheses"]
    f = next(p for p in (folder / "cutin_by_gap.D1.json", folder / "cutin_by_gap.json") if p.exists())
    gap = {}
    for band, r in json.loads(f.read_text())["neither_mined"].items():
        w = r["within_segment"]
        lo, hi = w["ci"]
        gap[band] = {"log_odds_ratio": w["log_odds_ratio"], "n_ref": w["cut_ins_in_those_strata"]["sdc"],
                     "se": math.log(hi / lo) / (2 * 1.96) if lo > 0 and math.isfinite(hi) else None}
    return {"H": {h: {"estimate": r["estimate"], "se": r["se"]} for h, r in hyp.items()}, "gap": gap}


def analyse(parts: Iterable[pd.DataFrame], resp: dict, cluster: pd.Series, city: pd.Series | None, womd: dict) -> dict:
    """The planned output from the rows of H1 (part by part) and the estimates of responses()."""
    sums, balance = h1_sums(parts, city)
    est = {key: nh.odds_ratio(s46, ps, cluster) for key, ps in sums.items()}
    h1_womd = {"log_odds_ratio": womd["H"]["H1"]["estimate"], "se": womd["H"]["H1"]["se"]}
    by_gap = {name: est["gap", name] for name in nh.GAP_NAMES if ("gap", name) in est}
    for h, r in resp.items():
        w = womd["H"][h]
        d, se = r["estimate"] - w["estimate"], math.hypot(r["se"], w["se"])
        r["minus_womd"] = {"estimate": d, "se": se, "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)],
                           "p_uncorrected": float(2 * norm.sf(abs(d / se)))}
    main = est["strata", "as_H1"]
    return {"family": nh.family(main, h1_womd),
            "secondary": {"extra_strata": {k: est["strata", k] for k in s46.EXTRA_STRATA if k != "as_H1"}, "by_lag_gap": by_gap,
                          "ratio_to_womd_with_womd_gap_mix": nh.standardised_ratio(by_gap, womd["gap"]),
                          **{k[1]: v for k, v in est.items() if k[0] == "subset"},
                          "by_city": {k[1]: v for k, v in est.items() if k[0] == "city"},
                          "rows": s46.balance_from(balance), "responses": resp}}


def inputs(root: Path) -> list[Path]:
    """Every file the analysis of the nuPlan store under `root` reads (pinned by womdcut.external for the final run)."""
    split = "nuplan_seg"
    folders = [root / "store" / split / "tracks", root / "store" / split / "maps", root / "derived" / "v1" / "events" / split,
               root / "derived" / "v1" / "opportunity" / split]
    return [root / "store" / "index" / f"{split}.parquet", root / "links" / f"{split}.parquet",
            *(p for f in folders for p in sorted(f.glob("*.parquet")))]


def nuplan(root: Path, blind: bool) -> dict:
    """The analysis of the nuPlan store under `root`; blind: with scrambled labels."""
    links = pq.read_table(root / "links" / "nuplan_seg.parquet", columns=["uid", "archive", "log", "drive", "city", "duration_s"]).to_pandas()
    in_mini = json.loads(IN_MINI.read_text())
    out_of = links["log"].isin([] if blind else in_mini["val"] + in_mini["test"])
    drop, use = set(links.loc[out_of, "uid"].tolist()), links[~out_of]
    cluster, city = use.set_index("uid")["drive"], use.set_index("uid")["city"]
    rng = np.random.default_rng(20261222)
    with nh.dataset("nuplan_seg", root / "store", root / "derived"):
        rows = s46.s45.parts()
        if blind:
            rows = (nh.scramble(d, rng) for d in rows)
        resp = responses(cluster, drop, rng if blind else None)
        res = analyse(nh.h1_rows(rows, drop), resp, cluster, city, womd_reference(WOMD))
    data = {"segments": len(use), "logs": int(use["log"].nunique()), "drives": int(use["drive"].nunique()),
            "hours": round(float(use["duration_s"].sum()) / 3600, 2), "logs_left_out": int(links.loc[out_of, "log"].nunique()),
            "segments_by_city": use["city"].value_counts().to_dict(), "logs_by_archive": use.groupby("archive")["log"].nunique().to_dict()}
    return {"data": data, **res}


def womd_dev() -> dict:
    """The same code on the WOMD development subset, beside the results of s50 there: H1 clustered by drive (deviation D2), H2-H5
    clustered by segment and by drive."""
    ref = json.loads((paths.RESULTS / "dev" / "confirmatory.json").read_text())
    drv = drives.components("training_20s").set_index("uid")["drive"]
    res = analyse(nh.h1_rows(s46.s45.parts(), set()), responses(drv, set()), drv, None, womd_reference(WOMD))
    want = ref["post_hoc"]["overlap_D2"]["cluster_by_drive"]
    got = {"H1": {"estimate": res["family"]["N1"]["log_odds_ratio"], "se": res["family"]["N1"]["se"]},
           **{h: {"estimate": r["estimate"], "se": r["se"]} for h, r in res["secondary"]["responses"].items()}}
    check = {h: {k: [got[h][k], want[h][k]] for k in ("estimate", "se")} for h in want}
    bad = [h for h, c in check.items() if any(abs(a - b) > 1e-9 for a, b in c.values())]
    return {"reproduces_s50": not bad, "differs": bad, "check": check, **res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", type=Path, metavar="ROOT", default=None)
    a = ap.parse_args(argv)
    final = external.name() == "final"                       # refuses unless code and inputs equal the frozen plan
    name = "nuplan_h1.json" if final else ("nuplan_h1_blind.json" if a.blind else "nuplan_h1_womd_dev.json")
    out_file = external.output_file(name)                    # refuses before any work if the result exists
    if final:
        external.require([*inputs(ROOT), IN_MINI, WOMD / "confirmatory.json", WOMD / "cutin_by_gap.D1.json"])
    res = nuplan(ROOT, blind=False) if final else (nuplan(a.blind, blind=True) if a.blind else womd_dev())
    note = {True: "nuPlan val + test, frozen external plan", False: "dry run: " + ("nuPlan with scrambled labels" if a.blind else
                                                                                   "WOMD development subset")}[final]
    out = external.stamp({"note": note, "alpha": nh.ALPHA, "boot": nh.BOOT, **res})
    with open(out_file, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0 if final or a.blind or res["reproduces_s50"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
