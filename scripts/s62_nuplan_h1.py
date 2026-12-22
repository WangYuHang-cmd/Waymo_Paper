"""Stage 62: H1 and its companions on nuPlan, where a human drives the sensor vehicle (prereg/EXTERNAL_PLAN.md, section 3).

    WOMD_EXTERNAL=final python scripts/s62_nuplan_h1.py      # once, after the external plan is frozen: nuPlan val + test
    python scripts/s62_nuplan_h1.py                          # dry run: the same code on the WOMD development subset, whose
                                                             # H1-H5 and D4 blocks it must reproduce (results/dev/)
    python scripts/s62_nuplan_h1.py --blind ROOT             # dry run on another nuPlan store (mini) with scrambled labels:
                                                             # the ego's rows are dropped, random followers take its place

Rows, strata and estimators of H1 by the code of s45, s46, s50 and womdcut.record_loss; the ego of nuPlan in the place of the
SDC; intervals clustered by drive (womdcut/nuplan_h1.py). The logs that the mini split also contains are left out.
  family       the odds ratio PRIMARY, H1 with the lost records made up for. N1: it is 1; N2: it equals the same estimate on WOMD's
               confirmation part (deviation D4); Holm over the two; the reading that the plan attaches to the two decisions
  registered   H1 as registered for WOMD, with nothing made up for, and its ratio to WOMD's H1
  secondary    all of womdcut.record_loss and the attempts of deviation D4, with their ratios to WOMD's; H1 as registered within the
               strata of deviation D3 (distance from the ego, room ahead, own headway), by lag-gap band, with WOMD's mix of
               lag gaps, for cutters within 30 m, outside junctions and by city; exposure, rates and balance of the rows; the
               responses of H2-H5 with the models of s50, and their difference from WOMD's. No correction for multiple
               tests; labelled secondary
Reads the tables of s20, s22 and s25. Writes results/external/nuplan_h1.json once (dry runs: results/external/dev/), aggregates only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from womdcut import drives, external, paths
from womdcut import nuplan_h1 as nh
from womdcut import record_loss as rl

_spec = importlib.util.spec_from_file_location("s50", Path(__file__).resolve().parent / "s50_confirmatory.py")
s50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s50)
s43, s44, s46, s48 = s50.s43, s50.s44, s50.s46, s50.s48

ROOT = paths.FAST / "external" / "nuplan_valtest"         # store/, links/ (s60 --root) and derived/ (s20, s22 with WOMD_FAST_ROOT)
IN_MINI = paths.CODE / "prereg" / "nuplan_logs_in_mini.json"
WOMD, WOMD_DEV = paths.RESULTS / "confirm", paths.RESULTS / "dev"       # results the final run and the dry runs are set beside
WOMD_FILES = {"hypotheses": ("confirmatory.json",), "gap": ("cutin_by_gap.D1.json", "cutin_by_gap.json"),
              "checks": ("cutin_checks.D4.json", "cutin_checks.json")}              # the first that exists is read
ATTEMPTS = (*s46.REACH, *(f"{name}_and_sdc_distance" for name in s46.REACH), "completed", "completed_of_resolved")
RESPONSES = {"H2": ("follower_is_sdc", "response"), "H3": ("follower_is_sdc", "f_min_after"),
             "H4": ("follower_is_sdc", "open_3"), "H5": ("cutter_is_sdc", "response")}


class Sums:
    """What the parts of the rows add up to: Mantel-Haenszel sums of H1 and its secondary versions (`h1`), of the attempts (`tries`)
    and of womdcut.record_loss (`loss`), and the sums of the balance table. `city`: uid -> city (None: no split by city)."""

    def __init__(self, city: pd.Series | None) -> None:
        self.city, self.h1, self.balance, self.loss = city, defaultdict(list), {}, {}
        self.tries: dict[str, dict] = {"all_rows": {}, "near": {}}

    def add(self, p: nh.Part) -> None:
        if p.h1.empty:
            return
        s46.balance_sums(self.balance, p.h1)
        d = s46.bands(p.h1)
        for name, keys in s46.EXTRA_STRATA.items():
            self.h1["strata", name].append(nh.segment_sums(s46, d, keys))       # as_H1: no extra key
        for key, keep in self._subsets(d):
            if keep.any():
                self.h1[key].append(nh.segment_sums(s46, d[keep]))
        x = s46.loss_columns(d, p.raw, p.attempts, p.records, p.changes)
        rl.collect(self.loss, x)
        s46.attempt_sums(self.tries["all_rows"], d, p.raw, p.attempts)
        s46.attempt_sums(self.tries["near"], d[x["near"]], p.raw, p.attempts)

    def _subsets(self, d: pd.DataFrame) -> Iterator[tuple[tuple[str, str], pd.Series]]:
        gap = np.digitize(d["lag_gap"], s46.GAP_CUTS)
        yield from ((("gap", name), pd.Series(gap == b, index=d.index)) for b, name in enumerate(nh.GAP_NAMES))
        yield ("subset", "cutter_within_30_m"), d["sdc_dist"] <= nh.NEAR_SENSITIVITY
        yield ("subset", "outside_junctions"), d["junction"] == 0
        if self.city is not None:
            where = d["uid"].map(self.city)
            yield from ((("city", c), where == c) for c in sorted(self.city.unique()))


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


def womd_files(folder: Path) -> dict[str, Path]:
    """The files of WOMD's results in `folder` that the analysis reads (WOMD_FILES)."""
    out = {what: next((folder / n for n in names if (folder / n).exists()), None) for what, names in WOMD_FILES.items()}
    if None in out.values():
        raise FileNotFoundError(f"{folder} holds none of {[WOMD_FILES[what] for what, f in out.items() if f is None]}")
    return out


def womd_reference(folder: Path) -> dict:
    """What the analysis takes from the frozen WOMD results: H1-H5 (log odds ratio or difference, standard error); H1 by lag-gap band
    (standard error from the 95% percentile interval of its bootstrap); H1 outside junctions, the odds ratios of
    womdcut.record_loss and those of the attempts (deviation D4)."""
    hyp, by_gap, checks = (json.loads(f.read_text()) for f in womd_files(folder).values())
    gap = {}
    for band, r in by_gap["neither_mined"].items():
        w = r["within_segment"]
        lo, hi = w["ci"]
        gap[band] = {"log_odds_ratio": w["log_odds_ratio"], "n_ref": w["cut_ins_in_those_strata"]["sdc"],
                     "se": math.log(hi / lo) / (2 * 1.96) if lo > 0 and math.isfinite(hi) else None}
    tries = checks["post_hoc_h1_attempts"]
    return {"H": {h: {"estimate": r["estimate"], "se": r["se"]} for h, r in hyp["hypotheses"].items()}, "gap": gap,
            "outside_junctions": odds_only(checks["post_hoc_h1_junction"]["outside_junctions"]),
            "record_loss": {who: {name: odds_only(r) for name, r in x.items()}
                            for who, x in checks["post_hoc_h1_record_loss"]["odds_ratio"].items()},
            "attempts": {rows: {name: odds_only(x[name]) for name in ATTEMPTS} for rows, x in (("all_rows", tries), ("near", tries["near"]))}}


def odds_only(r: dict) -> dict:
    return {k: r.get(k) for k in ("log_odds_ratio", "se", "odds_ratio")}


def beside_womd(r: dict, womd: dict) -> dict:
    """The estimate r with its ratio to WOMD's (none where either has no estimate)."""
    known = r.get("log_odds_ratio") is not None and womd.get("log_odds_ratio") is not None
    return {**r, "over_womd": nh.ratio(r, womd) if known else None}


def analyse(parts: Iterable[nh.Part], resp: dict, cluster: pd.Series, city: pd.Series | None, womd: dict) -> dict:
    """The planned output from the parts of the tables and the estimates of responses(). cluster: uid -> drive of every segment."""
    sums = Sums(city)
    with nh.clustered(s46, cluster):
        for p in parts:
            sums.add(p)
        drive = pd.Series(pd.factorize(cluster)[0], index=cluster.index)
        for acc in sums.tries.values():                                   # pooled_odds draws the units it finds in `uid`
            acc["credited"] = [g.assign(uid=g["uid"].map(drive)) for g in acc["credited"]]
        tries = {rows: s46.attempts_from(acc) for rows, acc in sums.tries.items()}
    est = {key: nh.odds_ratio(s46, ps, cluster) for key, ps in sums.h1.items()}
    loss = rl.result(sums.loss, nh.BOOT, cluster=cluster)
    loss["odds_ratio"] = {who: {name: beside_womd(r, womd["record_loss"][who][name]) for name, r in x.items()}
                          for who, x in loss["odds_ratio"].items()}
    for rows, x in tries.items():
        x.update({name: beside_womd(x[name], womd["attempts"][rows][name]) for name in ATTEMPTS})
    by_gap = {name: est["gap", name] for name in nh.GAP_NAMES if ("gap", name) in est}
    for h, r in resp.items():
        w = womd["H"][h]
        d, se = r["estimate"] - w["estimate"], math.hypot(r["se"], w["se"])
        r["minus_womd"] = {"estimate": d, "se": se, "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)],
                           "p_uncorrected": float(2 * norm.sf(abs(d / se)))}
    who, name = nh.PRIMARY
    h1_womd = {"log_odds_ratio": womd["H"]["H1"]["estimate"], "se": womd["H"]["H1"]["se"]}
    subsets = {k[1]: v for k, v in est.items() if k[0] == "subset"}
    subsets["outside_junctions"] = beside_womd(subsets["outside_junctions"], womd["outside_junctions"])
    return {"family": {"estimate": f"{who}: {name}", **nh.family(loss["odds_ratio"][who][name], womd["record_loss"][who][name])},
            "registered": beside_womd(est["strata", "as_H1"], h1_womd),
            "secondary": {"record_loss": loss, "attempts": tries,
                          "extra_strata": {k: est["strata", k] for k in s46.EXTRA_STRATA if k != "as_H1"}, "by_lag_gap": by_gap,
                          "ratio_to_womd_with_womd_gap_mix": nh.standardised_ratio(by_gap, womd["gap"]), **subsets,
                          "by_city": {k[1]: v for k, v in est.items() if k[0] == "city"},
                          "rows": s46.balance_from(sums.balance), "responses": resp}}


def inputs(root: Path) -> list[Path]:
    """Every file the analysis of the nuPlan store under `root` reads (pinned by womdcut.external for the final run)."""
    split = "nuplan_seg"
    folders = [root / "store" / split / "tracks", root / "store" / split / "maps", root / "derived" / "v1" / "events" / split,
               *(root / "derived" / "v1" / table / split for table in ("opportunity", "attempts", "records"))]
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
        resp = responses(cluster, drop, rng if blind else None)
        res = analyse(nh.read_parts(s46, drop, rng if blind else None), resp, cluster, city, womd_reference(WOMD_DEV if blind else WOMD))
    data = {"segments": len(use), "logs": int(use["log"].nunique()), "drives": int(use["drive"].nunique()),
            "hours": round(float(use["duration_s"].sum()) / 3600, 2), "logs_left_out": int(links.loc[out_of, "log"].nunique()),
            "segments_by_city": use["city"].value_counts().to_dict(), "logs_by_archive": use.groupby("archive")["log"].nunique().to_dict()}
    return {"data": data, **res}


def womd_dev() -> dict:
    """The same code on the WOMD development subset, beside the results there: estimates and standard errors of s50 clustered by drive
    (deviation D2), and the estimates of s46's blocks of deviation D4 (whose intervals draw segments)."""
    ref, womd = json.loads((WOMD_DEV / "confirmatory.json").read_text()), womd_reference(WOMD_DEV)
    drv = drives.components("training_20s").set_index("uid")["drive"]
    res = analyse(nh.read_parts(s46, set()), responses(drv, set()), drv, None, womd)
    want = ref["post_hoc"]["overlap_D2"]["cluster_by_drive"]
    got = {"H1": {"estimate": res["registered"]["log_odds_ratio"], "se": res["registered"]["se"]},
           **{h: {"estimate": r["estimate"], "se": r["se"]} for h, r in res["secondary"]["responses"].items()}}
    check = {h: {k: [got[h][k], want[h][k]] for k in ("estimate", "se")} for h in want}
    sec = res["secondary"]
    pairs = {**{f"record_loss {who} {k}": (r, womd["record_loss"][who][k]) for who, x in sec["record_loss"]["odds_ratio"].items() for k, r in x.items()},
             **{f"attempts {rows} {k}": (x[k], womd["attempts"][rows][k]) for rows, x in sec["attempts"].items() for k in ATTEMPTS},
             "outside_junctions": (sec["outside_junctions"], womd["outside_junctions"])}
    check |= {name: {"estimate": [a["log_odds_ratio"], b["log_odds_ratio"]]} for name, (a, b) in pairs.items()}
    bad = [h for h, c in check.items() if any(abs(a - b) > 1e-9 for a, b in c.values())]
    return {"reproduces_womd_dev": not bad, "differs": bad, "check": check, **res}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", type=Path, metavar="ROOT", default=None)
    a = ap.parse_args(argv)
    final = external.name() == "final"                       # refuses unless code and inputs equal the frozen plan
    name = "nuplan_h1.json" if final else ("nuplan_h1_blind.json" if a.blind else "nuplan_h1_womd_dev.json")
    out_file = external.output_file(name)                    # refuses before any work if the result exists
    if final:
        external.require([*inputs(ROOT), IN_MINI, *womd_files(WOMD).values()])
    res = nuplan(ROOT, blind=False) if final else (nuplan(a.blind, blind=True) if a.blind else womd_dev())
    note = {True: "nuPlan val + test, frozen external plan", False: "dry run: " + ("nuPlan with scrambled labels" if a.blind else
                                                                                   "WOMD development subset")}[final]
    out = external.stamp({"note": note, "alpha": nh.ALPHA, "boot": nh.BOOT, **res})
    with open(out_file, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0 if final or a.blind or res["reproduces_womd_dev"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
