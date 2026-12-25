"""Stage 46: is the higher cut-in hazard in front of the SDC (B1) a measurement or selection artefact? DEVELOPMENT subset.

    python scripts/s46_dev_cutin_checks.py [--boot 1000] [--d4-only]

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
Deviation D1 (prereg/DEVIATIONS.md, memory only): part by part, with per-segment Mantel-Haenszel sums combined
(mh_segments, mh_combine) and the blockwise logistic fits of s45.logit_cluster.
Post hoc (deviation D3 on the confirmation part, V1 on the validation split), on the rows of H1 (cutter within 60 m of
the SDC, neither participant mined):
  post_hoc_h1_extra_strata   H1's odds ratio with extra strata inside its own: bands of the cutter's distance from the
                             SDC, of the room ahead of it in the target lane, of its headway to its own leader, and
                             their combinations (EXTRA_STRATA; as_H1 repeats H1 with the procedure of s50);
  post_hoc_h1_balance        exposure, crude onset rate, and the covariates of the rows by follower kind with
                             standardized differences.
Post hoc (deviation D4 on the confirmation part, V2 on the validation split), on the same rows; all but the first read
the attempts and vehicle records of scripts/s25_attempts.py (womdcut.attempts, womdcut.attempt_rows):
  post_hoc_h1_lane_strata    H1's odds ratio with extra strata inside its own: the same target lane, the side, ten lag-gap
                             bands (FINE_GAP), and target lane x ten bands (LANE_STRATA);
  post_hoc_h1_follower_size  H1 with only the human followers whose box is CAR long (the SDC's rows unchanged), and the
                             shares of the rows and cut-ins of the shorter and longer ones;
  post_hoc_h1_records        does tracking end sooner in front of the SDC, or of human followers? A row is lost when the
                             run of valid states of the cutter that holds t ends within LOST_S after t while the segment
                             goes on for GOES_ON_S or more. On the rows with LEFT_S or more of the segment left: shares
                             lost (of human followers too) and the odds ratio of being lost in H1's strata; and H1 on all
                             rows when the lane changes that miss only the dwell because the cutter's record ended
                             (crossed_lost) count as cut-ins;
  post_hoc_h1_like_for_like  H1 between followers that are recorded alike (womdcut.like_for_like): the SDC against the
                             human followers beside it at the same instant, on the rows whose cutter is expected to be
                             within 60 m of the SDC 3.5 s later, with weights that make up for the records that end before
                             the cut-in is complete (womdcut.record_loss). The main comparison is the one outside
                             junctions; the others are its companions. Reads the lane changes of scripts/s20_events.py too;
  post_hoc_h1_attempts       attempts in place of completed changes. The outcome is the onset of an attempt towards the
                             row's side in [t, t + 0.5 s), credited once, to the nearest follower; rows of a cutter
                             inside one of its attempts leave the risk set. Odds ratios in H1's strata of all attempts and
                             of those that reach 0.3 m or more over the line (each also within the distance bands db), and
                             of those that end completed; outcome classes by follower kind; the share completed
                             among the resolved ones (RESOLVED) and its odds ratio over lag-gap band x cutter-speed band, all
                             segments together; crude rates. `side_by_side` repeats the block with only the attempts
                             between lanes that ran side by side (womdcut.attempt_rows.side_by_side): at forks, merges and
                             turning paths through a junction the midline of two centrelines is no lane line, and most
                             attempts not completed there are the lane bending away from a car that drives straight on.
Two more of the same deviations need no other table:
  post_hoc_h1_junction       H1 over the rows outside junctions and over those in one (JUNCTIONS);
  post_hoc_h1_estimators     H1's rows within 30 m and within 60 m of the SDC: the odds ratio within segments beside the
                             logistic model of `near` fitted only to the rows whose segment, or whose stratum of H1,
                             holds rows of both kinds of follower (MATCHED). `near` fits every row, also of segments in
                             which no human follower comes that close to the SDC, or in which the SDC is no follower.
--d4-only leaves out everything older than these deviations: less memory, and the older results are on file. The runs of
the confirmation part and of the validation split, which take no options, always leave it out.
Writes results/dev/cutin_checks.json (aggregates only).
A run that names a deviation of HANDED_OVER goes to the script there, which is not in the frozen tags and so cannot itself read held-out data
(womdcut.sample); everything else is unchanged for these.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import attempt_rows as ar
from womdcut import attempts as at
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut import sample


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[:3], Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s45, s53 = _script("s45_dev_cutin_hazard"), _script("s53_attempt_tables")

DIST_CUTS = (30.0, 60.0, 100.0)
DIST_NAMES = ("0-30 m", "30-60 m", "60-100 m", ">100 m")
GAP_CUTS = (5.0, 10.0, 20.0, 40.0)
SPEED_CUTS = (8.0, 15.0)
TERMS = ["lag_gap", "lead_gap_f", "has_lead", "v_c", "own_thw_f", "has_own", "lane_end_100", "left", "freeway", "junction"]
GRADIENT_FIT = ["uid", "y", "weight", "band", *TERMS]
NEAR_FIT = ["uid", "y", "sdc", "weight", "mining", "sdc_dist", "leader_b_is_sdc", *TERMS]
IDENTITY = ["y", "sdc", "sdc_dist", "ev_lag_is_f"]

# Post hoc (deviations D3 on the confirmation part, V1 on the validation split): H1 also within bands of three
# quantities its strata leave out. Band 0 of the last two: no such leader within 100 m.
DIST_BANDS = (15.0, 30.0, 45.0)      # m, the cutter's distance from the SDC (rows within NEAR of it)
LEAD_BANDS = (10.0, 20.0, 40.0)      # m, bumper gap from the cutter to the leader L in the target lane (room ahead)
OWN_BANDS = (1.0, 2.0, 4.0)          # s, the cutter's time headway to the leader in its own lane
NEAR = 60.0                          # m, as H1
HANDED_OVER = {"D5": "s54_lane_match", "V3": "s54_lane_match", "D6": "s65_street_errors", "V4": "s65_street_errors"}
EXTRA_STRATA = {"as_H1": (), "sdc_distance": ("db",), "room_ahead": ("lb",), "own_headway": ("hb",),
                "sdc_distance_and_room_ahead": ("db", "lb"), "all_three": ("db", "lb", "hb")}
EXTRA_BOOT = 2000                    # draws, as H1 in s50
BALANCE = ("lag_gap", "lead_gap", "has_lead", "v_c", "v_f", "closing_lag", "own_thw_f", "has_own", "sdc_dist", "freeway",
           "junction", "left")       # lead_gap over rows with a leader, own_thw_f over rows with an own leader

# Post hoc (deviations D4 on the confirmation part, V2 on the validation split): the same target lane, the size of the
# human followers, the end of the records, and attempts.
FINE_GAP = (2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)     # m, lag gap
LANE_STRATA = {"lane_b": ("lane_b",), "side": ("side",), "fine_gap": ("fb",), "lane_b_and_fine_gap": ("lane_b", "fb")}
CAR = (4.0, 6.0)                     # m, box length of the human followers kept
CAR_NAMES = ("below_4_m", "4_to_6_m", "above_6_m")
LOST_S, LEFT_S = 5.0, 6.0            # s, see lost()
REACH = {"attempts": 0.0, "attempts_reach_0.3_m": 0.3}             # m, least reach over the line (reach_max)
RESOLVED = ("completed", "crossed_other", "returned")
RAW = ["uid", "dev", "t", "cutter_id", "side", "follower_id", "lane_b", "lag_dist"]
KINDS = ((1, "sdc"), (0, "hdv"))
JUNCTIONS = ((0, "outside_junctions"), (1, "in_junctions"))
NEAR_M = (30, 60)                    # m from the SDC: rows on which the two estimators of H1 are compared
MATCHED = {"matched_segments": ["uid"], "matched_strata": ["uid", "gb", "vb"]}
MATCH_FLAGS = [f"{name}_{m}" for m in NEAR_M for name in MATCHED]


def near(d: pd.DataFrame) -> dict:
    out = {}
    subsets = {"near_60": d[d["sdc_dist"] <= 60], "near_30": d[d["sdc_dist"] <= 30]}
    n60 = subsets["near_60"]
    subsets["near_60_no_sdc_leader"] = n60[~((n60["sdc"] == 0) & n60["leader_b_is_sdc"].astype(bool))]
    for name, x in subsets.items():
        out[name] = {"total": s45.fit(x, s45.TOTAL), "neither_mined": s45.fit(x[x["mining"] == "neither"], s45.TOTAL)}
    return out


def gradient_sums(acc: dict, d: pd.DataFrame) -> pd.DataFrame:
    """Add the distance-band sums of the human-follower rows of d to acc; return their thinned rows for the fit."""
    x = d[(d["sdc"] == 0) & np.isfinite(d["sdc_dist"])].copy()
    x["band"] = np.digitize(x["sdc_dist"], DIST_CUTS)
    acc["rows"] = acc.get("rows", 0) + len(x)
    for b in range(len(DIST_NAMES)):
        g = x[x["band"] == b]
        a = acc.setdefault(b, [0, 0.0, 0.0])
        a[0] += int(g["y"].sum())
        a[1] += float(g["weight"].sum())
        a[2] += float((g["y"] * g["weight"]).sum())
    return s45.thin(x)[GRADIENT_FIT]


def gradient_from(acc: dict, xt: pd.DataFrame) -> dict:
    """Human-follower rows only: weighted rates by distance band, and the odds ratios of the bands 30-60, 60-100
    and >100 m against 0-30 m (TOTAL model with distance bands in place of the SDC indicator)."""
    out: dict = {"rows": acc.get("rows", 0)}
    for b, name in enumerate(DIST_NAMES):
        cut, w, yw = acc.get(b, [0, 0.0, 0.0])
        secs = 0.5 * w
        out[name] = {"cut_ins": cut, "opportunity_s": round(float(secs), 1),
                     "per_1000_s": round(float(1000 * yw / secs), 2) if secs else None}
    params, bse = s45.glm_cluster(s45.TOTAL.replace("y ~ sdc +", "y ~ C(band) +"), xt)
    for b, name in enumerate(DIST_NAMES[1:], start=1):
        if f"C(band)[T.{b}]" not in params:            # empty band (no cutter is beyond about 83 m of the SDC)
            continue
        coef, se = float(params[f"C(band)[T.{b}]"]), float(bse[f"C(band)[T.{b}]"])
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


def mh_segments(d: pd.DataFrame, keys: tuple[str, ...] = ()) -> dict:
    """Per-segment Mantel-Haenszel sums (F = SDC vs human) within segment x lag-gap band x cutter-speed band
    (x `keys`) over rows of the full risk set, segments in order of first appearance, and the counts of the strata
    holding both kinds of rows. A segment never crosses a stored part, so the sums of consecutive parts, joined by
    mh_combine, are exactly those of all their rows at once (deviation D1: memory)."""
    if not (d["weight"] == 1.0).all():
        raise ValueError("Mantel-Haenszel needs the full risk set: sampled rows with weights bias it in sparse strata")
    if len(d) == 0:
        return {"num": np.zeros(0), "den": np.zeros(0), "strata_with_both": 0, "segments_with_both": 0,
                "e1_both": 0.0, "e0_both": 0.0}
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
    both = (e1 + n1 > 0) & (e0 + n0 > 0)
    return {"num": np.bincount(seg_of_stratum, weights=num, minlength=n_seg),
            "den": np.bincount(seg_of_stratum, weights=den, minlength=n_seg),
            "strata_with_both": int(both.sum()), "segments_with_both": int(np.unique(seg_of_stratum[both]).size),
            "e1_both": float(e1[both].sum()), "e0_both": float(e0[both].sum())}


def mh_combine(parts: list[dict], n_boot: int, seed: int = 20261213, draws_out: list | None = None) -> dict:
    """Mantel-Haenszel odds ratio from the per-segment sums of mh_segments, in part order; segment bootstrap
    (multinomial draws in chunks of 200)."""
    seg_num = np.concatenate([p["num"] for p in parts])
    seg_den = np.concatenate([p["den"] for p in parts])
    n_seg = seg_num.size
    rng, prob, chunks = np.random.default_rng(seed), np.full(n_seg, 1.0 / n_seg), []
    for done in range(0, n_boot, 200):
        draws = rng.multinomial(n_seg, prob, size=min(200, n_boot - done))
        chunks.append((draws @ seg_num) / (draws @ seg_den))
    boot = np.concatenate(chunks) if chunks else np.array([])
    if draws_out is not None:
        draws_out.extend(boot.tolist())
    return {"odds_ratio": round(float(seg_num.sum() / seg_den.sum()), 3),
            "log_odds_ratio": float(np.log(seg_num.sum() / seg_den.sum())),
            "ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "strata_with_both": sum(p["strata_with_both"] for p in parts),
            "segments_with_both": sum(p["segments_with_both"] for p in parts),
            "cut_ins_in_those_strata": {"sdc": int(sum(p["e1_both"] for p in parts)),
                                        "hdv": int(sum(p["e0_both"] for p in parts))}}


def mantel_haenszel(d: pd.DataFrame, n_boot: int, seed: int = 20261213, draws_out: list | None = None,
                    keys: tuple[str, ...] = ()) -> dict:
    """Mantel-Haenszel odds ratio (F = SDC vs human) within segment x lag-gap band x cutter-speed band (x `keys`),
    on rows of the full risk set; segment bootstrap (multinomial draws in chunks of 200)."""
    return mh_combine([mh_segments(d, keys)], n_boot, seed, draws_out)


def bands(d: pd.DataFrame) -> pd.DataFrame:
    """d with the band columns of EXTRA_STRATA: db (distance to the SDC), lb (room ahead in the target lane, 0 without a
    leader), hb (headway to the leader in the own lane, 0 without one)."""
    lead = np.where(d["has_lead"] == 1, 1 + np.digitize(d["lead_gap"].fillna(0.0), LEAD_BANDS), 0)
    own = np.where(d["has_own"] == 1, 1 + np.digitize(d["own_thw_f"], OWN_BANDS), 0)
    return d.assign(db=np.digitize(d["sdc_dist"], DIST_BANDS), lb=lead, hb=own)


def extra_strata(parts: dict[str, list[dict]]) -> dict:
    """H1's odds ratio within its strata and the extra bands (Mantel-Haenszel, segment bootstrap with EXTRA_BOOT draws):
    log odds ratio, its bootstrap standard error, the odds ratio with a normal 95% interval (as ci95 of s50) and the
    percentile interval, and the cut-ins in the strata that hold both kinds of rows."""
    return {name: odds(ps, EXTRA_STRATA[name]) for name, ps in parts.items()}


def interval(est: float, draws: list[float] | np.ndarray) -> dict:
    """An odds ratio with its bootstrap standard error (of the log) and normal 95% interval, from the log odds ratio
    `est` and the bootstrap draws of the odds ratio."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lb = np.log(np.asarray(draws))
    se = float(np.std(lb[np.isfinite(lb)], ddof=1))
    return {"log_odds_ratio": est, "se": se, "odds_ratio": round(math.exp(est), 4),
            "ci95": [round(math.exp(est - 1.96 * se), 4), round(math.exp(est + 1.96 * se), 4)]}


def odds(ps: list[dict], keys: tuple[str, ...] = (), outcome: str = "cut_ins") -> dict:
    """One Mantel-Haenszel odds ratio of the sums `ps` (mh_segments per part, with the extra keys `keys`) in the form of
    post_hoc_h1_extra_strata; `outcome` names what the column y of the rows was."""
    draws: list[float] = []
    r = mh_combine(ps, EXTRA_BOOT, draws_out=draws)
    return {"extra_keys": list(keys), **interval(r["log_odds_ratio"], draws), "percentile_ci": r["ci"],
            "strata_with_both": r["strata_with_both"], "segments_with_both": r["segments_with_both"],
            f"{outcome}_in_those_strata": r["cut_ins_in_those_strata"]}


def balance_sums(acc: dict, d: pd.DataFrame) -> None:
    """Add the rows of d (H1 rows) to the running count, sum and sum of squares of each BALANCE column by follower kind."""
    for g, name in ((1, "sdc"), (0, "hdv")):
        x = d[d["sdc"] == g]
        a = acc.setdefault(name, {"rows": 0, "cut_ins": 0, "n": np.zeros(len(BALANCE)), "s": np.zeros(len(BALANCE)),
                                  "ss": np.zeros(len(BALANCE))})
        a["rows"] += len(x)
        a["cut_ins"] += int(x["y"].sum())
        m = x[list(BALANCE)].to_numpy(float).copy()
        m[x["has_lead"].to_numpy() == 0, BALANCE.index("lead_gap")] = np.nan
        m[x["has_own"].to_numpy() == 0, BALANCE.index("own_thw_f")] = np.nan
        ok = np.isfinite(m)
        m = np.where(ok, m, 0.0)
        a["n"] += ok.sum(axis=0)
        a["s"] += m.sum(axis=0)
        a["ss"] += (m * m).sum(axis=0)


def _finite(v: float, digits: int = 3) -> float | None:
    """v rounded, or None where it is not finite (an empty or constant column)."""
    return round(float(v), digits) if np.isfinite(v) else None


def balance_from(acc: dict) -> dict:
    """The covariates of H1's rows by follower kind: means, standard deviations and the standardized difference
    (SDC - human over the root mean variance), with the exposure (0.5 s per row) and the crude onset rate."""
    out: dict = {}
    stats = {}
    for name, a in acc.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = a["s"] / a["n"]
            var = a["ss"] / a["n"] - mean ** 2
        stats[name] = (mean, var)
        hours = a["rows"] * 0.5 / 3600
        out[name] = {"rows": a["rows"], "opportunity_hours": round(hours, 2), "cut_ins": a["cut_ins"],
                     "per_1000_s": round(1000 * a["cut_ins"] / (0.5 * a["rows"]), 3) if a["rows"] else None,
                     "mean": {c: _finite(v) for c, v in zip(BALANCE, mean, strict=True)},
                     "sd": {c: _finite(np.sqrt(np.maximum(v, 0.0))) for c, v in zip(BALANCE, var, strict=True)}}
    if {"sdc", "hdv"} <= set(stats):
        (m1, v1), (m0, v0) = stats["sdc"], stats["hdv"]
        with np.errstate(invalid="ignore", divide="ignore"):
            smd = (m1 - m0) / np.sqrt((v1 + v0) / 2)
        out["standardized_difference"] = {c: _finite(v) for c, v in zip(BALANCE, smd, strict=True)}
    return out


def companion(path: str, table: str) -> Path:
    """The part of a table of scripts/s25_attempts.py that goes with the stored opportunity part `path`:
    .../opportunity[_dev]/<split>/part-NNN.parquet -> .../<table>[_dev]/<split>/part-NNN.parquet."""
    p = Path(path)
    return p.parents[2] / p.parents[1].name.replace("opportunity", table) / p.parent.name / p.name


def as_pinned(p: Path) -> Path:
    """The part `p` of a table of scripts/s25_attempts.py; ValueError on a frozen sample unless it is the one of
    prereg/attempt_tables.json."""
    if sample.name() != "dev":
        want = json.loads(s53.PINNED.read_text()).get(f"{p.parents[1].name}/{p.parent.name}", {}).get(p.name)
        if want is None or s53.sha256(p) != want:
            raise ValueError(f"{p} is not the part that {s53.PINNED.name} holds")
    return p


def companions(path: str, filters: list | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(raw, attempts, records) of the sample's scenarios in one stored opportunity part: its rows as stored (columns RAW,
    every follower and target lane) and the two tables of scripts/s25_attempts.py."""
    out = [pq.read_table(path, columns=RAW, filters=filters).to_pandas()]
    for table in ("attempts", "records"):
        d = pq.read_table(as_pinned(companion(path, table))).to_pandas()
        out.append(d[sample.keep(d["dev"])].reset_index(drop=True))
    for d in out:
        sample.check_split(d["uid"])
    return tuple(out)


def lane_changes(path: str) -> pd.DataFrame:
    """The lane changes of the sample's scenarios in the part of scripts/s20_events.py that goes with the stored opportunity
    part `path`."""
    p = Path(path)
    ev = pq.read_table(p.parents[2] / "events" / p.parent.name / p.name,
                       columns=["uid", "dev", "object_id", "t_on", "t_touch", "t_x", "valid"]).to_pandas()
    ev = ev[sample.keep(ev["dev"])].reset_index(drop=True)
    sample.check_split(ev["uid"])
    return ev


def alike(h1: pd.DataFrame, raw: pd.DataFrame, att: pd.DataFrame, rec: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """H1's rows as womdcut.like_for_like takes them."""
    x = h1.assign(gb=np.digitize(h1["lag_gap"], GAP_CUTS), vb=np.digitize(h1["v_c"], SPEED_CUTS), to_left=h1["left"])
    return rl.columns(x, rec, ev, ar.tries(h1, raw, att)).assign(**{k: x[k] for k in lfl.COVARIATES})


def by_kind(sdc: pd.Series | np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Numbers of rows with follower SDC and human (in the order of KINDS), of those where `mask` holds if given."""
    s = np.asarray(sdc) == 1
    m = np.ones(s.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return np.array([int((s & m).sum()), int((~s & m).sum())])


def named(counts: np.ndarray) -> dict:
    return {name: int(n) for (_, name), n in zip(KINDS, counts, strict=True)}


def shares(num: np.ndarray, den: np.ndarray, digits: int = 4) -> dict:
    return {name: round(float(a / b), digits) if b else None for (_, name), a, b in zip(KINDS, num, den, strict=True)}


def add(acc: dict, key: str, value: np.ndarray) -> None:
    acc[key] = acc[key] + value if key in acc else value


def lane_strata_sums(acc: dict, h1: pd.DataFrame) -> None:
    """Add H1's sums with each of LANE_STRATA."""
    x = h1.assign(fb=np.digitize(h1["lag_gap"], FINE_GAP))
    for name, keys in LANE_STRATA.items():
        acc.setdefault(name, []).append(mh_segments(x, keys))


def follower_size_sums(acc: dict, h1: pd.DataFrame, rec: pd.DataFrame) -> None:
    """Add H1's sums with the human followers whose box is CAR long, and the rows and cut-ins of all by length class."""
    length = ar.tracked(h1, rec, "follower")["length"].to_numpy()
    if not np.isfinite(length).all():
        raise ValueError("a follower without a vehicle record: the records table does not belong to these rows")
    size, human = np.digitize(length, CAR), (h1["sdc"] == 0).to_numpy()     # CAR[0] <= length < CAR[1]: class 1
    acc.setdefault("mh", []).append(mh_segments(h1[~human | (size == 1)]))
    acc.setdefault("sdc_length", set()).update(np.unique(length[~human]).round(2).tolist())
    for key, y in (("rows", np.ones(len(h1))), ("cut_ins", h1["y"].to_numpy(float))):
        add(acc, key, np.bincount(size[human], weights=y[human], minlength=len(CAR_NAMES)).astype(int))


def follower_size_from(acc: dict) -> dict:
    out = {"human_followers_4_to_6_m": odds(acc["mh"]), "sdc_length_m": sorted(acc["sdc_length"])}
    for key in ("rows", "cut_ins"):
        n = acc[key]
        out[f"{key}_of_human_followers"] = {name: {"n": int(v), "share": round(float(v / n.sum()), 4) if n.sum() else None}
                                            for name, v in zip(CAR_NAMES, n, strict=True)}
    return out


def lost(t: np.ndarray, end: np.ndarray, t_last: np.ndarray) -> np.ndarray:
    """bool: a record that ends at `end` (the run of valid states that holds t) is lost for the row at t: it ends within
    LOST_S after t, and the segment, whose last time is t_last, goes on for rl.GOES_ON_S or more after it."""
    return (end - t <= LOST_S + at.TOL) & (t_last - end >= rl.GOES_ON_S - at.TOL)


def records_sums(acc: dict, h1: pd.DataFrame, raw: pd.DataFrame, att: pd.DataFrame, rec: pd.DataFrame) -> None:
    """Add the sums of post_hoc_h1_records (module docstring)."""
    t, c, f = h1["t"].to_numpy(), ar.tracked(h1, rec, "cutter"), ar.tracked(h1, rec, "follower")
    left = (c["t_last"].to_numpy() - t) >= LEFT_S - at.TOL
    x = h1[left]
    lost_c = lost(t, c["end"].to_numpy(), c["t_last"].to_numpy())[left]
    lost_f = lost(t, f["end"].to_numpy(), f["t_last"].to_numpy())[left]
    add(acc, "rows", by_kind(x["sdc"]))
    add(acc, "lost_cutter", by_kind(x["sdc"], lost_c))
    add(acc, "lost_follower", by_kind(x["sdc"], lost_f))
    also = ar.credited(h1, ar.credit(raw, att[att["outcome"] == "crossed_lost"])) & (h1["y"] == 0).to_numpy()
    add(acc, "also", by_kind(h1["sdc"], also))
    for key, d in (("lost", x.assign(y=lost_c.astype(int))), ("crossed_lost", h1.assign(y=h1["y"] + also))):
        acc.setdefault(f"mh_{key}", []).append(mh_segments(d))


def records_from(acc: dict) -> dict:
    n = acc["rows"]
    return {"rows_with_6_s_left": named(n),
            "rows_lost_cutter": named(acc["lost_cutter"]), "share_lost_cutter": shares(acc["lost_cutter"], n),
            "rows_lost_human_follower": int(acc["lost_follower"][1]),
            "share_lost_human_follower": shares(acc["lost_follower"], n)["hdv"],
            "odds_ratio_lost_cutter": odds(acc["mh_lost"], outcome="lost_rows"),
            "crossed_lost_counted_as_cut_ins": named(acc["also"]),
            "h1_with_crossed_lost": odds(acc["mh_crossed_lost"])}


def attempt_sums(acc: dict, h1: pd.DataFrame, raw: pd.DataFrame, att: pd.DataFrame) -> None:
    """Add the sums of post_hoc_h1_attempts (module docstring); h1 with the columns of bands()."""
    inside = ar.inside(h1, att)
    risk = h1[~inside]
    credits = ar.credit(raw, att)                              # one opportunity per attempt
    which = credits["attempt"].to_numpy()
    reach, outcome = att["reach_max"].to_numpy()[which], att["outcome"].to_numpy(object)[which]
    add(acc, "rows", by_kind(risk["sdc"]))
    add(acc, "inside", by_kind(h1["sdc"], inside))
    chosen = {name: reach >= least for name, least in REACH.items()}
    chosen["completed"] = outcome == "completed"
    for name, m in chosen.items():
        x = risk.assign(y=ar.credited(risk, credits[m]).astype(int))
        add(acc, f"y_{name}", by_kind(x["sdc"], x["y"] == 1))
        acc.setdefault(f"mh_{name}", []).append(mh_segments(x))
        if name in REACH:
            acc.setdefault(f"mh_{name}_db", []).append(mh_segments(x, ("db",)))
    got = risk[[*ar.OPPORTUNITY, "sdc", "lag_gap", "v_c"]].merge(credits.assign(outcome=outcome), on=list(ar.OPPORTUNITY))
    acc.setdefault("credited", []).append(got[["uid", "sdc", "lag_gap", "v_c", "outcome"]])


def pooled_odds(x: pd.DataFrame, n_boot: int = EXTRA_BOOT, seed: int = 20261213) -> dict:
    """Mantel-Haenszel odds ratio of the boolean column `done` (F = SDC vs human) over lag-gap band x cutter-speed band with
    all segments together; bootstrap over the segments of the rows (multinomial draws, the bands' tables rebuilt from
    the drawn segments), in the form of post_hoc_h1_extra_strata."""
    seg, uids = pd.factorize(x["uid"])
    band = np.digitize(x["lag_gap"], GAP_CUTS) * (len(SPEED_CUTS) + 1) + np.digitize(x["v_c"], SPEED_CUTS)
    n_seg, n_band = len(uids), (len(GAP_CUTS) + 1) * (len(SPEED_CUTS) + 1)
    cell = 2 * x["sdc"].to_numpy(int) + x["done"].to_numpy(int)              # human 0 no, 1 yes; SDC 2 no, 3 yes
    table = np.bincount((seg * n_band + band) * 4 + cell, minlength=n_seg * n_band * 4).reshape(n_seg, n_band * 4)

    def ratio(n: np.ndarray) -> np.ndarray:
        n = n.reshape(-1, n_band, 4).astype(float)
        tot = np.maximum(n.sum(-1), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (n[..., 3] * n[..., 0] / tot).sum(-1) / (n[..., 1] * n[..., 2] / tot).sum(-1)

    draws = np.random.default_rng(seed).multinomial(n_seg, np.full(n_seg, 1.0 / n_seg), size=n_boot) @ table
    boot, whole = ratio(draws), table.sum(axis=0)
    both = (whole.reshape(n_band, 2, 2).sum(-1) > 0).all(-1)
    return {"extra_keys": [], **interval(float(np.log(ratio(whole)[0])), boot),
            "percentile_ci": [round(float(v), 3) for v in np.nanpercentile(boot, [2.5, 97.5])],
            "strata_with_both": int(both.sum()), "segments": n_seg}


def attempts_from(acc: dict) -> dict:
    n = acc["rows"]
    got = pd.concat(acc["credited"], ignore_index=True)
    solved = got[got["outcome"].isin(RESOLVED)].assign(done=lambda z: z["outcome"] == "completed")
    seconds = 0.5 * n
    return {"rows": named(n), "rows_left_out_inside_an_attempt": named(acc["inside"]),
            **{name: odds(acc[f"mh_{name}"], outcome="attempts") for name in (*REACH, "completed")},
            **{f"{name}_and_sdc_distance": odds(acc[f"mh_{name}_db"], ("db",), "attempts") for name in REACH},
            "outcomes": {c: named(by_kind(got["sdc"], got["outcome"] == c)) for c in at.OUTCOMES},
            "share_completed_of_resolved": shares(by_kind(solved["sdc"], solved["done"]), by_kind(solved["sdc"])),
            "completed_of_resolved": pooled_odds(solved),
            "per_1000_s": {name: shares(1000 * acc[f"y_{name}"], seconds, 3) for name in (*REACH, "completed")}}


def junction_sums(acc: dict, h1: pd.DataFrame) -> None:
    """Add H1's sums of the rows outside junctions and of those in one."""
    for j, name in JUNCTIONS:
        acc.setdefault(name, []).append(mh_segments(h1[h1["junction"] == j]))


def matches(d: pd.DataFrame) -> pd.DataFrame:
    """The bool columns MATCH_FLAGS for the rows of d (<name>_<m>): it is a row of H1 within m of the SDC, and its segment
    (matched_segments) or its stratum of H1 (matched_strata) holds such rows of both kinds of follower."""
    x = d.assign(gb=np.digitize(d["lag_gap"], GAP_CUTS), vb=np.digitize(d["v_c"], SPEED_CUTS))
    out = {}
    for m in NEAR_M:
        rows = x[(x["mining"] == "neither") & (x["sdc_dist"] <= m)]
        for name, keys in MATCHED.items():
            kind = rows.groupby(keys)["sdc"]
            out[f"{name}_{m}"] = (kind.transform("max") > kind.transform("min")).reindex(d.index, fill_value=False)
    return pd.DataFrame(out, index=d.index)


def estimator_sums(acc: dict, h1: pd.DataFrame) -> None:
    """Add H1's sums of the rows within each of NEAR_M."""
    for m in NEAR_M:
        acc.setdefault(m, []).append(mh_segments(h1[h1["sdc_dist"] <= m]))


def logit(d: pd.DataFrame) -> dict:
    """s45.fit of the TOTAL model; a fit that diverges (few cut-ins for its columns) is reported, not raised."""
    try:
        r = s45.fit(d, s45.TOTAL)
    except OverflowError:
        r = {"ci": [math.inf]}
    return r if np.isfinite(r.get("ci", 0.0)).all() else {"error": "the fit diverges", "events": int(d["y"].sum()), "rows": len(d)}


def estimators_from(acc: dict, d: pd.DataFrame) -> dict:
    """post_hoc_h1_estimators from the sums of estimator_sums and the thinned rows with the columns of matches()."""
    return {f"within_{m}_m": {"within_segment": odds(acc[m]),
                              **{name: logit(d[d[f"{name}_{m}"]]) for name in MATCHED}} for m in NEAR_M}


def older_sums(acc: dict, d: pd.DataFrame, h1: pd.DataFrame) -> None:
    """Add one part to the sums of the blocks older than D4: the rows d, and H1's rows h1 with the columns of bands()."""
    n60 = d[d["sdc_dist"] <= 60]
    acc["beyond"] = acc.get("beyond", 0) + int(((d["sdc"] == 1) & ~(d["sdc_dist"] <= 60)).sum())
    acc.setdefault("cut", []).append(d.loc[d["y"] == 1, IDENTITY])
    acc.setdefault("grad_thin", []).append(gradient_sums(acc.setdefault("grad", {}), d))
    for name, x in (("all", d), ("near_60", n60), ("neither_mined", d[d["mining"] == "neither"]), ("near_60_neither_mined", h1)):
        acc.setdefault("mh", {}).setdefault(name, []).append(mh_segments(x))
    balance_sums(acc.setdefault("balance", {}), h1)
    for name, keys in EXTRA_STRATA.items():
        acc.setdefault("extra", {}).setdefault(name, []).append(mh_segments(h1, keys))


def older_from(acc: dict, fit_rows: pd.DataFrame, n_boot: int) -> dict:
    return {"sdc_rows_beyond_60_m": acc["beyond"], "identity": identity(pd.concat(acc["cut"], ignore_index=True)),
            "gradient": gradient_from(acc["grad"], pd.concat(acc["grad_thin"], ignore_index=True)), "near": near(fit_rows),
            "within_segment": {k: mh_combine(v, n_boot) for k, v in acc["mh"].items()},
            "post_hoc_h1_extra_strata": extra_strata(acc["extra"]), "post_hoc_h1_balance": balance_from(acc["balance"])}


def main(argv: list[str] | None = None) -> int:
    if other := HANDED_OVER.get(os.environ.get("WOMD_ALLOW_DEVIATION", "").strip()):      # held-out data are read only from a script of the tag
        return _script(other).main([])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--d4-only", action="store_true", help="only the blocks of deviations D4 and V2")
    a = ap.parse_args(argv)
    d4_only = a.d4_only or sample.name() != "dev"
    out_file = sample.output_file("cutin_checks.json")      # refuses before any work if a confirmation result exists
    paths_, filters = s45._paths()
    missing = [str(companion(p, t)) for p in paths_ for t in ("attempts", "records") if not companion(p, t).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} parts of scripts/s25_attempts.py are missing, e.g. {missing[0]}")
    older, thinned = {}, []
    lane_strata, size, records, same, tries, tries_side, junction, near_sdc = {}, {}, {}, {}, {}, {}, {}, {}
    for path, d in zip(paths_, s45.parts(), strict=True):     # part by part (deviation D1: memory)
        fit = d.join(matches(d))
        thinned.append(s45.thin(fit[fit[MATCH_FLAGS].any(axis=1)] if d4_only else fit)[[*NEAR_FIT, *MATCH_FLAGS]])
        h1 = bands(d[(d["sdc_dist"] <= 60) & (d["mining"] == "neither")])                      # the rows of H1
        if not d4_only:
            older_sums(older, d, h1)
        junction_sums(junction, h1)
        estimator_sums(near_sdc, h1)
        raw, att, rec = companions(path, filters)
        lane_strata_sums(lane_strata, h1)
        follower_size_sums(size, h1, rec)
        records_sums(records, h1, raw, att, rec)
        lfl.collect(same, alike(h1, raw, att, rec, lane_changes(path)))
        attempt_sums(tries, h1, raw, att)
        attempt_sums(tries_side, h1, raw, att[ar.side_by_side(att)].reset_index(drop=True))
    fit_rows = pd.concat(thinned, ignore_index=True)
    res = {"note": sample.describe() + "; post hoc checks of s45",
           **({} if d4_only else older_from(older, fit_rows, a.boot)),
           "post_hoc_h1_junction": {name: odds(ps) for name, ps in junction.items()},
           "post_hoc_h1_estimators": estimators_from(near_sdc, fit_rows),
           "post_hoc_h1_lane_strata": {name: odds(ps, LANE_STRATA[name]) for name, ps in lane_strata.items()},
           "post_hoc_h1_follower_size": follower_size_from(size), "post_hoc_h1_records": records_from(records),
           "post_hoc_h1_like_for_like": lfl.result(same, EXTRA_BOOT),
           "post_hoc_h1_attempts": {**attempts_from(tries), "side_by_side": attempts_from(tries_side)}}
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
