"""H1 and its companions on nuPlan, whose sensor vehicle (the ego) is driven by a human (prereg/EXTERNAL_PLAN.md, section 3).

The rows, strata, estimators and response measures are those of the frozen WOMD scripts (s43-s46, s48, s50), called here
unchanged; the ego takes the place of the SDC. What differs, and is written in this module:
  - dataset()     points the sample switch of those scripts (womdcut.sample) and the store and table roots to a store split
                  of another dataset while a `with` block runs;
  - clusters      every interval is clustered by drive: a nuPlan drive holds many consecutive 20 s segments;
  - family()      the two planned tests on H1's odds ratio, against 1 (N1) and against WOMD's confirmation part (N2);
  - reading()     the row of the plan's table of readings that the two decisions select.
Run by scripts/s62_nuplan_h1.py.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from scipy.stats import norm

from womdcut import paths, sample
from womdcut.scenario import split_uid

ALPHA = 0.05
BOOT = 2000
BOUNDS = (0.80, 1.25)          # equivalence bounds of the odds ratio, as H1's
NEAR = 60.0                    # m, the cutter's distance from the reference vehicle, as H1
NEAR_SENSITIVITY = 30.0        # m
GAP_NAMES = ("0-5 m", "5-10 m", "10-20 m", "20-40 m", ">40 m")      # lag-gap bands of H1's strata
Z95, Z90 = 1.96, 1.645

READINGS = {
    "not_with_look_or_viewpoint": "N1 equivalent and N2 different: the look and the viewpoint of a sensor vehicle do not go with "
                                  "the excess when a professional drives it by hand",
    "not_specific_to_the_sdc": "N1 different, above 1, and N2 not different: the excess is not specific to the Waymo vehicle",
    "part_with_look_or_viewpoint": "N1 different, above 1, and N2 different: part of the excess goes with look, viewpoint or "
                                   "professional driving",
    "inconclusive_or_opposite": "any other outcome: inconclusive, or an odds ratio below 1"}


@contextlib.contextmanager
def dataset(split: str, store_root: Path, derived_root: Path) -> Iterator[None]:
    """Inside the block the analysis scripts read the store split `split` under store_root and its derived tables under
    derived_root (womdcut.events.default_root). Every row belongs to the sample, and check_split refuses other splits."""

    def check_split(uids: np.ndarray) -> None:
        bad = {split_uid(int(u))[0] for u in np.unique(np.asarray(uids, dtype=np.int64))} - {split}
        if bad:
            raise ValueError(f"rows of {sorted(bad)} in the analysis of {split!r}")

    new = {(sample, "name"): lambda: split, (sample, "split"): lambda: split,
           (sample, "keep"): lambda dev: np.ones(np.asarray(dev).shape, dtype=bool), (sample, "check_split"): check_split,
           (paths, "STORE"): Path(store_root), (paths, "FAST_DERIVED"): Path(derived_root)}
    old = {key: getattr(*key) for key in new}
    try:
        for (mod, attr), value in new.items():
            setattr(mod, attr, value)
        yield
    finally:
        for (mod, attr), value in old.items():
            setattr(mod, attr, value)


def segment_sums(s46: ModuleType, rows: pd.DataFrame, keys: tuple[str, ...] = ()) -> dict:
    """s46.mh_segments with the segments' uids, in the order of its sums (first appearance in `rows`)."""
    return {**s46.mh_segments(rows, keys), "uids": pd.unique(rows["uid"]).astype(np.int64)}


def odds_ratio(s46: ModuleType, parts: list[dict], cluster_of_uid: pd.Series, n_boot: int = BOOT) -> dict:
    """Mantel-Haenszel odds ratio from the sums of segment_sums over all parts; its standard error (log scale) from a bootstrap
    that draws clusters of segments. With one cluster per segment this is H1 of s50 draw for draw."""
    uids = np.concatenate([p["uids"] for p in parts]) if parts else np.zeros(0, np.int64)
    if np.unique(uids).size != uids.size:
        raise ValueError("a segment is spread over two parts")
    counts = {k: sum(p[k] for p in parts) for k in ("strata_with_both", "segments_with_both", "e1_both", "e0_both")}
    n = {"n_ref": int(counts["e1_both"]), "n_human": int(counts["e0_both"]), "strata": int(counts["strata_with_both"]),
         "segments": int(counts["segments_with_both"])}
    cluster = cluster_of_uid.reindex(uids)
    if cluster.isna().any():
        raise ValueError("a segment of the rows has no cluster")
    code = pd.factorize(cluster.to_numpy())[0]
    n["clusters"] = int(code.max()) + 1 if code.size else 0
    num = np.concatenate([p["num"] for p in parts]) if parts else np.zeros(0)
    den = np.concatenate([p["den"] for p in parts]) if parts else np.zeros(0)
    if not (num.sum() > 0 and den.sum() > 0):
        return {**n, "log_odds_ratio": None, "se": None, "odds_ratio": None}
    joined = {**counts, "num": np.bincount(code, weights=num, minlength=n["clusters"]),
              "den": np.bincount(code, weights=den, minlength=n["clusters"])}
    draws: list[float] = []
    with np.errstate(invalid="ignore", divide="ignore"):
        r = s46.mh_combine([joined], n_boot, draws_out=draws)
        lb = np.log(np.asarray(draws))
    ok = np.isfinite(lb)
    est, se = r["log_odds_ratio"], float(np.std(lb[ok], ddof=1))
    return {**n, "log_odds_ratio": est, "se": se, "odds_ratio": round(math.exp(est), 4), "ci95": _exp_ci(est, se, Z95),
            "ci90": _exp_ci(est, se, Z90), "percentile_ci": r["ci"], "draws_not_finite": int((~ok).sum())}


def _exp_ci(b: float, se: float, z: float) -> list[float]:
    return [round(math.exp(b - z * se), 4), round(math.exp(b + z * se), 4)]


def holm(p: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given."""
    order, out, running = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def ratio(a: dict, b: dict) -> dict:
    """The odds ratio of `a` over that of `b` (log_odds_ratio, se each; independent samples) with 95% and 90% intervals and the
    two-sided p of equality."""
    d, se = a["log_odds_ratio"] - b["log_odds_ratio"], math.hypot(a["se"], b["se"])
    return {"log_ratio": d, "se": se, "ratio": round(math.exp(d), 4), "ci95": _exp_ci(d, se, Z95), "ci90": _exp_ci(d, se, Z90),
            "p": float(2 * norm.sf(abs(d / se)))}


def family(nuplan: dict, womd: dict) -> dict:
    """N1: the odds ratio of nuPlan is 1. N2: it is that of WOMD's confirmation part. Two-sided, Holm over the two at ALPHA.
    N1 is "equivalent" when it is not different and its 90% interval lies strictly inside BOUNDS."""
    p1 = float(2 * norm.sf(abs(nuplan["log_odds_ratio"] / nuplan["se"])))
    n2 = ratio(nuplan, womd)
    h1, h2 = holm([p1, n2["p"]])
    inside = BOUNDS[0] < math.exp(nuplan["log_odds_ratio"] - Z90 * nuplan["se"]) and \
        math.exp(nuplan["log_odds_ratio"] + Z90 * nuplan["se"]) < BOUNDS[1]
    out = {"N1": {"what": "odds ratio of nuPlan against 1", **nuplan, "p": p1, "p_holm": h1, "bounds": list(BOUNDS),
                  "decision": "difference" if h1 < ALPHA else ("equivalent" if inside else "inconclusive")},
           "N2": {"what": "odds ratio of nuPlan over that of WOMD's confirmation part", **n2, "womd": womd, "p_holm": h2,
                  "decision": "difference" if h2 < ALPHA else "no difference shown"}}
    out["reading"] = reading(out)
    return out


def reading(fam: dict) -> dict:
    """The row of the plan's table that the decisions on N1 and N2 select."""
    n1, n2, above = fam["N1"]["decision"], fam["N2"]["decision"], fam["N1"]["log_odds_ratio"] > 0
    if n1 == "equivalent" and n2 == "difference":
        key = "not_with_look_or_viewpoint"
    elif n1 == "difference" and above:
        key = "part_with_look_or_viewpoint" if n2 == "difference" else "not_specific_to_the_sdc"
    else:
        key = "inconclusive_or_opposite"
    return {"row": key, "text": READINGS[key]}


def standardised_ratio(nuplan: dict[str, dict], womd: dict[str, dict]) -> dict:
    """nuPlan's odds ratio over WOMD's with the lag-gap mix of WOMD: the log ratios within lag-gap bands, averaged with WOMD's share
    of the cut-ins ahead of the SDC in each band. Both arguments: band -> log_odds_ratio, se, n_ref. Bands without an estimate in either
    dataset are left out and named."""
    use = [b for b in womd if womd[b].get("se") and nuplan.get(b, {}).get("se")]
    left_out = [b for b in womd if b not in use]
    if not use:
        return {"bands": [], "left_out": left_out}
    w = np.array([womd[b]["n_ref"] for b in use], float)
    w /= w.sum()
    d = np.array([nuplan[b]["log_odds_ratio"] - womd[b]["log_odds_ratio"] for b in use])
    v = np.array([nuplan[b]["se"] ** 2 + womd[b]["se"] ** 2 for b in use])
    est, se = float(w @ d), float(math.sqrt((w ** 2) @ v))
    return {"bands": use, "left_out": left_out, "weights": [round(float(x), 4) for x in w], "log_ratio": est, "se": se,
            "ratio": round(math.exp(est), 4), "ci95": _exp_ci(est, se, Z95), "p": float(2 * norm.sf(abs(est / se)))}


def scramble(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """A dry run that shows nothing about the reference vehicle: its rows are dropped, and in every segment one of the other
    followers, drawn at random, takes its place in the column `sdc`. The odds ratio of such rows is 1 up to chance."""
    x = rows[(rows["sdc"] == 0) & ~rows["cutter_is_sdc"].astype(bool)].copy()
    ids = x[["uid", "follower_id"]].drop_duplicates()
    ids = ids.iloc[rng.permutation(len(ids))].drop_duplicates("uid")
    chosen = pd.MultiIndex.from_frame(ids)
    x["sdc"] = pd.MultiIndex.from_frame(x[["uid", "follower_id"]]).isin(chosen).astype(int)
    return x


def h1_rows(parts: Iterable[pd.DataFrame], drop: set[int]) -> Iterator[pd.DataFrame]:
    """The rows of H1 part by part: neither participant mined and the cutter within NEAR of the reference vehicle, without the
    segments `drop`."""
    for d in parts:
        yield d[(d["mining"] == "neither") & (d["sdc_dist"] <= NEAR) & ~d["uid"].isin(drop)]
