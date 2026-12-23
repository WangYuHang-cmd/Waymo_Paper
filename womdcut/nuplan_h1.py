"""H1 between followers that are recorded alike, and its companions, on nuPlan, whose sensor vehicle (the ego) is driven by a
human (prereg/EXTERNAL_PLAN.md, section 3).

The rows, strata, estimators and response measures are those of the WOMD scripts (s43-s46, s48, s50) and of
womdcut.like_for_like, called here unchanged; the ego takes the place of the SDC. What differs, and is written in this module:
  - dataset()     points the sample switch of those scripts (womdcut.sample) and the store and table roots to a store split
                  of another dataset while a `with` block runs;
  - family()      the planned tests on the odds ratio PRIMARY, against 1 (N1) and against WOMD's confirmation part (N2), on each of the
                  two sets of rows of womdcut.like_for_like (all, and outside junctions);
  - reading()     the row of the plan's table of readings that the two decisions select;
  - scramble()    the labels of a dry run that shows nothing about the ego.
Every interval is one over drives: a nuPlan drive holds many consecutive 20 s segments.
Run by scripts/s62_nuplan_h1.py.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from womdcut import paths, sample
from womdcut import record_loss as rl
from womdcut.scenario import split_uid

ALPHA = 0.05
BOOT = 2000
BOUNDS = (0.80, 1.25)          # equivalence bounds of the odds ratio, as H1's
NEAR = 60.0                    # m, the cutter's distance from the reference vehicle, as H1
PRIMARY = ("beside_sdc", "completed", "mantel_haenszel")     # design, outcome and estimator of womdcut.like_for_like
Z95, Z90 = 1.96, 1.645

READINGS = {
    "none_unlike_womd": "N1 equivalent and N2 different: the look and the viewpoint of a sensor vehicle do not go with an excess when a "
                        "professional drives it by hand",
    "none_womd_no_different": "N1 equivalent and N2 not different: no excess ahead of this sensor vehicle, and none shown ahead of the Waymo "
                              "vehicle beyond it",
    "not_specific_to_the_sdc": "N1 different, above 1, and N2 not different: the excess is not specific to the Waymo vehicle",
    "part_with_look_or_viewpoint": "N1 different, above 1, and N2 different, below WOMD: part of the excess goes with look, viewpoint or "
                                   "professional driving",
    "larger_than_womd": "N1 different, above 1, and N2 different, above WOMD: an excess that needs no Waymo vehicle",
    "below_one": "N1 different, below 1: fewer cut-ins ahead of the ego than ahead of the cars beside it",
    "undecided": "N1 inconclusive: these data do not tell"}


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
            "p": two_sided(d / se)}


def two_sided(z: float) -> float:
    return float(2 * norm.sf(abs(z)))


def family(nuplan: dict[str, dict], womd: dict[str, dict]) -> dict:
    """The planned tests for each set of rows (key of both arguments; values log_odds_ratio, se). N1: the odds ratio of nuPlan is 1.
    N2: it is that of WOMD's confirmation part. Two-sided, Holm over all of them at ALPHA. N1 is "equivalent" when it is not
    different and its 90% interval lies strictly inside BOUNDS."""
    out: dict = {}
    for rows, r in nuplan.items():
        ci90 = _exp_ci(r["log_odds_ratio"], r["se"], Z90)
        out[rows] = {"N1": {"what": "odds ratio of nuPlan against 1", **r, "ci90": ci90, "p": two_sided(r["log_odds_ratio"] / r["se"]),
                            "bounds": list(BOUNDS), "inside": BOUNDS[0] < ci90[0] and ci90[1] < BOUNDS[1]},
                     "N2": {"what": "odds ratio of nuPlan over that of WOMD's confirmation part", **ratio(r, womd[rows]), "womd": womd[rows]}}
    tests = [t for x in out.values() for t in x.values()]
    for t, p in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = p
        other = "no difference shown" if "inside" not in t else ("equivalent" if t["inside"] else "inconclusive")
        t["decision"] = "difference" if p < ALPHA else other
    return {rows: {**x, "reading": reading(x)} for rows, x in out.items()}


def reading(tests: dict) -> dict:
    """The row of the plan's table that the decisions on N1 and N2 select."""
    n1, n2, differs = tests["N1"], tests["N2"], tests["N2"]["decision"] == "difference"
    if n1["decision"] == "inconclusive":
        key = "undecided"
    elif n1["decision"] == "equivalent":
        key = "none_unlike_womd" if differs else "none_womd_no_different"
    elif n1["log_odds_ratio"] < 0:
        key = "below_one"
    elif not differs:
        key = "not_specific_to_the_sdc"
    else:
        key = "part_with_look_or_viewpoint" if n2["log_ratio"] < 0 else "larger_than_womd"
    return {"row": key, "text": READINGS[key]}


def scramble(rows: pd.DataFrame, rng: np.random.Generator, eligible: np.ndarray | None = None) -> pd.DataFrame:
    """A dry run that shows nothing about the reference vehicle: its rows are dropped, and in every segment one of the other
    followers, drawn at random among those with an `eligible` row (default: all rows are), takes its place in the column `sdc`
    with these rows; its other rows are dropped too. The odds ratio of such rows is 1 up to chance. It would not be, were the draw
    among the followers eligible in all their rows: a cut-in ends the rows of its cutter, so that followers with a cut-in
    have fewer rows and are more often among those."""
    ok = np.ones(len(rows), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    human = ((rows["sdc"] == 0) & ~rows["cutter_is_sdc"].astype(bool)).to_numpy()
    x, ok = rows[human], ok[human]
    ids = x.loc[ok, ["uid", "follower_id"]].drop_duplicates()
    ids = ids.iloc[rng.permutation(len(ids))].drop_duplicates("uid")
    chosen = pd.MultiIndex.from_frame(x[["uid", "follower_id"]]).isin(pd.MultiIndex.from_frame(ids))
    return x.assign(sdc=chosen.astype(int))[ok | ~chosen]


def h1_rows(d: pd.DataFrame, drop: set[int]) -> pd.DataFrame:
    """The rows of H1 among d: neither participant mined and the cutter within NEAR of the reference vehicle, without the
    segments `drop`."""
    return d[(d["mining"] == "neither") & (d["sdc_dist"] <= NEAR) & ~d["uid"].isin(drop)]


class Part(NamedTuple):
    """One stored part of the opportunity table and what goes with it."""
    h1: pd.DataFrame          # the rows of H1 (h1_rows)
    alike: pd.DataFrame       # the same rows as womdcut.like_for_like takes them (s46.alike)
    raw: pd.DataFrame         # the rows as stored: every follower and target lane (s46.companions)
    attempts: pd.DataFrame    # scripts/s25_attempts.py


def read_parts(s46: ModuleType, drop: set[int], blind: np.random.Generator | None = None) -> Iterator[Part]:
    """The parts of the sample's opportunity table without the segments `drop`. blind: with scrambled labels (relabelled)."""
    paths_, filters = s46.s45._paths()
    for path, d in zip(paths_, s46.s45.parts(), strict=True):
        raw, att, rec = s46.companions(path, filters)
        d = h1_rows(d, drop).reset_index(drop=True)
        x = s46.alike(d, raw, att, rec, s46.lane_changes(path))
        yield Part(*((d, x) if blind is None else relabelled(d, x, blind)), raw, att)


def relabelled(d: pd.DataFrame, x: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows d and x (Part) with scrambled labels: in the place of the reference vehicle another follower, with the rows in which
    it is beside it (scramble)."""
    d = scramble(d, rng, x["group"].to_numpy() == 1)
    x = x.loc[d.index]
    group = np.where(d["sdc"] == 1, 0, x["group"])
    return d, x.assign(sdc=d["sdc"], group=group, cell=group * len(rl.DISTANCES) + x["cell"] % len(rl.DISTANCES))
