"""H1 between followers that are recorded alike, and its companions, on nuPlan, whose sensor vehicle (the ego) is driven by a
human (prereg/EXTERNAL_PLAN.md, section 3).

The rows, strata, estimators and response measures are those of the WOMD scripts (s43-s46, s48, s50) and of
womdcut.like_for_like, called here unchanged; the ego takes the place of the SDC. What differs, and is written in this module:
  - dataset()     points the sample switch of those scripts (womdcut.sample) and the store and table roots to a store split
                  of another dataset while a `with` block runs;
  - first_question()    the planned test N1 of the odds ratio PRIMARY (womdcut.beside) against 1, by the rule of deviation D4, its ratio to
                  WOMD's as an estimate, and the row of the plan's table of readings (READINGS) that belongs to it;
  - second_question()   H2 to H4, Holm over the three, each with its reading (RESPONSE_READINGS); H3 with the ego recorded like the others
                  (womdcut.seen_twice);
  - scramble()    the labels of a dry run that shows nothing about the ego.
A recording car of nuPlan drives for hours, one operator may drive it all day, and the cars of all days pass the same streets: the standard errors of both
questions, of the other versions of the first one and of H5 allow for events that go together within a day of one vehicle (vehicle_days()) and at one stretch
of road (stretches(), two_ways()), those of the other results within a day of one vehicle alone.
Run by scripts/s62_nuplan_h1.py.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student

from womdcut import clogit, paths, sample, store
from womdcut import record_loss as rl
from womdcut.clogit import reach
from womdcut.scenario import ScenarioArrays, split_uid

ALPHA = 0.05
BOOT = 2000
BOUNDS = (0.80, 1.25)          # equivalence bounds of the odds ratio, as H1's
RESPONSE_BOUND = 0.10          # m/s2 (H2, H3) and s (H4) to either side of 0, as in WOMD's plan
WOMD_SIGN = {"H2": -1, "H3": -1, "H4": 1}
NEAR = 60.0                    # m, the cutter's distance from the reference vehicle, as H1
PRIMARY = "along_the_road, lanes by place and other days"                            # of womdcut.beside.ESTIMATORS; WOMD's counterpart is like_for_like.by_place
WITHOUT_DAYS = "along_the_road, lanes by place"                                      # the same without the cut-ins of other days, which is what PRIMARY is on WOMD
CELL_M = 250.0                 # m, the side of a cell of stretch()
ZONE = {"las_vegas": "America/Los_Angeles", "boston": "America/New_York", "pittsburgh": "America/New_York", "singapore": "Asia/Singapore"}

# The texts are those of the tables in prereg/EXTERNAL_PLAN.md, section 3 (tests/test_nuplan_h1.py compares them).
READINGS = {
    "also_by_hand": "an excess also appears ahead of a sensor vehicle that a professional drives by hand, beyond what the place of its lane on the road "
                    "and the cut-ins there on other days explain, so it needs neither the Waymo vehicle nor an automated driver. The look, what is left "
                    "of the viewpoint or of a liking for the lanes that it uses, the way professionals drive or the labels can produce it. The excess on "
                    "WOMD no longer counts as evidence about the Waymo vehicle in particular, in the abstract too",
    "below_one": "fewer cut-ins ahead of the ego than ahead of human drivers beside it in like lanes. Being a sensor vehicle is not enough to draw cut-ins; "
                 "an effect of the look or the viewpoint that the way the operators drive outweighs is not excluded",
    "none_of_relevant_size": "no excess of a relevant size ahead of this vehicle. Its look, the viewpoint and professional driving together do not produce "
                             "one here, though the last may cancel the others. Whether the Waymo vehicle has more is told only by the ratio to WOMD and its "
                             "interval",
    "none_shown_womds_left_out": "no excess shown. The 95% interval leaves out one as large as the estimate from WOMD, taken as exact; whether the two samples "
                                 "differ is told only by their ratio and its interval. This neither supports nor refutes that any sensor vehicle draws such an "
                                 "excess",
    "undecided": "undecided. The 95% interval holds both no excess and one as large as the estimate from WOMD",
    "lane_or_vehicle": "undecided. The odds are higher ahead of the ego than beside it in lanes of the same place on the road, but this is not shown once the "
                       "cut-ins into its lane on other days are held constant. These data do not tell whether drivers like its lanes or the ego draws them "
                       "there, and N1 is not read as the absence of an excess",
    "no_estimate": "undecided. The fit gave no estimate"}
SMALL = "The difference is smaller than the smallest one that the plan of WOMD calls relevant"
RESPONSE_READINGS = {
    "also_by_hand": "a recording vehicle that a professional drives by hand shows it too, so it needs neither the Waymo vehicle nor an automated driver. The "
                    "abstract and the conclusion no longer give it as something particular to the Waymo vehicle",
    "other_sign": "the recording vehicle differs from the others in the other direction. Being a recording vehicle with a professional driver does not "
                  "produce the difference found on WOMD here",
    "none_of_relevant_size": "no difference of a relevant size, and the 95% interval leaves out the estimate from WOMD, taken as exact. Being a recording "
                             "vehicle with a professional driver does not produce the difference found on WOMD here",
    "womds_not_left_out": "no difference as large as the bound. The 95% interval also holds the estimate from WOMD, so these data do not tell whether being a "
                          "recording vehicle with a professional driver produces the difference found there",
    "undecided": "undecided; no statement"}
OWN_TRACK = "By the ego's own exact track the outcome is another one, so here the noise of detected tracks is as large as the effect in question"


@contextlib.contextmanager
def dataset(split: str, store_root: Path, derived_root: Path, also: dict[tuple[ModuleType, str], object] | None = None) -> Iterator[None]:
    """Inside the block the analysis scripts read the store split `split` under store_root and its derived tables under
    derived_root (womdcut.events.default_root). Every row belongs to the sample, and check_split refuses other splits.
    also: further attributes {(module, name): value} that hold inside the block only."""

    def check_split(uids: np.ndarray) -> None:
        bad = {split_uid(int(u))[0] for u in np.unique(np.asarray(uids, dtype=np.int64))} - {split}
        if bad:
            raise ValueError(f"rows of {sorted(bad)} in the analysis of {split!r}")

    new = {(sample, "name"): lambda: split, (sample, "split"): lambda: split,
           (sample, "keep"): lambda dev: np.ones(np.asarray(dev).shape, dtype=bool), (sample, "check_split"): check_split,
           (paths, "STORE"): Path(store_root), (paths, "FAST_DERIVED"): Path(derived_root), **(also or {})}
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
    d, (se, df) = a["log_odds_ratio"] - b["log_odds_ratio"], apart(a, b)
    return {"log_ratio": d, "se": se, "ratio": round(math.exp(d), 4), "ci95": _exp_ci(d, se, reach(0.95, df)), "ci90": _exp_ci(d, se, reach(0.90, df)),
            "p": two_sided(d / se, df)}


def apart(a: dict, b: dict) -> tuple[float, float | None]:
    """The standard error of the difference of two independent estimates (se each, and `df` where the t distribution goes with it), and its degrees of
    freedom by Welch and Satterthwaite: None, the normal distribution, where neither has any."""
    se, rest = math.hypot(a["se"], b["se"]), sum(v["se"] ** 4 / v["df"] for v in (a, b) if v.get("df"))
    return se, se ** 4 / rest if rest else None


def two_sided(z: float, df: float | None = None) -> float:
    """The two-sided p of an estimate z standard errors from the value tested, by the t distribution with df degrees of freedom; None: by the normal one."""
    return float(2 * (norm.sf(abs(z)) if df is None else student.sf(abs(z), df)))


def first_question(nuplan: dict, womd: dict, both: dict | None = None, without: dict | None = None) -> dict:
    """N1: is the odds ratio of nuPlan 1 (log_odds_ratio, se, df)? Two-sided at ALPHA, one test, as deviation D4 has it for WOMD. "difference" if
    p < ALPHA, "equivalent" if not and the 90% interval lies strictly inside BOUNDS, "inconclusive" otherwise. Beside it the ratio to WOMD's
    confirmation part `womd`, and to `both` samples of WOMD together, as estimates; and the reading, on which the estimate WITHOUT_DAYS has a say."""
    if nuplan["log_odds_ratio"] is None:
        return {"N1": {**nuplan, "decision": "no estimate"}, "over_womd": None, "over_both_womd_samples": None, "reading": {"row": "no_estimate", "text": READINGS["no_estimate"]}}
    b, se, df = nuplan["log_odds_ratio"], nuplan["se"], nuplan.get("df")
    ci90 = _exp_ci(b, se, reach(0.90, df))
    n1 = {"what": "odds ratio of nuPlan against 1", **nuplan, "ci90": ci90, "p": two_sided(b / se, df), "bounds": list(BOUNDS),
          "inside": BOUNDS[0] < ci90[0] and ci90[1] < BOUNDS[1]}
    n1["decision"] = "difference" if n1["p"] < ALPHA else ("equivalent" if n1["inside"] else "inconclusive")
    return {"N1": n1, "over_womd": {**ratio(nuplan, womd), "womd": womd}, "over_both_womd_samples": both and {**ratio(nuplan, both), "womd": both},
            "reading": reading(n1, womd, without)}


def reading(n1: dict, womd: dict, without: dict | None = None) -> dict:
    """The row of the plan's first table that belongs to N1. An effect of the ego on the followers in its own lane is a part of the cut-ins of other days
    and is taken for a liking of that lane: if the estimate `without` these is a difference above 1 and N1 is none, N1 shows no absence of an excess."""
    b = n1["log_odds_ratio"]
    above = [r["log_odds_ratio"] > 0 and two_sided(r["log_odds_ratio"] / r["se"], r.get("df")) < ALPHA for r in (n1, without) if r and r["log_odds_ratio"] is not None]
    if above == [False, True]:
        return {"row": "lane_or_vehicle", "text": READINGS["lane_or_vehicle"]}
    if n1["decision"] == "difference":
        key = "also_by_hand" if b > 0 else "below_one"
    elif n1["decision"] == "equivalent":
        key = "none_of_relevant_size"
    else:
        key = "none_shown_womds_left_out" if b + reach(0.95, n1.get("df")) * n1["se"] < womd["log_odds_ratio"] else "undecided"
    return {"row": key, "text": READINGS[key], **({"adds": SMALL} if n1["decision"] == "difference" and n1["inside"] else {})}


def second_question(r: dict[str, dict], womd: dict[str, dict], alike: dict | None = None) -> dict:
    """H2 to H4 (estimate, se, df): two-sided, Holm over the three at ALPHA; "equivalent" if not different and the 90% interval lies strictly
    inside -RESPONSE_BOUND to RESPONSE_BOUND; with the row of the plan's second table for each, for which WOMD's estimates `womd` are needed.
    alike: H3 with the ego's values as they would have come out, had it been detected like the other followers (womdcut.seen_twice). It then
    decides on H3; H3 of r, by the ego's own track, is put beside it, and OWN_TRACK is added to the reading if that leads to another row."""
    out = decisions({**r, "H3": alike} if alike else r, womd)
    if alike:
        own = decisions(r, womd)["H3"]
        out["H3"]["by_its_own_track"] = {k: own[k] for k in ("estimate", "se", "df", "ci90", "p_holm", "decision", "row") if k in own}
        if own["row"] != out["H3"]["row"]:
            out["H3"]["adds"] = OWN_TRACK
    return out


def decisions(r: dict[str, dict], womd: dict[str, dict]) -> dict:
    """The decision and the reading of each of H2 to H4 (second_question)."""
    p = holm([two_sided(r[h]["estimate"] / r[h]["se"], r[h].get("df")) for h in WOMD_SIGN])
    out = {}
    for (h, sign), adjusted in zip(WOMD_SIGN.items(), p, strict=True):
        b, se, df = r[h]["estimate"], r[h]["se"], r[h].get("df")
        ci90 = [round(b + s * reach(0.90, df) * se, 4) for s in (-1, 1)]
        inside = -RESPONSE_BOUND < ci90[0] and ci90[1] < RESPONSE_BOUND
        decision = "difference" if adjusted < ALPHA else ("equivalent" if inside else "inconclusive")
        row = {"difference": "also_by_hand" if b * sign > 0 else "other_sign", "equivalent": "none_of_relevant_size", "inconclusive": "undecided"}[decision]
        if decision == "equivalent" and abs(b - womd[h]["estimate"]) <= reach(0.95, df) * se:
            row = "womds_not_left_out"
        out[h] = {"estimate": b, "se": se, **({"df": df} if df else {}), "ci90": ci90, "p_holm": adjusted, "decision": decision, "row": row, "text": RESPONSE_READINGS[row]}
    return out


def mean_of(a: dict, b: dict) -> dict:
    """The mean of two independent log odds ratios, each weighted by its precision."""
    w = np.array([1 / a["se"] ** 2, 1 / b["se"] ** 2])
    log, se = float(w @ [a["log_odds_ratio"], b["log_odds_ratio"]] / w.sum()), float(1 / math.sqrt(w.sum()))
    return {"log_odds_ratio": log, "se": se, "odds_ratio": round(math.exp(log), 4), "ci95": _exp_ci(log, se, reach(0.95))}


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
    records: pd.DataFrame     # scripts/s25_attempts.py


def read_parts(s46: ModuleType, drop: set[int], blind: np.random.Generator | None = None) -> Iterator[Part]:
    """The parts of the sample's opportunity table without the segments `drop`. blind: with scrambled labels (relabelled)."""
    paths_, filters = s46.s45._paths()
    for path, d in zip(paths_, s46.s45.parts(), strict=True):
        raw, att, rec = s46.companions(path, filters)
        d = h1_rows(d, drop).reset_index(drop=True)
        x = s46.alike(d, raw, att, rec, s46.lane_changes(path))
        yield Part(*((d, x) if blind is None else relabelled(d, x, blind)), raw, att, rec)


def relabelled(d: pd.DataFrame, x: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows d and x (Part) with scrambled labels: in the place of the reference vehicle another follower, with the rows in which
    it is beside it (scramble)."""
    d = scramble(d, rng, x["group"].to_numpy() == 1)
    x = x.loc[d.index]
    group = np.where(d["sdc"] == 1, 0, x["group"])
    return d, x.assign(sdc=d["sdc"], group=group, cell=group * len(rl.DISTANCES) + x["cell"] % len(rl.DISTANCES))


# ---- days and stretches of road ------------------------------------------------------------------------------

def dates(links: pd.DataFrame) -> pd.Series:
    """The date in its city on which each segment of the link table (columns city, start_us) begins, with the index of `links`. The names of the logs
    follow another clock in part."""
    if unknown := set(links["city"]) - set(ZONE):
        raise ValueError(f"no time zone for {sorted(unknown)}")
    return pd.concat([pd.to_datetime(g["start_us"], unit="us", utc=True).dt.tz_convert(ZONE[c]).dt.strftime("%Y-%m-%d") for c, g in links.groupby("city")]).reindex(links.index)


def vehicle_days(links: pd.DataFrame) -> pd.Series:
    """uid -> the vehicle and the date of each segment of the link table: one operator may drive all drives of a vehicle on a day."""
    return (links["vehicle"].astype(str) + " " + dates(links)).set_axis(links["uid"])


def stretch(s: ScenarioArrays) -> tuple[int, int, int]:
    """The stretch of road of a segment: the cell of CELL_M x CELL_M and the quarter of the compass towards which the ego drives, at the middle step."""
    ego, middle = s.sdc_track_index, s.n_steps // 2
    x, y = s.global_xy(ego)[middle]
    return int(x // CELL_M), int(y // CELL_M), int(np.rint(s.heading[ego, middle] / (np.pi / 2))) % 4


def stretches(split: str, root: Path) -> pd.Series:
    """uid -> the number of the stretch() of every segment of the store under `root`. nuPlan's coordinates are those of the city, so that the segments
    of all drives along one stretch have the same number."""
    found = {int(s.uid): stretch(s) for part in store.list_parts(split, root) for s in store.read_part(split, part, root, with_map=False)}
    return pd.Series(pd.factorize(pd.Series(list(found.values()), dtype=object))[0], index=pd.Index(list(found), dtype=np.int64))


def least_squares(x: np.ndarray, y: np.ndarray, unit: np.ndarray, column: int) -> dict:
    """The least-squares coefficient of a column of x [rows, columns] with its standard error by the jackknife about the estimate, every unit [rows] left
    out in turn: estimate, se, and the number of `units` that tell of any coefficient."""
    b, used = np.linalg.lstsq(x, y, rcond=None)[0], (x != 0).any(0)
    z, rest = x[:, used], y - x @ b
    step, units = clogit.moves(z * rest[:, None], z[:, :, None] * z[:, None, :], unit)
    return {"estimate": float(b[column]), "se": math.sqrt((len(step) - 1) / len(step) * np.square(step[:, used[:column].sum()]).sum()), "units": units}


def two_ways(estimates: Callable[[pd.Series], dict], day: pd.Series, road: pd.Series) -> dict:
    """estimates(uid -> cluster) -> {name: {estimate, se, units, ...}} with standard errors for events that go together within a unit of `day` and within a
    stretch of road, as womdcut.clogit.two_ways: the squares over days plus those over stretches less those over the pairs, never less than over days or
    over stretches. `df` as there, from the number of `units` behind each estimate."""
    road = road.reindex(day.index)
    pair = pd.Series(pd.factorize(pd.MultiIndex.from_arrays([day.to_numpy(), road.to_numpy()]))[0], index=day.index)
    one, two, both = (estimates(c) for c in (day, road, pair))
    return {k: {**r, "se": math.sqrt(max(r["se"] ** 2 + two[k]["se"] ** 2 - both[k]["se"] ** 2, r["se"] ** 2, two[k]["se"] ** 2)), "se_over_days": r["se"],
                "df": max(min(r["units"], two[k]["units"]) - 1, 1)} for k, r in one.items()}
