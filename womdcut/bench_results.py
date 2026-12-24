"""The results of the measurement bench, from the tables of scripts/s63_tgsim_bench.py (prereg/EXTERNAL_PLAN.md, 4).

Odds ratios: the odds of an event ahead of the reference against ahead of human followers, or ahead of two kinds of
human followers, with the functions of deviation D4 (womdcut/like_for_like.py, record_loss.py, clogit.py). One draw of
a scene is what a segment is there.
  designs   registered      all rows of H1, every cut-in counts once: H1 as registered
            beside_sdc      the human followers beside the reference in another lane: the main comparison. This one,
                            all_followers, same_cutter and beside_not_from_the_sdcs_lane are DESIGNS of like_for_like
            lane_control    like_for_like.lane_control: of the human followers ahead of the reference those in its lane
                            against those in other lanes
            behind, ahead   the human followers more than 15 m behind the reference, or ahead of it, against those
                            beside it, i.e. what the place of a follower does by itself
  outcomes  completed, attempts: with the weights for lost records; completed_unweighted, attempts_unweighted: each
            event counted once
  estimators   conditional logistic regression within the instant with H1's bands as covariates, over the near rows.
            `registered`, and beside_sdc_mantel_haenszel as a companion: Mantel-Haenszel within segment x bands
The weights come from the records of the setting itself, of all its scenes and draws (lane_control: of its own rows).
The weight of a scene (womdcut/window_design.py) multiplies its log likelihood, its Mantel-Haenszel sums and its
records; the draws of the random parts are further strata.

B = OR(setting, design, outcome) / OR(complete, design, the outcome without weights): by what factor the odds ratio is
off, after the weights if the outcome has them. For `complete` itself: what the weights change where only the edge of
the film ends a record.
planted_kept (`registered` and `beside_sdc`): a lane change or attempt that is not ahead of the reference in `complete`
counts 1 / PLANTED in every setting, which multiplies the true odds ratio by PLANTED; [ln OR(planted) - ln OR] in the
setting / the same in `complete` without weights. It tells whether events are credited to the right follower, not how
small an effect these data could show.
events: number for the two kinds of follower in the strata used, a mean over the draws.

Uncertainty: an estimate is an array, its value and then its influences, i.e. what each block of scenes adds to it to
first order (clogit.fit; of a ratio of sums the block's share in the one minus its share in the other). Those of a
difference of estimates are the differences of theirs. SE^2 = sum of the squared influences x m / (m - 1) over the m
blocks that have one. For what the statements are about (the odds ratios REFITTED, their B, and `responses`) SE comes
from refits: the estimate again without each of the m blocks that change it, SE^2 = (m - 1) / m x the sum of the squared
deviations from their mean, and no interval if it does not exist without one of them. With few blocks the first order
alone gives less, on the development site up to 10% less for the B of the statements and 20% for H2 and H3. ci95 is
estimate +- t SE, t with m - 1 degrees of freedom, on the logarithm for odds ratios and B; where a few of the m blocks
carry most of the variance it is still somewhat too narrow.
Blocks: (site, run, L seconds of the window's start) for each L in BLOCKS_S; the L with the widest interval is taken and
named. The sites are taken as they are: no interval covers other roads. The curves behind the weights are taken as given.

statements: does the viewpoint alone produce what WOMD's confirmation part shows? Evaluated literally from ci95, for the
settings STATED; the first decides, the second is a harsher case shown beside it. "not_by_the_viewpoint_alone" is true if
  registered   the estimate of H1 as registered, among the followers that drive with the SDC outside junctions (TGSIM has
               no others), over B of REGISTERED has its lower limit above 1; the two are independent
  main         the upper limit of B of MAIN lies below the odds ratio of the main comparison; that odds ratio over B, with
               its interval, is shown beside it
  H2, H3       the difference "SDC - human" that measurement creates (responses, `own`) has an interval that ends before the
               estimate, seen from 0 (the setting `womd` only)
False means: not shown.
counts: rows and events by kind of follower, a mean over the draws, every window once. records: record_loss.summary by
setting, every row with the weight of its scene; by_place: like_for_like.by_place, the units being the blocks of the
longest L, rows and events summed over the draws; both beside those of WOMD's development subset.
responses: error of the followers' measures, from the track in `womd` minus from the clean one, at the clean times
(seen) and at the view's own times of the lane change (own). human: mean at the distances of WOMD's human followers.
reference: its own track is exact, so only the times can be wrong. difference = reference - human: the difference
"SDC - human" that measurement alone creates, beside the one that WOMD's confirmation part shows (H2, H3).
coverage: how far ahead of and behind the reference TGSIM shows vehicles at every step (tgsim.cover); the odds ratios
again for the windows covered to COVERED_M both ways, or to the largest distance that at least half of them reach.
random_windows: odds ratios from the random windows alone, each with weight 1, beside those of the weighted design.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import t as student

from womdcut import clogit, vantage
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

PLANTED = 1.67
STATED = ("womd", "published")            # the first decides
REGISTERED = ("registered", "completed_unweighted")
MAIN = ("beside_sdc", "completed")
COMPANIONS = (("beside_sdc", "attempts"), ("all_followers", "completed"))
POOLED = ("registered", "beside_sdc_mantel_haenszel")
ROUNDING = 1e-12
UNWEIGHTED = {"completed": "completed_unweighted", "attempts": "attempts_unweighted"}
REFITTED = (REGISTERED, MAIN, (MAIN[0], UNWEIGHTED[MAIN[1]]))      # B of the first two needs all three
COUNTED = ("rows", "near_rows", "cut_ins", "attempts")
BLOCKS_S = (60, 120, 180)                 # multiples of the first
COVERED_M = 100.0
DISTANCES = (15.0, 30.0, 45.0, 60.0)      # m, bands of the followers' distance in `responses`, as in the calibration
HYPOTHESES = {"response": "H2", "f_min_after": "H3"}
BANDS = lfl.BANDS

Rows = Callable[[str], Iterable[pd.DataFrame]]      # setting -> its rows (table `rows`) part by part, scenes whole
Key = tuple[str, str, str]                          # setting, design, outcome


def truth(key: Key) -> Key:
    """The odds ratio that `key` is compared with."""
    return "complete", key[1], UNWEIGHTED.get(key[2], key[2])


# ---- the rows of one setting ------------------------------------------------------------------------

def collect(acc: dict, x: pd.DataFrame, weight: np.ndarray) -> None:
    """record_loss.collect with every row counted `weight` times."""
    x = x.assign(w=weight, after=x["left"] - x["touch"])
    for what, q, by, left, n in (("ends", x, "cell", "left", rl.CELLS),
                                 ("after", rl.on_the_line(x), "group", "after", len(rl.GROUPS))):
        total = acc.setdefault(what, np.zeros((n, 2, rl.N + 1)))
        for c, g in q.groupby(by):
            total[int(c)] += rl.counts(*(g[k].to_numpy() for k in (left, "lost", "w")))


def gather(parts: Iterable[pd.DataFrame], scenes: pd.DataFrame, sets: dict[str, np.ndarray]) -> dict:
    """What the estimates of one setting need of its rows; scene: position in `scenes`; sets: name -> weights of the
    scenes.
      records, lane_records   name of the set -> collect(), of all rows and of those of lane_control
      counts       [COUNTED, kinds of follower, scenes]
      registered   like_for_like.table() of all rows by segment and band, unit: the scene; `planted`: d with the effect
      rows         the near rows of the instants with an event, and those of the strata that
                   beside_sdc_mantel_haenszel uses"""
    known, counts = pd.Index(scenes["uid"]), np.zeros((len(COUNTED), len(rl.GROUPS), len(scenes)))
    records, lane_records = ({name: {} for name in sets} for _ in range(2))
    registered, kept, strata = [], [], 0
    for x in parts:
        scene = known.get_indexer(x["uid"])
        if (scene < 0).any():
            raise ValueError("rows of a scene that is not listed")
        x = x.assign(scene=scene, segment=scene * 10 + x["draw"], band=x["gb"] * lfl.SPEEDS + x["vb"], junction=0)
        control = lfl.lane_control(x)
        for name, w in sets.items():
            collect(records[name], x, w[scene])
            collect(lane_records[name], control, w[control["scene"]])
        near, sdc, done, ahead = (x[c].to_numpy(bool) for c in ("near", "sdc", "y", "cut_in_ahead"))
        tried, segment, band = np.isfinite(x["touch"].to_numpy()), x["segment"].to_numpy(), x["band"].to_numpy(np.int64)
        for n, what in zip(counts, (np.ones(len(x)), near, done, tried), strict=True):
            np.add.at(n, (x["group"].to_numpy(), scene), what)
        t, planted = (lfl.table(segment, band + BANDS * sdc, sdc, done, each, scene)
                      for each in (np.ones(len(x)), np.where(ahead, 1.0, 1.0 / PLANTED)))
        registered.append({**t, "stratum": t["stratum"] + strata, "planted": planted["d"]})
        strata += int(t["stratum"].max(initial=-1)) + 1                  # table() numbers them from 0
        now, stratum = lfl.instants(x), segment * BANDS + band
        event, beside = near & (done | tried), np.flatnonzero(near & lfl.followers(x, "beside_sdc"))
        keep = near & np.isin(now, now[event])
        keep[beside[lfl.useful(stratum[beside], sdc[beside], event[beside])]] = True
        kept.append(x[keep].drop(columns=["uid", "setting", "gb", "vb", "reach"]))
    rows = pd.concat(kept, ignore_index=True)
    return {"records": records, "lane_records": lane_records, "counts": counts,
            "registered": {k: np.concatenate([t[k] for t in registered]) for k in registered[0]},
            "rows": rows.assign(cutter=rows.groupby(["segment", "cutter_id"]).ngroup())}


def outcomes(x: pd.DataFrame, acc: dict) -> dict[str, tuple[np.ndarray, ...]]:
    """outcome -> (rows at risk, events, how many a recorded one stands for, whether it is ahead of the reference in
    `complete`); acc: collect() of the records behind the weights."""
    one = np.ones(len(x))
    try:
        cut_in, attempt = rl.weights(x, *rl.curves(acc))
    except ValueError:                           # too few records for the weight of an event: no weighted results
        cut_in = attempt = np.full(len(x), np.nan)
    every, free = np.ones(len(x), dtype=bool), ~x["inside"].to_numpy()
    done, tried = x["y"].to_numpy(), np.isfinite(x["touch"].to_numpy())
    done_ahead, tried_ahead = x["cut_in_ahead"].to_numpy(), x["attempt_ahead"].to_numpy()
    return {"completed": (every, done, cut_in, done_ahead), "completed_unweighted": (every, done, one, done_ahead),
            "attempts": (free, tried, attempt, tried_ahead), "attempts_unweighted": (free, tried, one, tried_ahead)}


def designs(x: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """design -> (its rows, those of the first of the two kinds of follower, their strata), but for `registered` and
    lane_control."""
    sdc, group, lon, now = x["sdc"].to_numpy(), x["group"].to_numpy(), x["lon"].to_numpy(), lfl.instants(x)
    out = {name: (lfl.followers(x, name), sdc, now)
           for name in ("beside_sdc", "all_followers", "beside_not_from_the_sdcs_lane")}
    out["beside_sdc_mantel_haenszel"] = (out["beside_sdc"][0], sdc, x["segment"].to_numpy())
    out["same_cutter"] = (np.ones(len(x), dtype=bool), sdc, lfl.instants(x, "cutter"))
    for name, there in (("behind", lon < -rl.BESIDE), ("ahead", lon > rl.BESIDE)):
        there = (group == 2) & there
        out[name] = (there | (group == 1), there, now)
    return out


# ---- estimates with their influences ------------------------------------------------------------------

def blocks(scenes: pd.DataFrame) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """(the block of every scene for the shortest of BLOCKS_S; length -> which of its blocks holds each of these)."""
    of = [scenes.groupby(["site", "run", scenes["t0"] // length]).ngroup().to_numpy() for length in BLOCKS_S]
    first = np.unique(of[0], return_index=True)[1]
    return of[0], {length: code[first] for length, code in zip(BLOCKS_S, of, strict=True)}


def estimate(t: dict, pooled: bool, weight: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The estimate (value and influences) of ln OR of the first kind of follower (kind = band + BANDS) against the
    other from the counted rows `t` (like_for_like.table, unit: the scene), and the events of the two. pooled:
    Mantel-Haenszel within stratum x band instead of the conditional logit. weight, block: of the scenes. NaN if one
    kind has no event."""
    first, band, scene = t["kind"] >= BANDS, t["kind"] % BANDS, t["unit"]
    out = np.full(block.max() + 2, np.nan)
    if pooled:
        p = lfl.mantel_haenszel(t, first, band)
        a, b = (np.bincount(block[p["unit"]], p[k] * weight[p["unit"]], block.max() + 1) for k in ("num", "den"))
        if a.sum() > 0 and b.sum() > 0:
            out[0], out[1:] = math.log(a.sum() / b.sum()), a / a.sum() - b / b.sum()
        return out, list(p["events"].values())
    r = clogit.fit(np.column_stack([first, *lfl.band_columns(band)]), t["n"], t["d"] * weight[scene], t["stratum"],
                   block[scene])
    if r["converged"] and np.isfinite(r["influence"][:, 0]).all():
        out[:] = 0.0
        out[0], out[1 + np.unique(block[scene])] = r["beta"][0], r["influence"][:, 0]
    return out, [int(t["k"][first].sum()), int(t["k"][~first].sum())]


def influential(e: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Which blocks of one length (code: blocks()) have an influence on the estimate e (above ROUNDING)."""
    return np.bincount(code, np.abs(e[1:]) > ROUNDING) > 0


def refits(t: dict, pooled: bool, weight: np.ndarray, block: np.ndarray, e: np.ndarray, longer: dict[int, np.ndarray]
           ) -> dict[int, np.ndarray]:
    """length -> the value of estimate() without each block of this length; for one without influence that of e, the
    estimate from all of them."""
    out, of = {}, block[t["unit"]]
    for length, code in longer.items():
        out[length] = np.full(code.max() + 1, e[0])
        for b in np.flatnonzero(influential(e, code)):
            out[length][b] = estimate({k: v[code[of] != b] for k, v in t.items()}, pooled, weight, block)[0][0]
    return out


def estimates(g: dict, name: str, weight: np.ndarray, block: np.ndarray, longer: dict[int, np.ndarray] | None = None
              ) -> dict[tuple, tuple]:
    """(design, outcome, whether the effect is planted) -> estimate(), and the refits() of those REFITTED if `longer`
    (blocks()) is given, otherwise None, for one setting (gather) and one set of scenes."""
    out, x = {}, g["rows"][weight[g["rows"]["scene"]] > 0]

    def add(t: dict, design: str, outcome: str, planted: bool) -> None:
        pooled, refit = design in POOLED, longer and not planted and (design, outcome) in REFITTED
        e, events = estimate(t, pooled, weight, block)
        out[(design, outcome, planted)] = e, events, refits(t, pooled, weight, block, e, longer) if refit else None

    t = {k: v[weight[g["registered"]["unit"]] > 0] for k, v in g["registered"].items()}
    for planted in (False, True):
        add({**t, "d": t["planted"] if planted else t["d"]}, *REGISTERED, planted)
    control = lfl.lane_control(x)
    lanes = {"lane_control": (np.ones(len(control), bool), control["sdc"].to_numpy() == 1, lfl.instants(control))}
    for q, acc, of in ((x, g["records"][name], designs(x)), (control, g["lane_records"][name], lanes)):
        band, scene, found = q["band"].to_numpy(np.int64), q["scene"].to_numpy(), outcomes(q, acc)
        for design, (use, first, stratum) in of.items():
            for outcome, (risk, event, each, ahead) in found.items():
                i = use & risk
                for planted in (False, True) if design == MAIN[0] else (False,):
                    counts = np.where(planted & ~ahead, each / PLANTED, each)[i]
                    t = lfl.table(stratum[i], band[i] + BANDS * first[i], first[i], event[i], counts, scene[i])
                    add(t, design, outcome, planted)
    return out


def by_place(g: dict, name: str, weight: np.ndarray, unit: np.ndarray) -> dict:
    """outcome -> like_for_like.by_place; unit: the block of every scene."""
    x, out = lfl.several_places(g["rows"][weight[g["rows"]["scene"]] > 0]), {}
    x = x.assign(unit=unit[x["scene"]])
    for outcome, (risk, event, each, _) in outcomes(x, g["records"][name]).items():
        if outcome in UNWEIGHTED:
            out[outcome] = lfl.by_place(x[risk], event[risk], (each * weight[x["scene"]])[risk])
    return out


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The estimate a / b."""
    r = a[0] / b[0]
    return np.append(r, (a[1:] - r * b[1:]) / b[0])


def number(v: float, digits: int = 4) -> float | None:
    return round(float(v), digits) if np.isfinite(v) else None


def reach(se: float, m: int) -> float:
    """Half the width of a 95% interval whose standard error comes from m blocks."""
    return se * float(student.ppf(0.975, m - 1)) if m > 1 else se


def quantity(e: np.ndarray, longer: dict[int, np.ndarray], log: bool = True, again: dict[int, np.ndarray] | None = None
             ) -> dict:
    """An estimate with its standard error and interval, on the scale of the errors: the logarithm of what is reported
    if `log`. longer: blocks(). again: length -> the estimate without each block (refits()); the standard error then
    comes from these, and there is none if one of them does not exist. blocks: how many it comes from, those that matter."""
    back, by_length = np.exp if log else np.asarray, {}
    for length, code in longer.items():
        if again:
            x = again[length][~(np.abs(again[length] - e[0]) <= ROUNDING)]
            m, square = x.size, np.nan_to_num((x.size - 1) * x.var(), nan=math.inf) if x.size else 0.0
        else:
            by, m = np.bincount(code, e[1:]), int(influential(e, code).sum())
            square = by @ by * m / max(m - 1, 1)
        se = math.sqrt(square) if m > 1 else math.nan if m else 0.0
        by_length[length] = (reach(se, m), se, m)
    length = max(by_length, key=lambda k: np.nan_to_num(by_length[k][0], nan=-1.0))
    half, se, m = by_length[length]
    if not np.isfinite([e[0], se]).all():
        return {"value": number(back(e[0]))}
    scale = {"log": number(e[0], 5), "se_log": number(se, 5)} if log else {"se": number(se, 5)}
    return {"value": number(back(e[0])), **scale, "ci95": [number(back(e[0] + q)) for q in (-half, half)],
            "block_s": length, "blocks": m}


# ---- odds ratios and statements -------------------------------------------------------------------------

def inflation(e: dict[tuple, tuple], key: Key) -> np.ndarray:
    """The estimate of ln B; e: (*Key, whether the effect is planted) -> as estimates() has it."""
    return e[(*key, False)][0] - e[(*truth(key), False)][0]


def inflated(e: dict[tuple, tuple], key: Key, longer: dict[int, np.ndarray]) -> dict:
    """B as a quantity(), from refits if both odds ratios have them."""
    a, b = (e[(*k, False)][2] for k in (key, truth(key)))
    return quantity(inflation(e, key), longer, again={k: a[k] - b[k] for k in longer} if a and b else None)


def odds_ratios(e: dict[tuple, tuple], n_draws: dict[str, int], longer: dict[int, np.ndarray]) -> dict:
    """setting -> design -> outcome -> odds ratio, events, B, planted_kept (module docstring)."""
    out: dict = {}
    for *key, planted in e:
        key, (value, events, again) = tuple(key), e[(*key, False)]
        q = out.setdefault(key[0], {}).setdefault(key[1], {}).setdefault(key[2], {})
        if planted and key != truth(key):
            added = [e[(*k, True)][0] - e[(*k, False)][0] for k in (key, truth(key))]
            q["planted_kept"] = quantity(ratio(*added), longer, log=False)
        elif not planted:
            q |= {"odds_ratio": quantity(value, longer, again=again),
                  "events": [round(n / n_draws[key[0]], 1) for n in events]}
            if key != truth(key):
                q["B"] = inflated(e, key, longer)
    return out


def over(womd: dict, b: dict) -> dict:
    """An odds ratio of WOMD (estimate: its logarithm, se) divided by B, a quantity(), the two being independent."""
    left, half = womd["estimate"] - b["log"], reach(math.hypot(womd["se"], b["se_log"]), b["blocks"])
    return {"value": number(math.exp(left)), "ci95": [number(math.exp(left + q)) for q in (-half, half)]}


def statements(o: dict, confirmed: dict, answers: dict | None = None) -> dict:
    """The statements of the plan (module docstring); None where events or blocks are too few for an interval. o:
    odds_ratios(); confirmed: name of the statement -> the estimate of WOMD's confirmation part that it is about
    (estimate and se; the logarithm of an odds ratio); answers: responses()."""
    out: dict = {}
    for setting in STATED:
        for name, (design, outcome) in (("registered", REGISTERED), ("main", MAIN)):
            b, here = o.get(setting, {}).get(design, {}).get(outcome, {}).get("B", {}), out.setdefault(setting, {})
            if "ci95" not in b:
                here[name] = None
                continue
            q = {"womd": number(math.exp(confirmed[name]["estimate"])), "B": b["value"], "B_ci95": b["ci95"],
                 "womd_over_B": over(confirmed[name], b)}
            alone = q["womd_over_B"]["ci95"][0] <= 1.0 if name == "registered" else b["ci95"][1] >= q["womd"]
            here[name] = {**q, "not_by_the_viewpoint_alone": not alone}
    for name, hypothesis in HYPOTHESES.items() if answers else ():
        made, shown = answers["own"][name]["difference"], confirmed[hypothesis]["estimate"]
        out[hypothesis] = None if "ci95" not in made else {
            "womd": number(shown), "made_by_measurement": made["value"], "ci95": made["ci95"],
            "not_by_the_viewpoint_alone": made["ci95"][0] > shown if shown < 0 else made["ci95"][1] < shown}
    return out


def against_random(alone: dict[tuple, tuple], e: dict[tuple, tuple], longer: dict[int, np.ndarray]) -> dict:
    """random_windows (module docstring) from the estimates of the random windows and of the weighted design: pairs
    [random windows alone, weighted design], and the difference of the two ln OR."""
    out: dict = {}
    for setting in vantage.SETTINGS:
        for k in (REGISTERED, MAIN, *COMPANIONS):
            key = (setting, *k)
            if key == truth(key):
                continue
            b = [inflated(q, key, longer) for q in (alone, e)]
            se = [q.get("se_log") for q in b]
            values = [q[(*key, False)][0] for q in (alone, e)]
            out.setdefault(setting, {})["/".join(k)] = {
                "odds_ratio": [quantity(v, longer)["value"] for v in values],
                "difference_of_ln_OR": quantity(values[0] - values[1], longer, log=False),
                "B": [q["value"] for q in b], "se_ln_B": se,
                "se_ln_B_falls_by_factor": round(se[0] / se[1], 2) if all(se) else None}
    return out


# ---- responses, coverage ----------------------------------------------------------------------------------

def responses(answers: pd.DataFrame, scenes: pd.DataFrame, weight: np.ndarray, block: np.ndarray,
              longer: dict[int, np.ndarray], share: list[float], confirmed: dict) -> dict:
    """responses (module docstring). answers: the table `responses`; share: distances of WOMD's human followers."""
    scene = pd.Index(scenes["uid"]).get_indexer(answers["uid"])
    e, scene = answers[weight[scene] > 0], scene[weight[scene] > 0]
    w, ref, lost, k = weight[scene], e["sdc"].to_numpy(bool), ~e["found"].to_numpy(bool), len(share)
    cell = np.where(ref, k, np.digitize(e["distance"], DISTANCES))       # human followers by distance, the reference

    def mean(v: np.ndarray, use: np.ndarray) -> np.ndarray:
        """The estimate of the weighted mean of v over the rows `use`."""
        a, b = (np.bincount(block[scene[use]], q[use], block.max() + 1) for q in (w * v, w))
        m = a.sum() / b.sum() if b.sum() else math.nan
        return np.append(m, (a - m * b) / b.sum()) if b.sum() else np.full(block.max() + 2, math.nan)

    def compare(error: np.ndarray, ok: np.ndarray, own: bool) -> tuple[list[np.ndarray], np.ndarray]:
        """(the estimates of the mean error by cell from the events `ok`; those of the human followers, where a band
        without an event drops out, and of the reference)."""
        by = [mean(error, ok & (cell == c)) for c in range(k + 1)]
        here = [c for c in range(k) if share[c] and np.isfinite(by[c][0])]
        human = sum(share[c] * by[c] for c in here) / sum(share[c] for c in here) if here else by[0] * math.nan
        return by, np.array([human, by[k] if own else np.zeros_like(human)])

    out: dict = {"distance_share_in_womd": list(share)}
    for name, m in (("human", ~ref), ("reference", ref)):
        out[name] = {"events": int(m.sum()), "share_not_found": number(mean(lost, m)[0])}
    for of in ("seen", "own"):
        for name, hypothesis in HYPOTHESES.items():
            error = (e[f"{of}_{name}"] - e[f"clean_{name}"]).to_numpy(float)
            ok = np.isfinite(error)
            n = np.bincount(cell[ok], minlength=k + 1)
            by, (human, reference) = compare(error, ok, of == "own")
            again = {length: np.array([compare(error, ok & (code[block[scene]] != b), of == "own")[1][:, 0]
                                       for b in range(code.max() + 1)]).T for length, code in longer.items()}
            out.setdefault(of, {})[name] = {
                "n_human_by_distance": n[:k].tolist(), "mean_human_by_distance": [number(q[0]) for q in by[:k]],
                "sd_human": number(np.std(error[ok & ~ref])) if n[:k].any() else None,
                "human": quantity(human, longer, False, {q: x[0] for q, x in again.items()}), "n_reference": int(n[k]),
                "reference": quantity(reference, longer, False, {q: x[1] for q, x in again.items()}),
                "difference": quantity(reference - human, longer, False, {q: x[1] - x[0] for q, x in again.items()}),
                hypothesis: number(confirmed[hypothesis]["estimate"])}
    return out


def coverage(scenes: pd.DataFrame, use: np.ndarray) -> tuple[dict, np.ndarray]:
    """(quantiles of the covered distances, m, of the windows `use`; whether each window is a well covered one)."""
    both = scenes[["cover_ahead", "cover_behind"]].min(axis=1).to_numpy(float)
    to_100 = float((both[use] >= COVERED_M).mean())
    limit = COVERED_M if to_100 >= 0.5 else float(np.floor(np.median(both[use])))
    q = {name: np.round(np.quantile(d[use], [0.05, 0.25, 0.5, 0.75, 0.95]), 1).tolist()
         for name, d in (("ahead", scenes["cover_ahead"]), ("behind", scenes["cover_behind"]), ("both", both))}
    return {"quantiles_5_25_50_75_95_m": q, "share_covered_to_100_m": round(to_100, 4), "limit_m": limit}, both >= limit


# ---- all results ------------------------------------------------------------------------------------------

def read_out(rows: Rows, scenes: pd.DataFrame, answers: pd.DataFrame, confirmed: dict, share: list[float],
             womd: dict[str, dict], n_draws: dict[str, int], dev_site: str) -> dict:
    """All results. `main`: the sites that nobody has looked at in full, or the development site if it is the only one;
    with several sites also the odds ratios of all sites and of each, without statements. answers: the table `responses`;
    confirmed: statements(); share: distances of WOMD's human followers; womd: `records` and `by_place` of WOMD's
    development subset; n_draws: setting -> draws."""
    scenes = scenes.sort_values("uid").reset_index(drop=True)
    weight, unseen = scenes["weight"].to_numpy(float), (scenes["site"] != dev_site).to_numpy()
    first = unseen if unseen.any() else ~unseen
    covered, well = coverage(scenes, first)
    others = {} if first.all() else {"all_sites": weight, **{
        site: weight * (scenes["site"] == site).to_numpy() for site in sorted(set(scenes["site"]))}}
    sets = {"main": weight * first, "well_covered_windows": weight * (first & well),
            "random_windows": (first & scenes["random"].to_numpy(bool)).astype(float), **others}
    (block, longer), e, counts = blocks(scenes), {name: {} for name in sets}, {name: {} for name in sets}
    records, places = {"womd_development": womd["records"]}, {"womd_development": womd["by_place"]}
    for setting in vantage.SETTINGS:
        g = gather(rows(setting), scenes, sets)
        for name, w in sets.items():
            e[name] |= {(setting, *k): v for k, v in estimates(g, name, w, block, longer).items()}
            n = np.round(g["counts"][..., w > 0].sum(axis=-1) / n_draws[setting], 1).tolist()
            counts[name][setting] = {c: dict(zip(rl.GROUPS, q, strict=True)) for c, q in zip(COUNTED, n, strict=True)}
        records[setting] = rl.summary(g["records"]["main"])
        places[setting] = by_place(g, "main", sets["main"], longer[BLOCKS_S[-1]][block])

    def result(name: str) -> dict:
        used = scenes[sets[name] > 0]
        return {"sites": sorted(used["site"].unique()), "windows": len(used),
                "cars": len(used.drop_duplicates(["site", "run", "vehicle"])),
                "sum_of_weights": round(float(sets[name].sum()), 1),
                "blocks": {str(k): int(np.unique(code[block[used.index]]).size) for k, code in longer.items()},
                "odds_ratios": odds_ratios(e[name], n_draws, longer), "counts": counts[name]}

    main = result("main")
    errors = {"responses": responses(answers, scenes, sets["main"], block, longer, share, confirmed)} if len(answers) else {}
    main = {"statements": statements(main["odds_ratios"], confirmed, errors.get("responses")), **main, "records": records,
            "by_place": places, "coverage": covered, "well_covered_windows": result("well_covered_windows"),
            "random_windows": against_random(e["random_windows"], e["main"], longer), **errors}
    return {"main": main, **({"other_sets": {name: result(name) for name in others}} if others else {})}


def headlines(result: dict) -> dict:
    """What a run prints: the statements, and every B with its interval."""
    main, b = result["main"], {}
    for setting, of in main["odds_ratios"].items():
        b[setting] = {f"{design}/{outcome}": [q["B"].get(c) for c in ("value", "ci95")]
                      for design, by in of.items() for outcome, q in by.items() if "B" in q}
    return {"windows": main["windows"], "statements": main["statements"], "B": b}
