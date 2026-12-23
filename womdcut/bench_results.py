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
setting / the same in `complete` without weights.
events: number for the two kinds of follower in the strata used, a mean over the draws.

Uncertainty: an estimate is an array, its value and then its influences, i.e. what each block of scenes adds to it to
first order (clogit.fit; of a ratio of sums the block's share in the one minus its share in the other). Those of a
difference of estimates are the differences of theirs. SE^2 = sum of the squared influences x m / (m - 1) over the m
blocks that have one. Blocks: (site, run, L seconds of the window's start) for each L in BLOCKS_S; the L with the
largest standard error is taken and named. ci95 is estimate +- 1.96 SE, on the logarithm for odds ratios and B. The
curves behind the weights are taken as given.

statements (settings STATED), evaluated literally from ci95:
  size      ln B(registered) / ln OR(H1), and H1 / B with its interval, B and H1 (confirmation part) being independent
  repair    B of MAIN with its interval inside EQUAL: the viewpoint's inflation is removed; else, if it holds 1: not
            decided; else: it is not removed. The same for COMPANIONS; all_followers: whether the weights suffice
            without choosing the followers
  power     planted_kept lies in EQUAL, for REGISTERED and MAIN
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

from womdcut import clogit, vantage
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

PLANTED = 1.67
EQUAL = (0.90, 1.10)
NEGLIGIBLE = 1.25
STATED = ("womd", "published")
REGISTERED = ("registered", "completed_unweighted")
MAIN = ("beside_sdc", "completed")
COMPANIONS = (("beside_sdc", "attempts"), ("all_followers", "completed"))
POOLED = ("registered", "beside_sdc_mantel_haenszel")
UNWEIGHTED = {"completed": "completed_unweighted", "attempts": "attempts_unweighted"}
COUNTED = ("rows", "near_rows", "cut_ins", "attempts")
BLOCKS_S = (60, 120, 180)                 # multiples of the first
COVERED_M = 100.0
DISTANCES = (15.0, 30.0, 45.0, 60.0)      # m, bands of the followers' distance in `responses`, as in the calibration
HYPOTHESES = {"response": "H2", "f_min_after": "H3"}
BANDS = lfl.BANDS
Z = 1.959964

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


def estimates(g: dict, name: str, weight: np.ndarray, block: np.ndarray) -> dict[tuple, tuple]:
    """(design, outcome, whether the effect is planted) -> estimate() for one setting (gather) and one set of scenes."""
    out, x = {}, g["rows"][weight[g["rows"]["scene"]] > 0]
    t = {k: v[weight[g["registered"]["unit"]] > 0] for k, v in g["registered"].items()}
    for planted in (False, True):
        out[(*REGISTERED, planted)] = estimate({**t, "d": t["planted"] if planted else t["d"]}, True, weight, block)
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
                    out[(design, outcome, planted)] = estimate(t, design in POOLED, weight, block)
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


def quantity(e: np.ndarray, longer: dict[int, np.ndarray], log: bool = True) -> dict:
    """An estimate with its standard error and interval, on the scale of the errors: the logarithm of what is reported
    if `log`. longer: blocks()."""
    back, se = np.exp if log else np.asarray, {}
    for length, code in longer.items():
        by, m = np.bincount(code, e[1:]), np.count_nonzero(np.bincount(code, e[1:] != 0))
        se[length] = math.sqrt(by @ by * m / (m - 1)) if m > 1 else math.nan if m else 0.0
    length = max(se, key=lambda k: np.nan_to_num(se[k], nan=-1.0))
    if not np.isfinite([e[0], se[length]]).all():
        return {"value": number(back(e[0]))}
    scale = {"log": number(e[0], 5), "se_log": number(se[length], 5)} if log else {"se": number(se[length], 5)}
    return {"value": number(back(e[0])), **scale, "ci95": [number(back(e[0] + q * se[length])) for q in (-Z, Z)],
            "block_s": length}


# ---- odds ratios and statements -------------------------------------------------------------------------

def inflation(e: dict[tuple, tuple], key: Key) -> np.ndarray:
    """The estimate of ln B; e: (*Key, whether the effect is planted) -> estimate()."""
    return e[(*key, False)][0] - e[(*truth(key), False)][0]


def odds_ratios(e: dict[tuple, tuple], n_draws: dict[str, int], longer: dict[int, np.ndarray]) -> dict:
    """setting -> design -> outcome -> odds ratio, events, B, planted_kept (module docstring)."""
    out: dict = {}
    for *key, planted in e:
        key, (value, events) = tuple(key), e[(*key, False)]
        q = out.setdefault(key[0], {}).setdefault(key[1], {}).setdefault(key[2], {})
        if planted and key != truth(key):
            added = [e[(*k, True)][0] - e[(*k, False)][0] for k in (key, truth(key))]
            q["planted_kept"] = quantity(ratio(*added), longer, log=False)
        elif not planted:
            q |= {"odds_ratio": quantity(value, longer), "events": [round(n / n_draws[key[0]], 1) for n in events]}
            if key != truth(key):
                q["B"] = quantity(inflation(e, key), longer)
    return out


def verdict(lo: float, hi: float) -> str:
    if EQUAL[0] <= lo and hi <= EQUAL[1]:
        return "the viewpoint's inflation is removed"
    return "not decided" if lo <= 1.0 <= hi else "the viewpoint's inflation is not removed"


def statements(o: dict, h1: dict) -> dict:
    """The statements of the plan (module docstring) from odds_ratios()."""
    out: dict = {}
    log_h1, se_h1 = float(h1["estimate"]), float(h1["se"])
    for setting in STATED:
        of = {k: o.get(setting, {}).get(k[0], {}).get(k[1], {}) for k in (REGISTERED, MAIN, *COMPANIONS)}
        needed = [q.get("B", {}) for q in of.values()] + [of[k].get("planted_kept", {}) for k in (REGISTERED, MAIN)]
        if not all("ci95" in q for q in needed):
            out[setting] = None                  # too few events or blocks for an interval
            continue
        b = of[REGISTERED]["B"]
        share = b["log"] / log_h1
        se_share = math.hypot(b["se_log"], share * se_h1) / log_h1
        left, se_left = log_h1 - b["log"], math.hypot(se_h1, b["se_log"])
        limits = [round(math.exp(left + q * se_left), 4) for q in (-Z, Z)]
        out[setting] = {
            "size": {"share_of_ln_H1": round(share, 4), "ci95": [round(share + q * se_share, 4) for q in (-Z, Z)],
                     "H1_over_B": round(math.exp(left), 4), "H1_over_B_ci95": limits,
                     "lower_limit_above_1": limits[0] > 1.0, f"lower_limit_above_{NEGLIGIBLE}": limits[0] > NEGLIGIBLE},
            "repair": {"/".join(k): {"B": of[k]["B"]["value"], "ci95": of[k]["B"]["ci95"],
                                     "verdict": verdict(*of[k]["B"]["ci95"])} for k in (MAIN, *COMPANIONS)},
            "power": {"/".join(k): {**{c: of[k]["planted_kept"][c] for c in ("value", "ci95")},
                                    "inside": EQUAL[0] <= of[k]["planted_kept"]["value"] <= EQUAL[1]}
                      for k in (REGISTERED, MAIN)}}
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
            b = [quantity(inflation(q, key), longer) for q in (alone, e)]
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
              longer: dict[int, np.ndarray], share: list[float], hypotheses: dict) -> dict:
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

    out: dict = {"distance_share_in_womd": list(share)}
    for name, m in (("human", ~ref), ("reference", ref)):
        out[name] = {"events": int(m.sum()), "share_not_found": number(mean(lost, m)[0])}
    for of in ("seen", "own"):
        for name, hypothesis in HYPOTHESES.items():
            error = (e[f"{of}_{name}"] - e[f"clean_{name}"]).to_numpy(float)
            ok = np.isfinite(error)
            n = np.bincount(cell[ok], minlength=k + 1)
            by = [mean(error, ok & (cell == c)) for c in range(k + 1)]
            here = [c for c in range(k) if n[c] and share[c]]            # a band without an event drops out
            human = sum(share[c] * by[c] for c in here) / sum(share[c] for c in here) if here else by[0] * math.nan
            reference = by[k] if of == "own" else np.zeros_like(human)
            out.setdefault(of, {})[name] = {
                "n_human_by_distance": n[:k].tolist(), "mean_human_by_distance": [number(q[0]) for q in by[:k]],
                "sd_human": number(np.std(error[ok & ~ref])) if n[:k].any() else None,
                "human": quantity(human, longer, log=False), "n_reference": int(n[k]),
                "reference": quantity(reference, longer, log=False),
                "difference": quantity(reference - human, longer, log=False),
                hypothesis: number(hypotheses[hypothesis]["estimate"])}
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

def read_out(rows: Rows, scenes: pd.DataFrame, answers: pd.DataFrame, hypotheses: dict, share: list[float],
             womd: dict[str, dict], n_draws: dict[str, int], dev_site: str) -> dict:
    """All results. `main`: the sites that nobody has looked at in full, or the development site if it is the only one;
    with several sites also the odds ratios of all sites and of each. answers: the table `responses`; hypotheses: those
    of the confirmation part; share: distances of WOMD's human followers; womd: `records` and `by_place` of WOMD's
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
            e[name] |= {(setting, *k): v for k, v in estimates(g, name, w, block).items()}
            n = np.round(g["counts"][..., w > 0].sum(axis=-1) / n_draws[setting], 1).tolist()
            counts[name][setting] = {c: dict(zip(rl.GROUPS, q, strict=True)) for c, q in zip(COUNTED, n, strict=True)}
        records[setting] = rl.summary(g["records"]["main"])
        places[setting] = by_place(g, "main", sets["main"], longer[BLOCKS_S[-1]][block])

    def result(name: str) -> dict:
        used, table = scenes[sets[name] > 0], odds_ratios(e[name], n_draws, longer)
        return {"sites": sorted(used["site"].unique()), "windows": len(used),
                "cars": len(used.drop_duplicates(["site", "run", "vehicle"])),
                "sum_of_weights": round(float(sets[name].sum()), 1),
                "blocks": {str(k): int(np.unique(code[block[used.index]]).size) for k, code in longer.items()},
                "statements": statements(table, hypotheses["H1"]), "odds_ratios": table, "counts": counts[name]}

    main = {**result("main"), "records": records, "by_place": places, "coverage": covered,
            "well_covered_windows": result("well_covered_windows"),
            "random_windows": against_random(e["random_windows"], e["main"], longer)}
    if len(answers):
        main["responses"] = responses(answers, scenes, sets["main"], block, longer, share, hypotheses)
    return {"main": main, **({"other_sets": {name: result(name) for name in others}} if others else {})}


def headlines(result: dict) -> dict:
    """What a run prints: the statements, and every B with its interval."""
    main, b = result["main"], {}
    for setting, of in main["odds_ratios"].items():
        b[setting] = {f"{design}/{outcome}": [q["B"].get(c) for c in ("value", "ci95")]
                      for design, by in of.items() for outcome, q in by.items() if "B" in q}
    return {"windows": main["windows"], "statements": main["statements"], "B": b}
