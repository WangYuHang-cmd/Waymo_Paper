"""The results of the measurement bench, from the tables of scripts/s63_tgsim_bench.py (prereg/EXTERNAL_PLAN.md, 4).

Odds ratios: the odds of an event ahead of the reference against ahead of human followers, or ahead of two kinds of
human followers, with the functions of deviation D4 (womdcut/like_for_like.py, womdcut/record_loss.py),
Mantel-Haenszel within scene x lag-gap band x cutter-speed band.
  designs   registered      all rows of H1, every cut-in counts once: H1 as registered
            all_followers   near rows, all human followers (`with_sdc` there: a road of TGSIM has one direction)
            beside_sdc      near rows, the followers within 15 m of the reference along the road: the main comparison
            same_cutter     near rows, within the cutter instead of scene and bands
            behind, ahead   near rows without the reference: the human followers more than 15 m behind it, or ahead of
                            it, against those beside it, i.e. what the place of a follower does by itself
  outcomes  completed, attempts: with the weights for lost records; completed_unweighted, attempts_unweighted: each
            event counted once
The weights come from the records of the setting itself, of all its scenes and draws. The weight of a scene
(womdcut/window_design.py) multiplies its sums and its records; the draws of the random parts add up.

B = OR(setting, design, outcome) / OR(complete, design, the outcome without weights): by what factor the odds ratio is
off, after the weights if the outcome has them. For `complete` itself: what the weights change where only the edge of
the film ends a record.
planted_kept: a lane change or attempt that is not ahead of the reference in `complete` counts 1 / PLANTED in every
setting, which multiplies the true odds ratio by PLANTED; [ln OR(planted) - ln OR] in the setting / the same in
`complete` without weights.
events: number for the two kinds of follower in the strata used, a mean over the draws.

Uncertainty: bootstrap over blocks (site, run, L seconds of the window's start), N_BOOT draws, the same for all
quantities, for each L in BLOCKS_S; a quantity is reported with the L that gives it (its logarithm for ratios) the
largest standard error. ci95 is estimate +- 1.96 SE on that scale, `percentile` the interval of the draws. The curves
behind the weights are taken as given.

statements (settings STATED), evaluated literally from ci95:
  size      ln B(registered) / ln OR(H1), and H1 / B with its interval, B and H1 (confirmation part) being independent
  repair    B of REPAIRED with its interval inside EQUAL: the viewpoint's inflation is removed; else, if it holds 1: not
            decided; else: it is not removed. all_followers: whether the weights suffice without choosing the followers
  power     planted_kept lies in EQUAL, for `registered` and REPAIRED
counts: rows and events by kind of follower, a mean over the draws, every window once. records: record_loss.summary by
setting beside that of WOMD's development subset. by_place, conditional_logit: the conditional logits of like_for_like,
all draws as further segments, the sandwich over the longest blocks, if there are MIN_EVENTS events.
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
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from womdcut import like_for_like as lfl
from womdcut import record_loss as rl
from womdcut import vantage

PLANTED = 1.67
EQUAL = (0.90, 1.10)
NEGLIGIBLE = 1.25
STATED = ("womd", "published")
REGISTERED = ("registered", "completed_unweighted")
REPAIRED = (("beside_sdc", "completed"), ("beside_sdc", "attempts"), ("all_followers", "completed"))
UNWEIGHTED = {"completed": "completed_unweighted", "attempts": "attempts_unweighted"}
LIKE_FOR_LIKE = {"all_followers": "with_sdc", "beside_sdc": "beside_sdc", "same_cutter": "same_cutter"}
PLACES = ("behind", "ahead")
COUNTED = ("rows", "near_rows", "cut_ins", "attempts")
BLOCKS_S = (60, 120, 180)
N_BOOT = 2000
SEED = 20261221
MIN_EVENTS = 20
COVERED_M = 100.0
DISTANCES = (15.0, 30.0, 45.0, 60.0)      # m, bands of the followers' distance in `responses`, as in the calibration
HYPOTHESES = {"response": "H2", "f_min_after": "H3"}
BANDS = lfl.GAPS * lfl.SPEEDS
Z = 1.959964

Rows = Callable[[], Iterator[pd.DataFrame]]      # the table `rows`, part by part, as often as it is asked for
Key = tuple[str, str, str]                       # setting, design, outcome
Draws = list[tuple[np.ndarray, np.ndarray]]      # resampling()


def truth(key: Key) -> Key:
    """The odds ratio that `key` is compared with."""
    return "complete", key[1], UNWEIGHTED.get(key[2], key[2])


# ---- sums per scene -------------------------------------------------------------------------------

def parts(rows: Rows, scenes: pd.DataFrame, weight: np.ndarray, only: str | None = None
          ) -> Iterator[tuple[str, pd.DataFrame]]:
    """(setting, its rows) of every stored part: the rows of the scenes with a weight, with scene (position in
    `scenes`), w (its weight), segment (one number for each scene and draw) and cutter (one for each cutter of a
    segment)."""
    known = pd.Index(scenes["uid"])
    for x in rows():
        if x.empty:                              # scenes without a row: no columns either
            continue
        i = known.get_indexer(x["uid"])
        x = x.assign(scene=i, w=np.where(i >= 0, weight[i], 0.0))
        x = x[(x["w"] > 0) & ((x["setting"] == only) if only else True)]
        x = x.assign(segment=x["scene"] * 100 + x["draw"].astype(np.int64))
        x["cutter"] = x["segment"] * 2 ** 32 + x["cutter_id"].astype(np.int64)
        yield from x.groupby("setting")


def collect(rows: Rows, scenes: pd.DataFrame, weight: np.ndarray) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """By setting: record_loss.collect with every row counted as often as its scene; and COUNTED by kind of follower."""
    shape = (2, rl.N + 1)
    records = {s: {"ends": np.zeros((rl.CELLS, *shape)), "after": np.zeros((len(rl.GROUPS), *shape))}
               for s in vantage.SETTINGS}
    counts = {s: np.zeros((len(COUNTED), len(rl.GROUPS))) for s in vantage.SETTINGS}
    for name, x in parts(rows, scenes, weight):
        x = x.assign(after=x["left"] - x["touch"])
        for what, q, by, left in (("ends", x, "cell", "left"), ("after", rl.on_the_line(x), "group", "after")):
            for c, g in q.groupby(by):
                records[name][what][int(c)] += rl.counts(*(g[k].to_numpy() for k in (left, "lost", "w")))
        for k, what in enumerate((np.ones(len(x)), x["near"], x["y"], np.isfinite(x["touch"]))):
            counts[name][k] += np.bincount(x["group"], what, minlength=len(rl.GROUPS))
    return records, counts


def outcomes(x: pd.DataFrame, curves: tuple[np.ndarray, np.ndarray]) -> dict[str, tuple[np.ndarray, ...]]:
    """outcome -> (rows at risk, events, how many a recorded event stands for, whether it is ahead of the reference in
    `complete`)."""
    near, one = x["near"].to_numpy(), np.ones(len(x))
    cut_in, attempt = one.copy(), one.copy()
    try:
        cut_in[near], attempt[near] = rl.weights(x[near], *curves)
    except ValueError:                           # too few records for the weight of an event: no weighted results
        cut_in[:], attempt[:] = np.nan, np.nan
    every, free = np.ones(len(x), dtype=bool), ~x["inside"].to_numpy()
    done, tried = x["y"].to_numpy(), np.isfinite(x["touch"].to_numpy())
    done_ahead, tried_ahead = x["cut_in_ahead"].to_numpy(), x["attempt_ahead"].to_numpy()
    return {"completed": (every, done, cut_in, done_ahead), "completed_unweighted": (every, done, one, done_ahead),
            "attempts": (free, tried, attempt, tried_ahead), "attempts_unweighted": (free, tried, one, tried_ahead)}


def designs(x: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """design -> (its rows, those of the first of the two kinds of follower, what the rows of a stratum share)."""
    near, sdc, lon = x["near"].to_numpy(), x["sdc"].to_numpy(), x["lon"].to_numpy()
    out = {"registered": (np.ones(len(x), dtype=bool), sdc, "segment")}
    for name, design in LIKE_FOR_LIKE.items():
        limit, share = lfl.DESIGNS[design]
        out[name] = (near & lfl.followers(x, limit), sdc, share)
    human = near & ~sdc & lfl.followers(x, math.inf)
    for name, there in zip(PLACES, (lon < -rl.BESIDE, lon > rl.BESIDE), strict=True):
        out[name] = (human & (there | (np.abs(lon) <= rl.BESIDE)), there, "segment")
    return out


def scene_sums(rows: Rows, scenes: pd.DataFrame, weight: np.ndarray, records: dict[str, dict]
               ) -> tuple[dict[tuple, np.ndarray], dict[Key, np.ndarray]]:
    """(Key, whether the effect is planted) -> [scenes, 2] Mantel-Haenszel sums, each scene with its weight; and
    Key -> events of the two kinds of follower in the strata used."""
    curves = {name: rl.curves(acc) for name, acc in records.items()}
    sums: dict[tuple, np.ndarray] = {}
    events: dict[Key, np.ndarray] = {}
    for name, x in parts(rows, scenes, weight):
        band, scene, found = x["band"].to_numpy(np.int64), x["scene"].to_numpy(), outcomes(x, curves[name])
        for design, (use, first, share) in designs(x).items():
            for outcome, (risk, event, each, ahead) in found.items():
                key = (name, design, outcome)
                if design == "registered" and key[1:] != REGISTERED:
                    continue
                i = np.flatnonzero(use & risk)
                stratum, kind = x[share].to_numpy()[i], band[i] + BANDS * first[i]
                for planted in (False,) if design in PLACES else (True, False):
                    w = np.where(planted & ~ahead, each / PLANTED, each)[i]
                    t = lfl.table(stratum, kind, first[i], event[i], w, scene[i])
                    of_band = t["kind"] % BANDS if share == "segment" else None
                    p = lfl.mantel_haenszel(t, t["kind"] >= BANDS, of_band)
                    total = sums.setdefault((*key, planted), np.zeros((len(scenes), 2)))
                    total[p["unit"]] += np.column_stack([p["num"], p["den"]]) * weight[p["unit"]][:, None]
                events[key] = events.get(key, 0) + np.array([p["events"]["sdc"], p["events"]["hdv"]])
    return sums, events


# ---- bootstrap ------------------------------------------------------------------------------------

def resampling(scenes: pd.DataFrame) -> Draws:
    """For each length of BLOCKS_S the block of every scene, and [1 + N_BOOT, blocks] how often each block counts: once
    in the first row, which gives the estimate; as often as it is drawn (as many blocks as there are, with replacement)
    in the others."""
    out = []
    for length in BLOCKS_S:
        block = scenes.groupby(["site", "run", np.floor(scenes["t0"] / length)]).ngroup().to_numpy()
        n = int(block.max()) + 1
        drawn = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=N_BOOT)
        out.append((block, np.concatenate([np.ones((1, n)), drawn])))
    return out


def resampled(values: np.ndarray, draws: Draws) -> np.ndarray:
    """[block lengths, 1 + N_BOOT, k] sums of `values` [scenes, k]."""
    out = []
    for block, m in draws:
        by_block = np.zeros((m.shape[1], values.shape[1]))
        np.add.at(by_block, block, values)
        out.append(m @ by_block)
    return np.stack(out)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, NaN where b is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


def logs(sums: dict[tuple, np.ndarray], draws: Draws) -> dict[tuple, np.ndarray]:
    """[block lengths, 1 + N_BOOT] ln OR of each of the sums; NaN where one side has no event."""
    out = {}
    for key, v in sums.items():
        total = resampled(v, draws)
        out[key] = np.log(ratio(np.where(total[..., 0] > 0, total[..., 0], np.nan), total[..., 1]))
    return out


def number(v: float, digits: int = 4) -> float | None:
    return round(float(v), digits) if np.isfinite(v) else None


def quantity(v: np.ndarray, log: bool = True) -> dict:
    """An estimate with its standard error and intervals from v [block lengths, 1 + N_BOOT], on the scale of the errors:
    the logarithm of what is reported if `log`. The block length with the largest standard error is taken and named."""
    back = np.exp if log else np.asarray
    good = [q[np.isfinite(q)] for q in v[:, 1:]]
    se = np.array([np.std(q, ddof=1) if q.size > 1 else np.nan for q in good])
    if not (np.isfinite(v[0, 0]) and np.isfinite(se).any()):
        return {"value": number(back(v[0, 0]))}
    k = int(np.nanargmax(se))
    scale = {"log": number(v[0, 0], 5), "se_log": number(se[k], 5)} if log else {"se": number(se[k], 5)}
    return {"value": number(back(v[0, 0])), **scale, "ci95": [number(back(v[0, 0] + q * se[k])) for q in (-Z, Z)],
            "percentile": [number(back(q)) for q in np.percentile(good[k], [2.5, 97.5])], "block_s": BLOCKS_S[k],
            "unusable_draws": int(N_BOOT - good[k].size)}


# ---- odds ratios and statements ---------------------------------------------------------------------

def inflation(o: dict[tuple, np.ndarray], key: Key) -> np.ndarray:
    """ln B from logs()."""
    return o[(*key, False)] - o[(*truth(key), False)]


def planted_kept(o: dict[tuple, np.ndarray], key: Key) -> np.ndarray:
    return ratio(o[(*key, True)] - o[(*key, False)], o[(*truth(key), True)] - o[(*truth(key), False)])


def odds_ratios(o: dict[tuple, np.ndarray], events: dict[Key, np.ndarray], n_draws: dict[str, int]) -> dict:
    """setting -> design -> outcome -> odds ratio, events, B, planted_kept (module docstring)."""
    out: dict = {}
    for key in events:
        q = {"odds_ratio": quantity(o[(*key, False)]), "events": np.round(events[key] / n_draws[key[0]], 1).tolist()}
        if key != truth(key) and (*truth(key), False) in o:
            q["B"] = quantity(inflation(o, key))
            if key[1] not in PLACES:
                q["planted_kept"] = quantity(planted_kept(o, key), log=False)
        out.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = q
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
        found = {"/".join(k): o.get(setting, {}).get(k[0], {}).get(k[1], {}) for k in (REGISTERED, *REPAIRED)}
        if not all("ci95" in q.get(c, {}) for q in found.values() for c in ("B", "planted_kept")):
            out[setting] = None                  # too few events or blocks for an interval
            continue
        b = found["/".join(REGISTERED)]["B"]
        share = b["log"] / log_h1
        se_share = math.hypot(b["se_log"], share * se_h1) / log_h1
        left, se_left = log_h1 - b["log"], math.hypot(se_h1, b["se_log"])
        limits = [round(math.exp(left + q * se_left), 4) for q in (-Z, Z)]
        out[setting] = {
            "size": {"share_of_ln_H1": round(share, 4), "ci95": [round(share + q * se_share, 4) for q in (-Z, Z)],
                     "H1_over_B": round(math.exp(left), 4), "H1_over_B_ci95": limits,
                     "lower_limit_above_1": limits[0] > 1.0, f"lower_limit_above_{NEGLIGIBLE}": limits[0] > NEGLIGIBLE},
            "repair": {name: {"B": q["B"]["value"], "ci95": q["B"]["ci95"], "verdict": verdict(*q["B"]["ci95"])}
                       for name, q in found.items() if name != "/".join(REGISTERED)},
            "power": {name: {**{c: q["planted_kept"][c] for c in ("value", "ci95")},
                             "inside": EQUAL[0] <= q["planted_kept"]["value"] <= EQUAL[1]}
                      for name, q in found.items()}}
    return out


def analyse(rows: Rows, scenes: pd.DataFrame, weight: np.ndarray, h1: dict, n_draws: dict[str, int], draws: Draws
            ) -> tuple[dict, dict, dict]:
    """(the odds ratios of the scenes with the weights `weight` and what goes with them; the logs(); the records)."""
    records, counts = collect(rows, scenes, weight)
    sums, events = scene_sums(rows, scenes, weight, records)
    o, used = logs(sums, draws), weight > 0
    table = odds_ratios(o, events, n_draws)
    cars = scenes[used].drop_duplicates(["site", "run", "vehicle"])
    counted = {name: {what: dict(zip(rl.GROUPS, np.round(v / n_draws[name], 1).tolist(), strict=True))
                      for what, v in zip(COUNTED, n, strict=True)} for name, n in counts.items()}
    return {"windows": int(used.sum()), "cars": len(cars), "sum_of_weights": round(float(weight.sum()), 1),
            "blocks": {str(k): int(np.unique(b[used]).size) for k, (b, _) in zip(BLOCKS_S, draws, strict=True)},
            "statements": statements(table, h1), "odds_ratios": table, "counts": counted}, o, records


# ---- conditional logits, responses, coverage ----------------------------------------------------------

def logits(rows: Rows, scenes: pd.DataFrame, weight: np.ndarray, records: dict[str, dict], block: np.ndarray
           ) -> tuple[dict, dict]:
    """(by_place, conditional_logit of beside_sdc) by setting and outcome; block: the cluster of every scene."""
    places: dict = {}
    fits: dict = {}
    for name in vantage.SETTINGS:
        curves, found = rl.curves(records[name]), {}
        for _, x in parts(rows, scenes, weight, only=name):      # near rows of the segments with an event
            use = x["near"].to_numpy() & lfl.followers(x, math.inf)
            for outcome, (risk, event, each, _) in outcomes(x, curves).items():
                q = x.assign(event=event, each=each * x["w"])[risk & use]
                q = q[q.groupby("segment")["event"].transform("max").astype(bool)]
                found.setdefault(outcome, []).append(
                    q[["segment", "band", "sdc", "group", "lon", "scene", "event", "each"]])
        for outcome, q in found.items():
            x = pd.concat(q, ignore_index=True)
            if x["event"].sum() < MIN_EVENTS or not np.isfinite(x["each"]).all():
                continue
            x = x.assign(junction=0, unit=block[x["scene"]])
            places.setdefault(name, {})[outcome] = lfl.by_place(x, x["event"].to_numpy(), x["each"].to_numpy())
            x = x[lfl.followers(x, rl.BESIDE)]
            sdc, band = x["sdc"].to_numpy(), x["band"].to_numpy(np.int64)
            segment, event, each, unit = (x[c].to_numpy() for c in ("segment", "event", "each", "unit"))
            t = lfl.table(segment, band + BANDS * sdc, sdc, event, each, unit)
            if t["k"].sum() >= MIN_EVENTS:
                r = lfl.logit(t, [t["kind"] >= BANDS, *lfl.band_columns(t["kind"] % BANDS)], t["unit"])
                v = float(r["cov"][0, 0])
                good = r["converged"] and np.isfinite(v)
                fits.setdefault(name, {})[outcome] = lfl.ratio(float(r["beta"][0]), math.sqrt(v)) if good else None
    return places, fits


def responses(e: pd.DataFrame, scenes: pd.DataFrame, weight: np.ndarray, draws: Draws, share: np.ndarray,
              hypotheses: dict) -> dict:
    """responses (module docstring). e: the table `responses`; share [5]: distances of WOMD's human followers."""
    i = pd.Index(scenes["uid"]).get_indexer(e["uid"])
    e, i = e[i >= 0], i[i >= 0]
    w, ref, lost, k = weight[i], e["sdc"].to_numpy(bool), ~e["found"].to_numpy(bool), len(share)
    cell = np.where(ref, k, np.digitize(e["distance"], DISTANCES))       # human followers by distance, the reference
    out: dict = {"distance_share_in_womd": share.tolist()}
    for name, m in (("human", ~ref), ("reference", ref)):
        out[name] = {"events": int(m.sum()), "share_not_found": number(ratio(w[m] @ lost[m], w[m].sum()))}
    for of in ("seen", "own"):
        for name, hypothesis in HYPOTHESES.items():
            error = (e[f"{of}_{name}"] - e[f"clean_{name}"]).to_numpy(float)
            ok = np.isfinite(error)
            v = np.zeros((len(scenes), 2, k + 1))
            np.add.at(v, (i[ok], 0, cell[ok]), w[ok] * error[ok])
            np.add.at(v, (i[ok], 1, cell[ok]), w[ok])
            total = resampled(v.reshape(len(scenes), -1), draws)
            mean = ratio(total[..., :k + 1], total[..., k + 1:])
            here = np.where(np.isfinite(mean[..., :k]), share, 0.0)      # a band without an event drops out
            human = ratio(np.nansum(mean[..., :k] * here, axis=-1), here.sum(axis=-1))
            reference = mean[..., k] if of == "own" else np.zeros_like(human)
            out.setdefault(of, {})[name] = {
                "n_human_by_distance": np.bincount(cell[ok & ~ref], minlength=k).tolist(),
                "mean_human_by_distance": [number(q) for q in mean[0, 0, :k]],
                "sd_human": number(np.std(error[ok & ~ref])) if (ok & ~ref).any() else None,
                "human": quantity(human, log=False), "n_reference": int((ok & ref).sum()),
                "reference": quantity(reference, log=False), "difference": quantity(reference - human, log=False),
                hypothesis: number(hypotheses[hypothesis]["estimate"])}
    return out


def coverage(scenes: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """(quantiles of the covered distances, m; whether each window belongs to the well covered ones)."""
    both = scenes[["cover_ahead", "cover_behind"]].min(axis=1).to_numpy(float)
    to_100 = float((both >= COVERED_M).mean())
    limit = COVERED_M if to_100 >= 0.5 else float(np.floor(np.median(both)))
    q = {name: np.round(np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95]), 1).tolist()
         for name, d in (("ahead", scenes["cover_ahead"]), ("behind", scenes["cover_behind"]), ("both", both))}
    return {"quantiles_5_25_50_75_95_m": q, "share_covered_to_100_m": round(to_100, 4), "limit_m": limit}, both >= limit


def against_random(alone: dict[tuple, np.ndarray], o: dict[tuple, np.ndarray]) -> dict:
    """random_windows (module docstring) from logs() of the random windows and of the weighted design, over the same
    blocks: pairs [random windows alone, weighted design], and the difference of the two ln OR."""
    out: dict = {}
    for setting in vantage.SETTINGS:
        for key in ((setting, *k) for k in (REGISTERED, *REPAIRED)):
            if all((*k, False) in q for k in (key, truth(key)) for q in (alone, o)):
                b = [quantity(inflation(q, key)) for q in (alone, o)]
                se = [q.get("se_log") for q in b]
                out.setdefault(setting, {})["/".join(key[1:])] = {
                    "odds_ratio": [quantity(q[(*key, False)])["value"] for q in (alone, o)],
                    "difference_of_ln_OR": quantity(alone[(*key, False)] - o[(*key, False)], log=False),
                    "B": [q["value"] for q in b], "se_ln_B": se,
                    "se_ln_B_falls_by_factor": round(se[0] / se[1], 2) if all(se) else None}
    return out


# ---- all results ------------------------------------------------------------------------------------

def read_out(rows: Rows, scenes: pd.DataFrame, answers: pd.DataFrame, hypotheses: dict, calibration: dict,
             n_draws: dict[str, int], dev_site: str) -> dict:
    """All results. `main`: the sites that nobody has looked at in full, or the development site if it is the only one;
    with several sites also the odds ratios of all sites and of each. answers: the table `responses`; hypotheses: those
    of the confirmation part; n_draws: setting -> draws."""
    scenes = scenes.sort_values("uid").reset_index(drop=True)
    unseen = scenes[scenes["site"] != dev_site].reset_index(drop=True)
    first = unseen if len(unseen) else scenes
    h1, weight, draws = hypotheses["H1"], first["weight"].to_numpy(float), resampling(first)
    main, o, records = analyse(rows, first, weight, h1, n_draws, draws)
    main = {"sites": sorted(first["site"].unique()), **main,
            "records": {"womd_development": calibration["still_on_record_in_womd"],
                        **{name: rl.summary(acc) for name, acc in records.items()}}}
    main["by_place"], main["conditional_logit"] = logits(rows, first, weight, records, draws[-1][0])
    if len(answers):
        share = np.array(calibration["human_followers_in_womd"]["share_by_distance"], float)
        main["responses"] = responses(answers, first, weight, draws, share, hypotheses)
    main["coverage"], well = coverage(first)
    main["well_covered_windows"] = analyse(rows, first, weight * well, h1, n_draws, draws)[0]
    alone = analyse(rows, first, first["random"].to_numpy(float), h1, n_draws, draws)[1]
    main["random_windows"] = against_random(alone, o)
    out = {"main": main}
    if len(first) < len(scenes):
        by_site = {name: d.reset_index(drop=True) for name, d in (("all_sites", scenes), *scenes.groupby("site"))}
        out["other_sets"] = {name: analyse(rows, d, d["weight"].to_numpy(float), h1, n_draws, resampling(d))[0]
                             for name, d in by_site.items()}
    return out


def headlines(result: dict) -> dict:
    """What a run prints: the statements, and every B with its interval."""
    main, b = result["main"], {}
    for setting, of in result["main"]["odds_ratios"].items():
        b[setting] = {f"{design}/{outcome}": [q["B"].get(c) for c in ("value", "ci95")]
                      for design, by in of.items() for outcome, q in by.items() if "B" in q}
    return {"windows": main["windows"], "statements": main["statements"], "B": b}
