"""The results of the measurement bench from the tables of scripts/s63_tgsim_bench.py (prereg/EXTERNAL_PLAN.md, section 4).

    read_out(tables, h1, calibration, draws) -> dict

Odds ratios (ESTIMATORS): Mantel-Haenszel, cut-ins ahead of the reference against cut-ins ahead of other vehicles, within the
strata of H1 (scene x lag-gap band x cutter-speed band).
    registered              all rows of H1, every cut-in counts once: H1 as registered
    near                    the near rows (womdcut/record_loss.py)
    near_weighted           the near rows, every recorded cut-in counts 1 / S times; the curves S by cell come from all scenes and
                            draws of the setting, each scene with its weight
    distance, near_distance, near_weighted_distance     the same within bands of the cutter's distance from the reference as well
Every scene enters with its weight (womdcut/window_design.py); its sums are first averaged over the draws of the random parts.

Inflation B = OR(setting, estimator) / OR(complete, the same rows without weights): near and near_weighted are divided by near of
`complete`, registered by registered, so that a change of the rows alone does not count as an effect of the viewpoint.
`profile` has no view: a cut-in of `complete` counts in proportion to WOMD's cut-in rate at the cutter's distance (profile in the
calibration file), as if all of the change of that rate with distance were lost records.

Planted effect: a lane change whose follower in `complete` is not the reference counts 1 / PLANTED in every setting, which
multiplies the true odds ratio by PLANTED. share_kept = [ln OR(planted) - ln OR] in the setting / the same in `complete`.

Uncertainty: bootstrap over blocks (site, run, L seconds of the window's start), N_BOOT draws, the same for all quantities, for each
L in BLOCKS_S; a quantity is reported with the L that gives its logarithm (share_kept: itself) the largest standard error. ci95 is
estimate +- 1.96 SE on that scale, `percentile` the interval of the draws. The curves S are taken as given. mc_error: standard
error of ln OR from having only `draws` draws of the random parts.

Statements (settings STATED), evaluated literally from ci95:
    size     ln B(registered) / ln OR(H1), and H1 / B with its 95% interval, B and H1 (confirmation part) being independent
    repair   the interval of B(near_weighted) lies inside EQUAL: the correction removes the viewpoint's inflation; else, if it holds
             1: not decided; else: the correction does not repair it
    power    share_kept lies in EQUAL for registered and for near_weighted

still_on_record, checks: as in womdcut/record_loss.py, checks without weights over all draws (n counts every draw); beside them the
numbers of WOMD's development subset. counts: weighted sums, a mean over the draws. cut_ins: what becomes of the clean cut-ins of H1
(STATES of the script), shares of the weighted clean ones. vehicle_steps_lost: shares of the vehicle-steps within the range.
responses: error of the followers' measures, from the setting's track minus from the clean one, at the clean times (seen) and at
the setting's own times of the lane change (own). Human followers: mean at the distances of WOMD's human followers; the reference as
follower: its own track is exact, so only the times can be wrong. difference = mean error of the reference - that of the human
followers: the difference "SDC - human" that measurement alone creates.
coverage: how far ahead and behind the reference TGSIM shows vehicles at every step (tgsim.cover); the main results again for the
windows covered to COVERED_M both ways, or to the largest distance that at least half of the windows reach.
random_windows: the same results from the random windows alone, each with weight 1, against the weighted design.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from womdcut import record_loss as rl
from womdcut import vantage

PLANTED = 1.67
EQUAL = (0.90, 1.10)
NEGLIGIBLE = 1.25
STATED = ("womd", "published")
STATED_ESTIMATORS = ("registered", "near_weighted")
BLOCKS_S = (60, 120, 180)
N_BOOT = 2000
SEED = 20261221
COVERED_M = 100.0
KINDS = ("other", "ref")
Z = 1.959964


@dataclass(frozen=True)
class Estimator:
    near: bool
    weighted: bool
    keys: tuple[str, ...]
    against: str                  # the estimator of `complete` that B divides by


ESTIMATORS = {"registered": Estimator(False, False, (), "registered"), "distance": Estimator(False, False, ("db",), "distance"),
              "near": Estimator(True, False, (), "near"), "near_distance": Estimator(True, False, ("db",), "near_distance"),
              "near_weighted": Estimator(True, True, (), "near"), "near_weighted_distance": Estimator(True, True, ("db",), "near_distance")}
SETTINGS = (*vantage.SETTINGS, "profile")
NAMES = tuple(ESTIMATORS)
OUTCOMES = ("as_seen", "planted")


# ---- sums per scene -------------------------------------------------------------------------------

def record_counts(ends: pd.DataFrame, weight: pd.Series) -> dict[str, np.ndarray]:
    """setting -> [CELLS, 2, N + 1] counts of rl.counts over the scenes of `weight` (uid -> weight), each scene weighted."""
    out = {name: np.zeros((rl.CELLS, 2, rl.N + 1)) for name in vantage.SETTINGS}
    e = ends[ends["uid"].isin(weight.index)]
    for name, q in e.groupby("setting"):
        np.add.at(out[name], (q["cell"], q["lost"], q["k"]), q["n"] * weight.loc[q["uid"]].to_numpy())
    return out


def share_by_distance(profile: dict, distance: np.ndarray) -> np.ndarray:
    """The factor of the setting `profile` at a distance (m) of the cutter from the reference: WOMD's cut-in rate there relative to
    that of the band with the highest rate (at most 1; a common factor does not change an odds ratio)."""
    rate = np.array(profile["relative_to_the_nearest"], float)
    return (rate / rate.max())[np.digitize(distance, profile["band_limits_m"])]


def scene_sums(t: dict[str, pd.DataFrame], uids: np.ndarray, curves: dict[str, np.ndarray], profile: dict, draws: int) -> np.ndarray:
    """[scenes, draws, settings, estimators, OUTCOMES, 2] Mantel-Haenszel numerators and denominators of the scenes `uids`, without
    their weights. A setting without random parts has the same sums in every draw; NaN where an estimator is not defined."""
    out = np.zeros((uids.size, draws, len(SETTINGS), len(ESTIMATORS), 2, 2))
    place = pd.Series(np.arange(uids.size), index=uids)
    moves, strata = (d[d["uid"].isin(uids)] for d in (t["moves"], t["strata"]))
    moves = moves[moves["y"] == 1]
    for i, name in enumerate(SETTINGS):
        source = "complete" if name == "profile" else name
        c, r = moves[moves["setting"] == source], strata[strata["setting"] == source]
        x = pd.concat([c.assign(n=1.0), r.assign(y=0, need=np.nan, cell=-1, ahead_of_ref=False)], ignore_index=True)
        x["uid"] = place.loc[x["uid"]].to_numpy() * draws + x["draw"].to_numpy()
        counted = x["y"].to_numpy(float)
        if name == "profile":
            counted = np.where(counted == 1, share_by_distance(profile, x["sdc_dist"].to_numpy(float)), 0.0)
        for j, e in enumerate(ESTIMATORS.values()):
            if name == "profile" and e.weighted:
                out[:, :, i, j] = np.nan
                continue
            use = x["near"].to_numpy(bool) if e.near else np.ones(len(x), dtype=bool)
            q, w = x[use], x["n"].to_numpy(float)[use]
            if e.weighted:
                w = w * rl.cut_in_weights(q["y"].to_numpy(), q["need"].to_numpy(float), q["cell"].to_numpy(int), curves[name])
            for k, planted in enumerate((1.0, 1.0 / PLANTED)):
                p = rl.segment_sums(q.assign(y=counted[use] * np.where(q["ahead_of_ref"], 1.0, planted)), w, e.keys)
                code = p["uid"].astype(int)
                out[code // draws, code % draws, i, j, k, 0] = p["num"]
                out[code // draws, code % draws, i, j, k, 1] = p["den"]
        if source not in vantage.SETTINGS or not vantage.SETTINGS[source].random:
            out[:, 1:, i] = out[:, :1, i]
    return out


# ---- bootstrap ------------------------------------------------------------------------------------

def blocks(scenes: pd.DataFrame, length_s: float) -> np.ndarray:
    """Number of the block of each scene: site, run and length_s of the window's start."""
    return scenes.groupby(["site", "run", np.floor(scenes["t0"] / length_s)], sort=True).ngroup().to_numpy()


def resampled(values: np.ndarray, block: np.ndarray) -> np.ndarray:
    """[N_BOOT, ...] sums of `values` [n, ...] over blocks drawn with replacement. The draws depend only on the number of blocks, so
    that quantities of the same blocks are paired."""
    n = int(block.max()) + 1
    per = np.zeros((n, *values.shape[1:]))
    np.add.at(per, block, values)
    m = np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=N_BOOT)
    return np.tensordot(m, per, axes=(1, 0))


def _round(v: float, digits: int = 4) -> float | None:
    return round(float(v), digits) if np.isfinite(v) else None


def quantity(value: float, draws: dict[int, np.ndarray], log: bool = True) -> dict:
    """An estimate with its standard error and intervals; value and draws on the scale of the errors, which is the logarithm of what is
    reported if `log`. The block length with the largest standard error is taken and named."""
    back = np.exp if log else np.asarray
    se = {length: float(np.std(d[np.isfinite(d)], ddof=1)) if np.isfinite(d).sum() > 1 else math.nan for length, d in draws.items()}
    known = {k: v for k, v in se.items() if np.isfinite(v)}
    if not np.isfinite(value) or not known:
        return {"value": _round(back(value))}
    length = max(known, key=known.get)
    d = draws[length][np.isfinite(draws[length])]
    return {"value": _round(back(value)), **({"log": _round(value, 5)} if log else {}), "se_log" if log else "se": _round(se[length], 5),
            "ci95": [_round(back(value + q * se[length])) for q in (-Z, Z)], "percentile": [_round(back(q)) for q in np.percentile(d, [2.5, 97.5])],
            "block_s": length, "unusable_draws": int(N_BOOT - d.size)}


def log_ratio(sums: np.ndarray) -> np.ndarray:
    """ln(num / den) along the last axis, NaN where one of them is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(sums[..., 0] / sums[..., 1])
    return np.where(np.isfinite(v), v, np.nan)


def inflation_of(log_or: np.ndarray) -> np.ndarray:
    """ln B [..., settings, estimators] from ln OR of the same shape: against the estimator of `complete` that each names."""
    return log_or - log_or[..., [SETTINGS.index("complete")], [NAMES.index(e.against) for e in ESTIMATORS.values()]][..., None, :]


def kept_of(log_or: np.ndarray) -> np.ndarray:
    """share_kept [..., settings, estimators] from ln OR [..., settings, estimators, OUTCOMES]."""
    gain = log_or[..., 1] - log_or[..., 0]
    return gain / gain[..., [SETTINGS.index("complete")], [NAMES.index(e.against) for e in ESTIMATORS.values()]][..., None, :]


# ---- one set of scenes ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Ratios:
    """The odds ratios of one set of scenes with their bootstrap draws."""

    estimate: np.ndarray            # [settings, estimators, OUTCOMES] ln OR
    draws: dict[int, np.ndarray]    # block length -> [N_BOOT, settings, estimators, OUTCOMES] ln OR
    by_draw: np.ndarray             # [draws, settings, estimators] ln OR with one draw of the random parts


def ratios(t: dict[str, pd.DataFrame], scenes: pd.DataFrame, weight: np.ndarray, profile: dict, draws: int) -> tuple[Ratios, dict[str, np.ndarray]]:
    """(odds ratios, record_counts) of the scenes with the weights `weight`; a scene with weight 0 adds nothing but is a part of its
    block."""
    used = weight > 0
    uids = scenes["uid"].to_numpy()[used]
    counts = record_counts(t["ends"], pd.Series(weight[used], index=uids))
    sums = scene_sums(t, uids, {name: np.stack([rl.curve(q) for q in n]) for name, n in counts.items()}, profile, draws)
    weighted = np.zeros((len(scenes), *sums.shape[1:]))
    weighted[used] = sums * weight[used][:, None, None, None, None, None]
    scene = weighted.mean(axis=1)
    return Ratios(log_ratio(scene.sum(axis=0)), {length: log_ratio(resampled(scene, blocks(scenes, length))) for length in BLOCKS_S},
                  log_ratio(weighted.sum(axis=0))[..., 0]), counts


def odds_ratios(r: Ratios) -> dict:
    """setting -> estimator -> odds ratio, B, share_kept (module docstring)."""
    b, kept = inflation_of(r.estimate[..., 0]), kept_of(r.estimate)
    b_draws, kept_draws = {k: inflation_of(d[..., 0]) for k, d in r.draws.items()}, {k: kept_of(d) for k, d in r.draws.items()}
    out: dict = {}
    for i, setting in enumerate(SETTINGS):
        for j, name in enumerate(NAMES):
            if not np.isfinite(r.estimate[i, j, 0]):
                continue
            q = {"odds_ratio": quantity(r.estimate[i, j, 0], {k: d[:, i, j, 0] for k, d in r.draws.items()})}
            if not (setting == "complete" and ESTIMATORS[name].against == name):
                q["B"] = quantity(b[i, j], {k: d[:, i, j] for k, d in b_draws.items()})
                if setting != "profile":
                    q["share_kept"] = quantity(kept[i, j], {k: d[:, i, j] for k, d in kept_draws.items()}, log=False)
            if setting in vantage.SETTINGS and vantage.SETTINGS[setting].random:
                q["mc_error"] = _round(np.std(r.by_draw[:, i, j], ddof=1) / math.sqrt(len(r.by_draw)), 5)
            out.setdefault(setting, {})[name] = q
    return out


def statements(o: dict, h1: dict) -> dict:
    """The statements of the plan (module docstring)."""
    out = {}
    log_h1, se_h1 = float(h1["estimate"]), float(h1["se"])
    for setting in STATED:
        used = [q for name in STATED_ESTIMATORS for q in (o.get(setting, {}).get(name, {}).get(c, {}) for c in ("B", "share_kept"))]
        if not all("ci95" in q for q in used):
            out[setting] = None                                  # too few cut-ins or blocks for an interval
            continue
        b, repaired = o[setting]["registered"]["B"], o[setting]["near_weighted"]["B"]
        share = b["log"] / log_h1
        se_share = math.hypot(b["se_log"], share * se_h1) / log_h1
        left, se_left = log_h1 - b["log"], math.hypot(se_h1, b["se_log"])
        limit = [round(math.exp(left + q * se_left), 4) for q in (-Z, Z)]
        lo, hi = repaired["ci95"]
        kept = {name: o[setting][name]["share_kept"] for name in STATED_ESTIMATORS}
        out[setting] = {
            "size": {"share_of_ln_H1": round(share, 4), "ci95": [round(share + q * se_share, 4) for q in (-Z, Z)], "H1_over_B": round(math.exp(left), 4),
                     "H1_over_B_ci95": limit, "lower_limit_above_1": limit[0] > 1.0, f"lower_limit_above_{NEGLIGIBLE}": limit[0] > NEGLIGIBLE},
            "repair": {"B_near_weighted": repaired["value"], "ci95": [lo, hi],
                       "verdict": "the correction removes the viewpoint's inflation" if EQUAL[0] <= lo and hi <= EQUAL[1] else
                       "not decided" if lo <= 1.0 <= hi else "the correction does not repair it"},
            "power": {name: {"share_kept": q["value"], "ci95": q["ci95"], "inside": EQUAL[0] <= q["value"] <= EQUAL[1]} for name, q in kept.items()}}
    return out


def records(counts: dict[str, np.ndarray], moves: pd.DataFrame) -> tuple[dict, dict]:
    """(still_on_record, checks) by setting: shares of the cutters of rows with a human follower that drives with the reference still
    on record after rl.SHOWN_S, by band of the expected distance; and rl.checks."""
    g = rl.GROUPS.index("human_with_sdc") * len(rl.DISTANCES)
    shown, checked = {}, {}
    for name, n in counts.items():
        cells = {"near": n[g:g + len(rl.DISTANCES) - 1].sum(axis=0), **{d: n[g + k] for k, d in enumerate(rl.DISTANCES)}}
        shown[name] = {d: [round(float(v), 4) for v in rl.at(rl.curve(q), np.array(rl.SHOWN_S, float))] if q[0].any() else None for d, q in cells.items()}
        curves = np.stack([rl.curve(q) for q in n])
        m = moves[(moves["setting"] == name) & moves["near"].astype(bool)]
        checked[name] = {what: {k: v for k, v in rl.checks(m[keep], since, curves).items() if k != "human_other_direction"}
                         for what, since, keep in (("after_touching_the_line", "touch", np.isfinite(m["touch"])), ("after_the_cut_in", "need", m["y"] == 1))}
    return shown, checked


def per_setting(d: pd.DataFrame, weight: pd.Series, columns: list[str], keys: list[str], draws: int) -> pd.DataFrame:
    """Weighted sums over the scenes of `columns` by setting and keys, a mean over the draws of settings with random parts."""
    x = d[d["uid"].isin(weight.index)]
    x = x.assign(**{c: x[c].to_numpy(float) * weight.loc[x["uid"]].to_numpy() for c in columns}).groupby(["setting", *keys])[columns].sum()
    many = [draws if vantage.SETTINGS[s].random else 1 for s in x.index.get_level_values(0)]
    return x.div(many, axis=0)


def tables_of_counts(t: dict[str, pd.DataFrame], weight: pd.Series, draws: int) -> dict:
    """counts, cut_ins and vehicle_steps_lost (module docstring), lists over the distance bands."""
    n = per_setting(t["counts"], weight, ["rows", "near_rows", "cut_ins", "other_direction"], ["sdc", "db"], draws)
    s = per_setting(t["cut_ins"].assign(n=1.0), weight, ["n"], ["sdc", "state", "db"], draws)["n"] if len(t["cut_ins"]) else pd.Series(dtype=float)
    v = per_setting(t["losses"], weight, ["in_range", "absent", "occluded", "lost"], ["band"], draws)
    counts, fate, steps = {}, {}, {}
    for name in vantage.SETTINGS:
        counts[name] = {f"{c}_{kind}": [round(float(n[c].get((name, k, b), 0.0)), 1) for b in range(4)] for c in n for k, kind in enumerate(KINDS)}
        steps[name] = {c: [round(float(v.loc[(name, b), c] / v.loc[(name, b), "in_range"]), 4) for b in range(5)] for c in ("absent", "occluded", "lost")}
        if name == "complete" or s.empty or name not in s.index.get_level_values(0):
            continue
        for k, kind in enumerate(KINDS):
            q = s.loc[name].xs(k, level="sdc").unstack("db", fill_value=0.0).reindex(columns=range(4), fill_value=0.0) if k in s.loc[name].index.get_level_values("sdc") else pd.DataFrame()
            clean = q[~q.index.str.startswith("gained")].sum() if len(q) else pd.Series(0.0, index=range(4))
            total = float(clean.sum())
            fate.setdefault(name, {})[kind] = {"clean_cut_ins_by_band": clean.round(1).tolist(), "share": {k2: _round(r.sum() / total) if total else None for k2, r in q.iterrows()},
                                               "lost_by_band": [_round(sum(q.loc[z, b] for z in ("not_a_row", "not_found") if z in q.index) / clean[b]) if clean[b] else None for b in range(4)]}
    return {"counts": counts, "cut_ins": fate, "vehicle_steps_lost": steps}


def means_by_cell(sums: np.ndarray) -> np.ndarray:
    """[..., 6] means from the sums [..., 12] of value x weight and of the weights of 6 cells, NaN for an empty cell."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return sums[..., :6] / sums[..., 6:]


def at_shares(mean: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The mean over the first five cells with the shares of the distances in WOMD; a cell without an event drops out."""
    here = np.where(np.isfinite(mean[..., :5]), share, 0.0)
    with np.errstate(invalid="ignore"):
        return np.nansum(mean[..., :5] * here, axis=-1) / here.sum(axis=-1)


def responses(e: pd.DataFrame, scenes: pd.DataFrame, weight: np.ndarray, share: np.ndarray) -> dict:
    """responses (module docstring). share [5]: distances of WOMD's human followers."""
    out: dict = {"distance_share_in_womd": [round(float(v), 4) for v in share]}
    at = pd.Series(np.arange(len(scenes)), index=scenes["uid"])
    e = e[e["uid"].isin(scenes["uid"])]
    block = {length: blocks(scenes, length) for length in BLOCKS_S}
    for name, x in e.groupby("setting"):
        i = at.loc[x["uid"]].to_numpy()
        w, ref = weight[i], x["sdc"].to_numpy(int) == 1
        cell = np.where(ref, 5, np.digitize(x["distance"], (15.0, 30.0, 45.0, 60.0)))        # 0-4 human followers by distance, 5 the reference
        q: dict = {"events": {"human": int((~ref).sum()), "reference": int(ref.sum())},
                   "not_found": {k: _round(np.average(~x["found"].to_numpy(bool)[m], weights=w[m])) if m.any() else None for k, m in (("human", ~ref), ("reference", ref))},
                   "time_errors_s": {c: {k: {"mean": _round(np.average(v[m], weights=w[m])), "sd": _round(math.sqrt(np.cov(v[m], aweights=w[m])))}
                                         for k, m in (("human", ~ref & np.isfinite(v)), ("reference", ref & np.isfinite(v))) if m.sum() > 1}
                                     for c in ("t_on_error", "t_x_error") for v in (x[c].to_numpy(float),)}}
        for of in ("seen", "own"):
            for m in (c.removeprefix("clean_") for c in x.columns if c.startswith("clean_")):
                err = (x[f"{of}_{m}"] - x[f"clean_{m}"]).to_numpy(float)
                ok = np.isfinite(err)
                one = np.zeros((ok.sum(), 6))
                one[np.arange(ok.sum()), cell[ok]] = w[ok]
                values = np.concatenate([one * err[ok, None], one], axis=1)
                total, dr = values.sum(axis=0), {length: resampled(np.concatenate([values, np.zeros((1, 12))]), np.append(b[i][ok], b.max())) for length, b in block.items()}
                mean, means = means_by_cell(total), {length: means_by_cell(d) for length, d in dr.items()}
                human, humans = at_shares(mean, share), {length: at_shares(d, share) for length, d in means.items()}
                ref_mean, ref_means = (mean[5], {length: d[:, 5] for length, d in means.items()}) if of == "own" else (0.0, dict.fromkeys(BLOCKS_S, 0.0))
                q.setdefault(of, {})[m] = {"n_by_distance": (one[:, :5] > 0).sum(axis=0).tolist(), "n_reference": int((one[:, 5] > 0).sum()),
                                           "mean_error_by_distance": [_round(v) for v in mean[:5]], "human": quantity(human, humans, log=False),
                                           **({"reference": quantity(ref_mean, ref_means, log=False)} if of == "own" else {}),
                                           "difference": quantity(ref_mean - human, {length: ref_means[length] - humans[length] for length in BLOCKS_S}, log=False)}
        out[name] = q
    return out


def analyse(t: dict[str, pd.DataFrame], scenes: pd.DataFrame, h1: dict, calibration: dict, draws: int, weight: np.ndarray | None = None, full: bool = True) -> dict:
    """The results of one set of scenes. weight: their weights if not the design's; full: everything, not only the odds ratios."""
    w = scenes["weight"].to_numpy(float) if weight is None else weight
    of = pd.Series(w, index=scenes["uid"])
    r, counts = ratios(t, scenes, w, calibration["profile"], draws)
    o = odds_ratios(r)
    out = {"scenes": len(scenes), "sum_of_weights": round(float(w.sum()), 1), "blocks": {str(k): int(blocks(scenes, k).max()) + 1 for k in BLOCKS_S},
           "statements": statements(o, h1), "odds_ratios": o}
    if full:
        inside = t["moves"][t["moves"]["uid"].isin(scenes["uid"])]
        shown, checked = records(counts, inside)
        out |= {"still_on_record": {"seconds": list(rl.SHOWN_S), "womd": calibration["still_on_record_in_womd"]["human_with_sdc"], **shown},
                "checks": {"womd": calibration["still_on_record_in_womd"]["checks"], **checked}, **tables_of_counts(t, of, draws),
                "responses": responses(t["responses"], scenes, w, np.array(calibration["human_followers_in_womd"]["share_by_distance"], float)) if len(t["responses"]) else {}}
    return out


def random_windows(t: dict[str, pd.DataFrame], scenes: pd.DataFrame, h1: dict, calibration: dict, draws: int, main: dict) -> dict:
    """The random windows alone beside the weighted design: odds ratios, B and by what factor the design lowers the standard error; and the
    difference of ln OR between the two in units of its standard error (paired bootstrap, the larger over the block lengths)."""
    only = scenes[scenes["random"]].reset_index(drop=True)
    alone = analyse(t, only, h1, calibration, draws, weight=np.ones(len(only)), full=False)
    out: dict = {"scenes": len(only)}
    both = [ratios(t, scenes, scenes[c].to_numpy(float), calibration["profile"], draws)[0] for c in ("random", "weight")]
    for i, setting in enumerate(SETTINGS):
        for j, name in enumerate(NAMES):
            if name not in STATED_ESTIMATORS and name != "near" or name not in alone["odds_ratios"].get(setting, {}):
                continue
            a, b = alone["odds_ratios"][setting][name], main["odds_ratios"][setting][name]
            gap = both[0].estimate[i, j, 0] - both[1].estimate[i, j, 0]
            with np.errstate(invalid="ignore"):
                se = max(np.nanstd(both[0].draws[k][:, i, j, 0] - both[1].draws[k][:, i, j, 0], ddof=1) for k in BLOCKS_S)
            q = {"odds_ratio": [a["odds_ratio"]["value"], b["odds_ratio"]["value"]], "se_log_odds_ratio": [a["odds_ratio"]["se_log"], b["odds_ratio"]["se_log"]],
                 "difference_of_logs": _round(gap), "se_of_the_difference": _round(se)}
            if "B" in a:
                q |= {"B": [a["B"]["value"], b["B"]["value"]], "se_log_B": [a["B"]["se_log"], b["B"]["se_log"]], "se_log_B_falls_by_factor": _round(a["B"]["se_log"] / b["B"]["se_log"], 2)}
            out.setdefault(setting, {})[name] = q
    return out


def coverage(scenes: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """(quantiles of the covered distances, m; whether each window belongs to the well covered ones)."""
    both = scenes[["cover_ahead", "cover_behind"]].min(axis=1).to_numpy(float)
    limit = COVERED_M if (both >= COVERED_M).mean() >= 0.5 else float(np.floor(np.median(both)))
    q = {name: [round(float(v), 1) for v in np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])]
         for name, d in (("ahead", scenes["cover_ahead"]), ("behind", scenes["cover_behind"]), ("both", both))}
    return {"quantiles_5_25_50_75_95_m": q, "share_covered_to_100_m": round(float((both >= COVERED_M).mean()), 4), "limit_m": limit}, both >= limit


def read_out(t: dict[str, pd.DataFrame], h1: dict, calibration: dict, draws: int, dev_site: str) -> dict:
    """All results. With one site (a development run) everything about it; with several, the primary set (all sites but the development
    site) in full, all sites together, and each site."""
    scenes = t["scenes"].sort_values("uid").reset_index(drop=True)
    unseen = scenes[scenes["site"] != dev_site].reset_index(drop=True)
    first = scenes if unseen.empty else unseen
    out = {"main": {"sites": sorted(first["site"].unique()), **analyse(t, first, h1, calibration, draws)}}
    out["main"]["coverage"], well = coverage(first)
    out["main"]["well_covered_windows"] = analyse(t, first[well].reset_index(drop=True), h1, calibration, draws, full=False)
    out["main"]["random_windows"] = random_windows(t, first, h1, calibration, draws, out["main"])
    if len(first) < len(scenes):
        out["all_sites"] = analyse(t, scenes, h1, calibration, draws)
        out["by_site"] = {site: analyse(t, g.reset_index(drop=True), h1, calibration, draws, full=False) for site, g in scenes.groupby("site")}
    out["seconds_per_scene"] = {"mean": round(float(scenes["seconds"].mean()), 2), "p95": round(float(scenes["seconds"].quantile(0.95)), 2)}
    return out


def headlines(result: dict) -> dict:
    """What a run prints: the statements, and B with its standard error for every setting and estimator."""
    return {k: {"scenes": v["scenes"], "statements": v["statements"], "B": {s: {e: [q["B"]["value"], q["B"]["se_log"], q["B"]["ci95"]] for e, q in d.items() if "B" in q and "ci95" in q["B"]}
                                                                          for s, d in v["odds_ratios"].items()}} for k, v in result.items() if k in ("main", "all_sites")}
