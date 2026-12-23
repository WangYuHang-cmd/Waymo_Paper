"""Do the estimators of deviation D4 find a known odds ratio? Cut-ins drawn on the real rows of the development subset.

Deviation D4 compares the rows of one instant (conditional logit) and not, as H1 does, all rows of a segment (Mantel-Haenszel
within segment x bands), because a cut-in changes the rows that follow it. This script says by how much that matters, and what
the loss of records alone does to H1. Development subset only.

COMPARISONS   beside_sdc: the near rows of the SDC and of the human followers beside it (womdcut.like_for_like);
              all_followers: the rows of H1. Each on all rows and outside junctions.
simulation    The rows are the exposures. A cut-in starts at a row with a probability that depends on the bands of lag gap and
              cutter speed (GAP_EFFECT, SPEED_EFFECT), on its segment and its cutter (log-normal factors, sd FRAILTY) and, ahead of
              the SDC, on the odds ratio put in; at the mean rate of the data. It needs as long as a real one drawn at random and
              counts if the segment lasts that long. Records do not end here. What happens to the rows afterwards (AFTER):
                as_recorded   none of its cutter until the cut-in is complete; from then on its rows with the same kind of
                              follower stay with probability `stay`, become rows of the other kind with probability `turn`, or
                              go. Both are measured here (`aftermath`): the rows of real cutters after their cut-in, against rows
                              without one of the same kind, band and time left in the segment (CONTROLS per cut-in).
                others_too    the same, and once the cut-in is across the line the cutters farther ahead of the same follower
                              have the new vehicle behind them instead: a human follower, beside the SDC or not.
                gone          no row of the cutter after the cut-in.
                unchanged     the rows stay as they are.
              large_samples: error of the log odds ratio over all draws, with its Monte Carlo standard error from PARTS parts of them,
              and the factor exp(error). studies: STUDIES samples of the size of the confirmation part (SIZE times the development
              subset): the spread of the estimates, their mean standard error, and the shares of the 95% intervals that hold the
              value put in, that lie above it and below it. Standard error of Mantel-Haenszel: linearised, over segments.
records_alone The value of each estimator were cut-ins equally likely ahead of both kinds of follower and a cut-in counted when the
              record of its cutter, as it is, lasts as long as real cut-ins need: expected counts, no draws. The same for the
              control of the lane (like_for_like.lane_control: human followers in the SDC's lane against those in other lanes).

    python scripts/s52_estimator_simulation.py            # results/dev/estimator_simulation.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import clogit, sample
from womdcut import like_for_like as lfl

GAP_EFFECT, SPEED_EFFECT = (0.0, 0.45, 0.75, 0.95, 0.90), (0.0, 0.25, 0.25)      # log scale; about those of the development cut-ins
FRAILTY = 1.0
CONTROLS = 20
SIZE = 5.7               # cut-ins on the rows of H1, confirmation part over development subset
STUDIES, PARTS = 500, 10
COMPARISONS = {"beside_sdc": 600, "all_followers": 120}                          # draws of the development subset
AFTER = {"as_recorded": (1.0, 1.25, 1.67), "others_too": (1.0, 1.67), "gone": (1.0,), "unchanged": (1.0, 1.67)}      # odds ratios put in
ONLY_BESIDE = ("gone", "unchanged")
ESTIMATORS = ("conditional_logit", "mantel_haenszel")
COLUMNS = {"segment": np.int32, "cutter": np.int32, "follower": np.int32, "step": np.int32, "band": np.int8, "sdc": np.int8, "y": np.int8,
           "junction": np.int8, "beside": np.int8, "lane": np.int8, "lag_gap": np.float32, "lon": np.float32, "left": np.float32,
           "seg_left": np.float32, "need": np.float32}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load() -> pd.DataFrame:
    """The rows of H1 (COLUMNS), sorted by segment, cutter and time. beside: the rows of the comparison `beside_sdc`; lane: 1 and 0
    in the control of the lane, for followers in the SDC's lane and in others, -1 elsewhere."""
    s46 = _script("s46_dev_cutin_checks")
    paths, filters = s46.s45._paths()
    out, base = [], {"segment": 0, "cutter": 0, "follower": 0}
    for path, d in zip(paths, s46.s45.parts(), strict=True):
        h1 = d[(d["sdc_dist"] <= 60) & (d["mining"] == "neither")]
        raw, att, rec = s46.companions(path, filters)
        x = s46.alike(h1, raw, att, rec, s46.lane_changes(path))
        code = {"segment": pd.factorize(x["uid"])[0], "cutter": pd.MultiIndex.from_arrays([x["uid"], x["cutter_id"]]).factorize()[0],
                "follower": pd.MultiIndex.from_arrays([x["uid"], h1["follower_id"]]).factorize()[0]}
        beside, x = x["near"].to_numpy(bool) & lfl.followers(x, "beside_sdc"), x.reset_index(drop=True)
        lane = lfl.lane_control(x[x["near"].to_numpy(bool)])["sdc"].reindex(x.index, fill_value=-1)
        x = x.assign(**{k: v + base[k] for k, v in code.items()}, step=np.rint(x["t"] * 10), band=x["gb"] * lfl.SPEEDS + x["vb"], beside=beside,
                     lane=lane)
        base = {k: base[k] + int(v.max(initial=-1)) + 1 for k, v in code.items()}
        out.append(pd.DataFrame({k: x[k].to_numpy().astype(t) for k, t in COLUMNS.items()}))
    return pd.concat(out, ignore_index=True).sort_values(["segment", "cutter", "step"], kind="stable", ignore_index=True)


def aftermath(x: pd.DataFrame, rng: np.random.Generator) -> dict:
    """What a real cut-in does to the later rows of its cutter, by kind of its follower (sdc 1, 0): `stay` and `turn`."""
    key = x["cutter"].to_numpy(np.int64) * 10_000 + x["step"].to_numpy()
    last = np.append(np.flatnonzero(np.diff(x["cutter"].to_numpy())) + 1, len(x))[np.cumsum(np.r_[0, np.diff(x["cutter"].to_numpy()) != 0])]
    total = np.r_[0, np.cumsum(x["sdc"].to_numpy(np.int64))]
    y, sdc, need, left = (x[k].to_numpy() for k in ("y", "sdc", "need", "left"))
    cell = x["band"].to_numpy(np.int64) * 100 + np.rint(x["seg_left"].to_numpy()).astype(np.int64)
    without = (y == 0) & ~np.isin(x["cutter"].to_numpy(), x["cutter"].to_numpy()[y == 1])

    def later(i: np.ndarray, wait: np.ndarray) -> np.ndarray:
        """[rows i, kind 0 / 1]: rows of the same cutter `wait` s or more after row i."""
        a = np.minimum(np.searchsorted(key, key[i] + np.ceil(wait * 10 - 1e-6).astype(np.int64)), last[i])
        ahead = total[last[i]] - total[a]
        return np.stack([last[i] - a - ahead, ahead], axis=1)

    out = {}
    for kind in (1, 0):
        pool = np.flatnonzero(without & (sdc == kind))
        pool = pool[np.argsort(cell[pool], kind="stable")]
        cases, controls = [], []
        for i in np.flatnonzero((y == 1) & (sdc == kind)):
            c = pool[slice(*np.searchsorted(cell[pool], [cell[i], cell[i] + 1]))]
            c = c[left[c] >= need[i]]
            if len(c):
                cases.append(i)
                controls.append(rng.choice(c, CONTROLS))
        cases, controls = np.array(cases), np.array(controls)
        a, b = later(cases, need[cases]).mean(axis=0), later(controls.ravel(), np.repeat(need[cases], CONTROLS)).mean(axis=0)
        out[kind] = {"cut_ins": len(cases), "stay": float(min(a[kind] / b[kind], 1.0)),
                     "turn": float(np.clip((a[1 - kind] - b[1 - kind]) / b[kind], 0.0, 1.0 - min(a[kind] / b[kind], 1.0)))}
    return out


def draw(x: dict[str, np.ndarray], needs: np.ndarray, odds_ratio: float, after: str, change: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One draw of cut-ins on the rows x (sorted as load()): segment, step, band, sdc and y of the rows that remain, of the
    segments with a cut-in."""
    factor = np.exp(rng.normal(0, FRAILTY, x["segments"])[x["segment"]] + rng.normal(0, FRAILTY, x["cutters"])[x["cutter"]])
    p, u = x["rate"] * factor, rng.random(len(factor))
    need = needs[rng.integers(len(needs), size=len(u))]
    fits = x["seg_left"] >= need
    y = (u < p * np.where(x["sdc"] == 1, odds_ratio, 1.0)) & fits
    hit = np.zeros(x["segments"], dtype=bool)
    hit[x["segment"][y]] = True
    i = np.flatnonzero(hit[x["segment"]])
    seg, cut, step, sdc, y, u, p, need, fits = (v[i] for v in (x["segment"], x["cutter"], x["step"], x["sdc"].astype(np.int64), y, u, p, need, fits))
    keep, now = np.ones(len(i), dtype=bool), sdc.copy()
    if after != "unchanged":
        h = np.flatnonzero(y)
        h = h[np.r_[True, np.diff(cut[h]) != 0]] if h.size else h                                       # the first cut-in of each cutter
        code, own = np.unique(cut, return_inverse=True)
        first = np.full(len(code), -1)
        first[own[h]] = h
        f = first[own]
        wait = np.where(f >= 0, step - step[f], -1)
        done = 10.0 * need[f]
        if after == "gone":
            keep = ~(wait > 0)
        else:
            keep = ~((wait > 0) & (wait < done))
            a = rng.random(len(code))[own]
            stay, turn = (np.where(sdc[f] == 1, change[1][k], change[0][k]) for k in ("stay", "turn"))
            same = (wait > 0) & (wait >= done) & (sdc == sdc[f])
            now[same & (a >= stay) & (a < stay + turn)] = 1 - sdc[same & (a >= stay) & (a < stay + turn)]
            keep &= ~(same & (a >= stay + turn))
            if after == "others_too":
                behind, gap, lon = (x[k][i] for k in ("follower", "lag_gap", "lon"))
                e = pd.DataFrame({"follower": behind[h], "since": step[h] + 10 * (need[h] - 1.0), "gap_h": gap[h], "lon_h": lon[h], "cut_h": cut[h]})
                m = pd.DataFrame({"follower": behind, "row": np.arange(len(i))}).merge(e, on="follower")
                r = m["row"].to_numpy()
                m = m[(cut[r] != m["cut_h"]) & (gap[r] > m["gap_h"]) & (step[r] > m["since"])]
                there = (m["lon_h"] + m["gap_h"] + 5.0 <= lfl.rl.BESIDE).to_numpy() if x["beside_only"] else np.ones(len(m), dtype=bool)
                keep[m["row"].to_numpy()[~there]] = False
                now[m["row"].to_numpy()[there]] = 0
        y = np.where(wait > 0, (u < p * np.where(now == 1, odds_ratio, 1.0)) & fits, y)                  # a later cut-in, by the row's new follower
        y[f == np.arange(len(i))] = True
    y &= keep
    return {k: v[keep] for k, v in (("segment", seg), ("step", step), ("band", x["band"][i].astype(np.int64)), ("sdc", now), ("y", y.astype(np.int64)))}


def tables(d: dict[str, np.ndarray], event: np.ndarray) -> dict[str, dict]:
    """The counts of the two estimators (womdcut.like_for_like) for rows d with events `event` (numbers of cut-ins)."""
    one, kind, seg = np.ones(len(event)), d["band"] + lfl.BANDS * d["sdc"], d["segment"].astype(np.int64)
    a, b = (lfl.table(st, kind, d["sdc"], event, one, seg) for st in (seg * 10_000 + d["step"], seg))
    return {"conditional_logit": a, "mantel_haenszel": lfl.mantel_haenszel(b, b["kind"] >= lfl.BANDS, b["kind"] % lfl.BANDS)}


def estimate(name: str, t: dict, use: np.ndarray | None = None) -> tuple[float, float]:
    """Log odds ratio and standard error from tables(), over the units `use` (all if None)."""
    if name == "conditional_logit":
        i = slice(None) if use is None else np.isin(t["unit"], use)
        kind = t["kind"][i]
        if kind.size == 0:
            return math.nan, math.nan
        r = lfl.coefficient(clogit.fit(np.column_stack([kind >= lfl.BANDS, *lfl.band_columns(kind % lfl.BANDS)]), t["n"][i], t["d"][i], t["stratum"][i], t["unit"][i]))
        return (r["log_odds_ratio"], r["se"]) if r["log_odds_ratio"] is not None else (math.nan, math.nan)
    i = slice(None) if use is None else np.isin(t["unit"], use)
    a, b = t["num"][i], t["den"][i]
    if not (a.sum() > 0 and b.sum() > 0):
        return math.nan, math.nan
    return math.log(a.sum() / b.sum()), math.sqrt(((a / a.sum() - b / b.sum()) ** 2).sum())


def pooled(draws: list[dict], segments: int) -> dict:
    """The tables of all draws as one, the units and strata of each apart: unit = draw x segment."""
    out, strata = {}, 0
    for r, t in enumerate(draws):
        for k, v in t.items():
            if k != "events":
                v = v + r * segments if k == "unit" else v + strata if k == "stratum" else v
                out.setdefault(k, []).append(v)
        strata += int(t["stratum"].max(initial=-1)) + 1 if "stratum" in t else 0
    return {k: np.concatenate(v) for k, v in out.items()}


def judge(name: str, t: dict, reps: int, segments: int, truth: float, rng: np.random.Generator, studies: int) -> dict:
    parts = [estimate(name, t, np.arange(reps * j // PARTS * segments, reps * (j + 1) // PARTS * segments))[0] - truth for j in range(PARTS)]
    known = np.unique(t["unit"])                                   # the segments without a stratum of both kinds add nothing
    r = np.array([estimate(name, t, known[rng.random(len(known)) < SIZE / reps]) for _ in range(studies)]).reshape(-1, 2)
    r = r[np.isfinite(r).all(axis=1)]
    e, se = r[:, 0] - truth, r[:, 1]
    out = {"error": float(np.mean(parts)), "monte_carlo_se": float(np.std(parts, ddof=1) / math.sqrt(PARTS)), "factor": float(math.exp(np.mean(parts)))}
    return out if not len(r) else {**out, "studies": {
        "n": len(r), "mean_error": float(e.mean()), "sd": float(e.std(ddof=1)), "mean_se": float(se.mean()),
        "interval_holds_the_value": float(np.mean(np.abs(e) <= 1.96 * se)), "interval_above_it": float(np.mean(e > 1.96 * se)),
        "interval_below_it": float(np.mean(e < -1.96 * se))}}


def simulate(x: pd.DataFrame, comparison: str, change: dict, reps: int, studies: int, seed: int) -> dict:
    needs = x["need"].to_numpy()[x["y"].to_numpy() == 1]
    effect = np.exp(np.array(GAP_EFFECT)[x["band"] // lfl.SPEEDS] + np.array(SPEED_EFFECT)[x["band"] % lfl.SPEEDS])
    time_for = np.mean([np.mean(x["seg_left"].to_numpy() >= q) for q in np.quantile(needs, np.linspace(0.02, 0.98, 25))])
    rate = x["y"].mean() / time_for / effect.mean() / math.exp(FRAILTY ** 2) * effect
    seg, cut = (pd.factorize(x[k])[0] for k in ("segment", "cutter"))
    a = {**{k: x[k].to_numpy() for k in ("step", "band", "sdc", "seg_left", "follower", "lag_gap", "lon")}, "rate": rate, "segment": seg, "cutter": cut,
         "segments": int(seg.max()) + 1, "cutters": int(cut.max()) + 1, "beside_only": comparison == "beside_sdc"}
    out = {"rows": len(x), "cut_ins_in_the_data": {"sdc": int(((x["y"] == 1) & (x["sdc"] == 1)).sum()), "hdv": int(((x["y"] == 1) & (x["sdc"] == 0)).sum())}}
    for after, ratios in AFTER.items():
        if after in ONLY_BESIDE and comparison != "beside_sdc":
            continue
        for o in ratios:
            rng = np.random.default_rng(seed)
            draws = []
            for _ in range(reps):
                d = draw(a, needs, o, after, change, rng)
                draws.append(tables(d, d["y"]))
            out.setdefault(after, {})[f"odds_ratio_{o:g}"] = {
                k: judge(k, pooled([t[k] for t in draws], a["segments"]), reps, a["segments"], math.log(o), rng, studies) for k in ESTIMATORS}
    return out


def records_alone(x: pd.DataFrame, of: pd.DataFrame | None = None) -> dict:
    """The estimators for expected counts of recorded cut-ins at equal rates: at each row, the share of real cut-ins (those of the
    rows `of`, by default the same) that need no longer than the record of its cutter goes on."""
    of = x if of is None else of
    needs = np.sort(of["need"].to_numpy()[of["y"].to_numpy() == 1])
    share = np.searchsorted(needs, x["left"].to_numpy() + 0.02, side="right") / len(needs)
    effect = np.array(GAP_EFFECT)[x["band"] // lfl.SPEEDS] + np.array(SPEED_EFFECT)[x["band"] % lfl.SPEEDS]
    d = {k: x[k].to_numpy(np.int64) for k in ("segment", "step", "band", "sdc")}
    t = tables(d, 1e-3 * np.exp(effect) * share)
    return {k: math.exp(estimate(k, t[k])[0]) for k in ESTIMATORS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, help="draws of the development subset in every comparison (default: COMPARISONS)")
    ap.add_argument("--studies", type=int, default=STUDIES)
    a = ap.parse_args(argv)
    if sample.name() != "dev":
        raise SystemExit("development subset only")
    out_file = sample.output_file("estimator_simulation.json")
    x = load()
    res: dict = {"note": sample.describe() + "; simulation for deviation D4 (docstring of the script)", "comparisons": {}}
    for name, reps in COMPARISONS.items():
        rows = x[x["beside"] == 1] if name == "beside_sdc" else x
        change = aftermath(rows, np.random.default_rng(20261223))
        res["comparisons"][name] = {"aftermath": {k: change[v] for v, k in ((1, "sdc"), (0, "hdv"))}}
        for road in lfl.ROADS:
            d = rows if road == "all_rows" else rows[rows["junction"] == 0]
            res["comparisons"][name][road] = {"records_alone": records_alone(d),
                                              **simulate(d.reset_index(drop=True), name, change, a.reps or reps, a.studies, 20261223)}
            print(name, road, json.dumps(res["comparisons"][name][road]), flush=True)
    out = x[x["junction"] == 0]
    lane = out[out["lane"] >= 0]
    res["lane_control"] = {"outside_junctions": {"rows": {"own_lane": int(lane["lane"].sum()), "other_lanes": int((lane["lane"] == 0).sum())},
                                                 "records_alone": records_alone(lane.assign(sdc=lane["lane"]), out)}}
    print("lane_control", json.dumps(res["lane_control"]))
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
