"""Stage 48: does the SDC drop back more after being cut in on? Headway after the crossing (B4). DEVELOPMENT subset.

    python scripts/s48_dev_headway_recovery.py [--boot 1000]

Exploratory, the remainder of behaviour B4 in docs/BULLYING.md. Events of scripts/s43_dev_interactions.py with a
human cutter C; the follower F is the SDC or a human-driven vehicle. From the car-following relations of
womdcut.following (same lane, bumper gap, F's speed along its lane; F at MIN_V or faster), with u_x the step of the
crossing t_x:
    thw_before   F's time headway to its leader at the onset t_on (that leader must not be C)
    thw_h        F's time headway to C at t_x + h, h = 0, 1, 3, 5 s (C must be F's leader then)
    open_3       thw_3 - thw_0: how far F dropped back in the 3 s after the crossing
    open_3_front open_3 with the SDC's front moved back by 0.3 m (its box may reach that far beyond the real car)
    recovery_h   (thw_h - thw_0) / (thw_before - thw_0), h = 3, 5, for events in which the cut-in cost F at least
                 0.3 s of headway: the share of the lost headway regained
Group contrasts (segment-clustered bootstrap) for all events and by mining status, and a regression with gap and
speed at onset (splines), closing speed, duration and mining; for open_3 and the recovery shares also thw_0
(spline). Writes results/dev/headway_recovery.json (aggregates only).
Post hoc (deviation D3 on the confirmation part, V1 on the validation split), `post_hoc_curves`: event-time curves
around the crossing t_x for the events with neither participant mined, by group, on balanced sets (events with every
point of the curve), with segment-bootstrap intervals of the group means and of their difference:
  B4_follower_acceleration   F's longitudinal acceleration (rate of change of its smoothed speed, so defined at a
                             standstill) at t_x + h, h = -4 ... 5 s; F = SDC vs human, C human;
  B4_headway                 F's time headway to C at t_x + h, h = 0 ... 3 s (C F's leader throughout);
  B2_follower_acceleration   as the first, F human, C = SDC vs human.
Post hoc (deviation D4 on the confirmation part, V2 on the validation split), `post_hoc_complete_records`: are H2, H3 and
H5 the same for the events whose follower is tracked throughout and for the others? The events with neither
participant mined, split into those with the complete acceleration record of the curves (every point from 4 s before
to 5 s after the crossing) and the others; for F = SDC vs human (C human) and C = SDC vs human (F human): the
unadjusted group means of a_before, a_during, response and f_min_after (scripts/s44_dev_response_dynamics.py), and the
regression of scripts/s50_confirmatory.py (BASE, clustered by segment) for response (H2, H5) and f_min_after (H3).
Of the same deviations, `post_hoc_near_sdc`: H2 to H5 with only those events between two human-driven vehicles whose follower
is within 15, 30 or 45 m of the SDC at the crossing (NEAR_SDC): their motion is measured from about as close as that of the
vehicles the SDC itself interacts with. The events with the SDC are those of the hypotheses, the regressions too (for open_3,
H4, with the spline of thw_0).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from womdcut import following, sample, store
from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg

_spec = importlib.util.spec_from_file_location("s44", Path(__file__).resolve().parent / "s44_dev_response_dynamics.py")
s44 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s44)
s43 = s44.s43

H = (0, 1, 3, 5)          # s after the crossing
MIN_V = 5.0               # m/s, follower speed for a time headway
MIN_LOSS = 0.3            # s, headway lost to the cut-in for a recovery share
SDC_FRONT = 0.3           # m, sensitivity: the SDC's box may reach up to 0.3 m beyond its real front
ACC_H = tuple(round(-4.0 + 0.5 * i, 1) for i in range(19))      # s after the crossing, acceleration curves (post hoc)
THW_H = tuple(round(0.5 * i, 1) for i in range(7))              # s after the crossing, headway curve (post hoc)
CURVE_BOOT = 2000
# Post hoc: the regression of the hypotheses H2, H3 and H5, as s50 has it (s50 imports this script, so it is repeated here;
# tests/test_post_hoc_d4.py holds the two together), and the measures of s44 it is applied to.
BASE = "y ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration"
MODEL_COLS = ["lag_gap_path_on", "lag_v_rear_on", "lag_closing_on", "duration"]
MEASURES = ("a_before", "a_during", "response", "f_min_after")
MIN_GROUP = 15            # events of either group for a mean difference or a regression
NEAR_SDC = (15.0, 30.0, 45.0)      # m from the SDC, followers of the events between human-driven vehicles


def rate_of_change(t: np.ndarray, v: np.ndarray, u: int) -> np.ndarray:
    """dv/dt over the contiguous run of finite values that holds step u (one-sided at its ends), NaN elsewhere."""
    ok, out = np.isfinite(v), np.full(v.shape, np.nan)
    if not ok[u]:
        return out
    lo, hi = u, u
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi + 1 < v.size and ok[hi + 1]:
        hi += 1
    if hi > lo:
        out[lo:hi + 1] = np.gradient(v[lo:hi + 1], t[lo:hi + 1])
    return out


def _step(t: np.ndarray, time: float) -> int:
    return int(np.clip(np.searchsorted(t, time - 0.05), 0, t.size - 1))


def _thw(fol: following.Following, f: int, u: int, leader: int | None, not_leader: int, offset: float = 0.0) -> float:
    """Time headway of follower f at step u; its leader must be `leader` (any if None) and not `not_leader`.
    `offset` (m) is added to the gap."""
    if not 0 <= u < fol.leader.shape[1]:
        return np.nan
    ld = int(fol.leader[f, u])
    if ld < 0 or (leader is not None and ld != leader) or ld == not_leader:
        return np.nan
    v, gap = float(fol.v_f[f, u]), float(fol.gap[f, u])
    return (gap + offset) / v if v >= MIN_V and np.isfinite(gap) else np.nan


def measure(ev: pd.DataFrame) -> pd.DataFrame:
    sample.check_split(ev["uid"])
    idx = store.read_index(sample.split())
    rows = []
    for uid, grp in ev.groupby("uid"):
        s = store.load_scenario(int(uid), index=idx)
        g = lg.build(s.map)
        k = km.smooth(s)
        fol = following.leaders(s, g, k, la.associate(s, g, k))
        t = s.timestamps.astype(np.float64)
        id_to_track = {int(o): i for i, o in enumerate(s.object_id)}
        for r in grp.itertuples():
            f, c = int(r.lag_track), id_to_track.get(int(r.object_id), -1)
            u_x = _step(t, r.t_x)
            out = {"row": r.Index, "thw_before": _thw(fol, f, _step(t, r.t_on), leader=None, not_leader=c)}
            for h in H:
                out[f"thw_{h}"] = _thw(fol, f, u_x + int(round(10 * h)), leader=c, not_leader=-2)
            off = SDC_FRONT if bool(r.lag_is_sdc) else 0.0
            for h in (0, 3):
                out[f"thw_{h}_front"] = _thw(fol, f, u_x + int(round(10 * h)), leader=c, not_leader=-2, offset=off)
            for h in THW_H:
                out[f"thwc_{h}"] = _thw(fol, f, u_x + int(round(10 * h)), leader=c, not_leader=-2)
            if s44.covered(t, k.speed[f], r.t_x + ACC_H[0], r.t_x + ACC_H[-1]):
                rate = rate_of_change(t, k.speed[f], u_x)
                for h in ACC_H:
                    out[f"acc_{h}"] = float(np.interp(r.t_x + h, t, rate))
            rows.append(out)
    d = ev.join(pd.DataFrame(rows).set_index("row"))
    d["open_3"] = d["thw_3"] - d["thw_0"]
    d["open_3_front"] = d["thw_3_front"] - d["thw_0_front"]      # SDC's front moved back by SDC_FRONT
    loss = d["thw_before"] - d["thw_0"]
    for h in (3, 5):
        d[f"recovery_{h}"] = np.where(loss >= MIN_LOSS, (d[f"thw_{h}"] - d["thw_0"]) / loss, np.nan)
    return d


def curve(d: pd.DataFrame, group: str, cols: list[str], n_boot: int = CURVE_BOOT, seed: int = 20261221) -> dict:
    """Means of the columns `cols` (the points of an event-time curve) by group over the events with every point, and
    the difference (True - False), each with a 95% percentile interval from a segment bootstrap (multinomial draws)."""
    x = d[np.isfinite(d[cols].to_numpy(float)).all(axis=1)]
    g, y = x[group].to_numpy(bool), x[cols].to_numpy(float)
    out: dict = {"n_sdc": int(g.sum()), "n_hdv": int((~g).sum()), "segments": int(x["uid"].nunique())}
    if min(out["n_sdc"], out["n_hdv"]) < 15:
        return out
    code, uids = pd.factorize(x["uid"])
    w = np.random.default_rng(seed).multinomial(len(uids), np.full(len(uids), 1.0 / len(uids)), size=n_boot)
    draws, means = {}, {}
    for name, m in (("sdc", g), ("hdv", ~g)):
        sums = np.zeros((len(uids), len(cols)))
        np.add.at(sums, code[m], y[m])
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = (w @ sums) / (w @ np.bincount(code[m], minlength=len(uids)))[:, None]
        means[name] = y[m].mean(axis=0)
    draws["difference"], means["difference"] = draws["sdc"] - draws["hdv"], means["sdc"] - means["hdv"]
    for name in ("sdc", "hdv", "difference"):
        lo, hi = np.nanpercentile(draws[name], [2.5, 97.5], axis=0)
        out[name] = {"mean": [round(float(v), 4) for v in means[name]],
                     "ci": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi, strict=True)]}
    return out


def curves(human_cutter: pd.DataFrame, b2: pd.DataFrame) -> dict:
    """The post hoc curves of the module docstring. `human_cutter`: the measured events of main() (C human); `b2`: the
    measured events with F human, neither participant mined."""
    acc, thw = [f"acc_{h}" for h in ACC_H], [f"thwc_{h}" for h in THW_H]
    b4 = human_cutter[human_cutter["mining"] == "neither"]
    return {"h_acceleration": list(ACC_H), "h_headway": list(THW_H),
            "B4_follower_acceleration": curve(b4, "follower_is_sdc", acc),
            "B4_headway": curve(b4, "follower_is_sdc", thw),
            "B2_follower_acceleration": curve(b2, "is_sdc", acc)}


def base_regression(d: pd.DataFrame, group: str, col: str, thw0: str | None = None) -> dict:
    """The regression of s50 (ols: BASE, with a spline of the column `thw0` if given, clustered by segment) of `col` on the
    group, over the events of d with every model column; only the counts when either group has fewer than MIN_GROUP."""
    x = d[np.isfinite(d[[col, *MODEL_COLS, *([] if thw0 is None else [thw0])]].to_numpy(float)).all(axis=1)]
    x = x.assign(g=x[group].astype(int), y=x[col], **({} if thw0 is None else {"thw_spline": x[thw0]}))
    n = {"n_sdc": int(x["g"].sum()), "n_hdv": int(len(x) - x["g"].sum())}
    if min(n.values()) < MIN_GROUP:
        return n
    m = smf.ols(BASE + ("" if thw0 is None else " + bs(thw_spline, df=4)"), data=x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    b, se = float(m.params["g"]), float(m.bse["g"])
    return {"estimate": b, "se": se, "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)], **n}


def group_means(d: pd.DataFrame, group: str) -> dict:
    """Unadjusted means of the MEASURES by group (SDC, human), each over the events that have it, with their numbers."""
    out = {}
    for col in MEASURES:
        out[col] = {}
        for name, m in (("sdc", d[group].to_numpy(bool)), ("hdv", ~d[group].to_numpy(bool))):
            y = d.loc[m, col].to_numpy(float)
            y = y[np.isfinite(y)]
            out[col][name] = {"n": int(y.size), "mean": round(float(y.mean()), 4) if y.size else None}
    return out


def complete_records(dyn: pd.DataFrame, human_cutter: pd.DataFrame, b2: pd.DataFrame) -> dict:
    """post_hoc_complete_records (module docstring). `dyn`: the events with neither participant mined with the measures of
    s44; `human_cutter`, `b2`: as for curves(), indexed as `dyn`; they say which events have the complete record."""
    acc = [f"acc_{h}" for h in ACC_H]
    sets = {"follower_is_sdc": (dyn[~dyn["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"]), human_cutter,
                                {"H2_response": "response", "H3_f_min_after": "f_min_after"}),
            "cutter_is_sdc": (dyn[~dyn["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"]), b2,
                              {"H5_response": "response"})}
    out: dict = {}
    for group, (d, measured, models) in sets.items():
        done = np.isfinite(measured.loc[d.index, acc].to_numpy(float)).all(axis=1)
        for name, x in (("complete", d[done]), ("other", d[~done])):
            n = int(x[group].sum())
            out.setdefault(name, {})[group] = {
                "events": {"sdc": n, "hdv": len(x) - n}, "means": group_means(x, group),
                "regression": {h: base_regression(x, group, col) for h, col in models.items()}}
    return out


def near_sdc(dyn: pd.DataFrame, headway: pd.DataFrame) -> dict:
    """post_hoc_near_sdc (module docstring). `dyn`: the events with neither participant mined with the measures of s44;
    `headway`: those with a human cutter with the measures of measure()."""
    f, c, h = dyn[~dyn["is_sdc"]], dyn[~dyn["lag_is_sdc"]], headway[headway["mining"] == "neither"]
    models = {"H2": (f, "lag_is_sdc", "response", None), "H3": (f, "lag_is_sdc", "f_min_after", None),
              "H4": (h, "lag_is_sdc", "open_3", "thw_0"), "H5": (c, "is_sdc", "response", None)}
    out: dict = {}
    for limit in (None, *NEAR_SDC):
        for name, (d, group, col, thw0) in models.items():
            x = d if limit is None else d[d["is_sdc"] | d["lag_is_sdc"] | (d["sdc_dist_lag_x"] <= limit)]
            out.setdefault("all" if limit is None else f"within_{limit:.0f}_m", {})[name] = base_regression(x, group, col, thw0)
    return out


def regression(d: pd.DataFrame, group: str, col: str, with_thw0: bool) -> dict:
    x = d[np.isfinite(d[col]) & (np.isfinite(d["thw_0"]) if with_thw0 else True)]
    x = x.assign(g=x[group].astype(int), y=x[col])
    if x["g"].sum() < 15:
        return {}
    f = "y ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration + C(mining)"
    m = smf.ols(f + (" + bs(thw_0, df=4)" if with_thw0 else ""), data=x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    b, se = float(m.params["g"]), float(m.bse["g"])
    return {"coef": round(b, 3), "ci": [round(b - 1.96 * se, 3), round(b + 1.96 * se, 3)], "n": int(m.nobs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out_file = sample.output_file("headway_recovery.json")      # refuses before any work if a confirmation result exists
    ev = s43.load()
    d = measure(ev[~ev["is_sdc"]]).assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    res: dict = {"note": sample.describe(), "events": len(d),
                 "defined": {c: {"sdc": int(np.isfinite(d.loc[d["follower_is_sdc"], c]).sum()),
                                 "hdv": int(np.isfinite(d.loc[~d["follower_is_sdc"], c]).sum())}
                             for c in ("thw_before", "thw_0", "thw_1", "thw_3", "thw_5", "recovery_3", "recovery_5")}}
    for col in ("thw_before", "thw_0", "thw_1", "thw_3", "thw_5", "open_3", "recovery_3", "recovery_5"):
        with_thw0 = col in ("open_3", "recovery_3", "recovery_5")
        res[col] = {"all": s44.contrast(d, "follower_is_sdc", col, a.boot),
                    "regression": regression(d, "follower_is_sdc", col, with_thw0),
                    "by_mining": {m: s44.contrast(d[d["mining"] == m], "follower_is_sdc", col, a.boot)
                                  for m in ("pair", "one", "neither")}}
    neither = ev["mining"] == "neither"
    b2 = measure(ev[~ev["lag_is_sdc"] & neither])
    res["post_hoc_curves"] = curves(d, b2)
    dyn = s44.measure(ev[neither])
    res["post_hoc_complete_records"] = complete_records(dyn, d, b2)
    res["post_hoc_near_sdc"] = near_sdc(dyn, d)
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
