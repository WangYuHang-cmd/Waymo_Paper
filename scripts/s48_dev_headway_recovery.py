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
            rows.append(out)
    d = ev.join(pd.DataFrame(rows).set_index("row"))
    d["open_3"] = d["thw_3"] - d["thw_0"]
    d["open_3_front"] = d["thw_3_front"] - d["thw_0_front"]      # SDC's front moved back by SDC_FRONT
    loss = d["thw_before"] - d["thw_0"]
    for h in (3, 5):
        d[f"recovery_{h}"] = np.where(loss >= MIN_LOSS, (d[f"thw_{h}"] - d["thw_0"]) / loss, np.nan)
    return d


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
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
