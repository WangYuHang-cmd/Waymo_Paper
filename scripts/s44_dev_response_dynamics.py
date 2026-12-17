"""Stage 44: followers' and cutters' speed changes around lane changes, with a before-period. DEVELOPMENT subset.

    python scripts/s44_dev_response_dynamics.py [--boot 1000]

Exploratory, behaviours B2, B3 and B4 of docs/BULLYING.md. Same events as scripts/s43_dev_interactions.py (valid,
outside junctions, onset observed, the follower F already behind at onset, 0 < gap at onset <= 40 m). From the
smoothed kinematics of the store (womdcut.kinematics, the same filter for every vehicle) each event gets, with
D = t_x - t_on (the duration of the lateral approach):

    a_before   F's mean longitudinal acceleration over [t_on - D, t_on]          (before the cutter moves sideways)
    a_during   F's mean longitudinal acceleration over [t_on, t_x]
    response   a_during - a_before (m/s^2): how F's acceleration changed once the cutter started to move over;
               positive = F accelerated relative to its own trend (closing the gap), negative = F gave way
    f_min_after   F's lowest longitudinal acceleration over [t_x, t_x + 3 s] (its hardest braking after the crossing)
    c_min_after   the cutter's lowest longitudinal acceleration over [t_x, t_x + 3 s] (braking after cutting in)
Mean accelerations are speed differences over the window divided by its length. Events whose windows are not fully
covered by valid smoothed states are left out of the measure concerned.

B2  cutter is the SDC vs a human-driven vehicle, F human: a higher `response` for the SDC = not letting it in.
B4  F is the SDC vs human, cutter human: a lower `response` and a lower `f_min_after` for the SDC = it yields and
    brakes more.
B3  cutter human, F is the SDC vs human: a lower `c_min_after` in front of the SDC = cutting in and braking.
Each with segment-clustered intervals, by mining status, and a regression with gap and speed at onset (splines),
closing speed, duration and mining status. Writes results/dev/response_dynamics.json (aggregates only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from womdcut import kinematics as km
from womdcut import sample, store

_spec = importlib.util.spec_from_file_location("s43", Path(__file__).resolve().parent / "s43_dev_interactions.py")
s43 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s43)

AFTER = 3.0   # s


def speed_at(t: np.ndarray, v: np.ndarray, time: float) -> float:
    ok = np.isfinite(v)
    if ok.sum() < 2 or time < t[ok][0] - 1e-9 or time > t[ok][-1] + 1e-9:
        return float("nan")
    return float(np.interp(time, t[ok], v[ok]))


def covered(t: np.ndarray, v: np.ndarray, t0: float, t1: float) -> bool:
    """Every step of [t0, t1] has a valid smoothed speed."""
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    return bool(m.any() and np.isfinite(v[m]).all() and t[m][0] <= t0 + 0.11 and t[m][-1] >= t1 - 0.11)


def long_acc(k: km.Kinematics, j: int) -> np.ndarray:
    """Longitudinal acceleration (along the velocity) of track j, m/s^2."""
    v = k.vel[j]
    sp = np.hypot(v[:, 0], v[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (k.acc[j, :, 0] * v[:, 0] + k.acc[j, :, 1] * v[:, 1]) / sp


def measure(ev: pd.DataFrame) -> pd.DataFrame:
    sample.check_split(ev["uid"])
    idx = store.read_index(sample.split())
    rows = []
    for uid, grp in ev.groupby("uid"):
        s = store.load_scenario(int(uid), index=idx, with_map=False)
        k = km.smooth(s)
        t = s.timestamps.astype(np.float64)
        id_to_track = {int(o): i for i, o in enumerate(s.object_id)}
        for r in grp.itertuples():
            f = int(r.lag_track)
            c = id_to_track.get(int(r.object_id), -1)
            d = r.t_x - r.t_on
            vf = k.speed[f]
            out = {"row": r.Index}
            if covered(t, vf, r.t_on - d, r.t_x):
                v0, v1, v2 = speed_at(t, vf, r.t_on - d), speed_at(t, vf, r.t_on), speed_at(t, vf, r.t_x)
                out.update(a_before=(v1 - v0) / d, a_during=(v2 - v1) / d)
                out["response"] = out["a_during"] - out["a_before"]
            for name, j in (("f", f), ("c", c)):
                if j < 0:
                    continue
                if covered(t, k.speed[j], r.t_x, r.t_x + AFTER):
                    la = long_acc(k, j)
                    m = (t >= r.t_x - 1e-9) & (t <= r.t_x + AFTER + 1e-9)
                    vals = la[m]
                    if np.isfinite(vals).any():
                        out[f"{name}_min_after"] = float(np.nanmin(vals))
            rows.append(out)
    return ev.join(pd.DataFrame(rows).set_index("row"))


def contrast(d: pd.DataFrame, group: str, col: str, n_boot: int) -> dict:
    d = d[np.isfinite(d[col])]
    a, b = d[d[group]], d[~d[group]]
    if len(a) < 15 or len(b) < 15:
        return {"n_sdc": len(a), "n_hdv": len(b)}

    def diff(x: pd.DataFrame) -> float:
        return float(x.loc[x[group], col].mean() - x.loc[~x[group], col].mean())

    return {"n_sdc": len(a), "n_hdv": len(b), "mean": [round(float(a[col].mean()), 3), round(float(b[col].mean()), 3)],
            "median": [round(float(a[col].median()), 3), round(float(b[col].median()), 3)],
            "diff_mean": round(diff(d), 3), "diff_ci": s43.boot(d, diff, n_boot)}


def regression(d: pd.DataFrame, group: str, col: str) -> dict:
    x = d[np.isfinite(d[col])].assign(g=lambda z: z[group].astype(int), y=lambda z: z[col])
    if x["g"].sum() < 15:
        return {}
    m = smf.ols("y ~ g + bs(lag_gap_path_on, df=4) + bs(lag_v_rear_on, df=4) + lag_closing_on + duration + C(mining)",
                data=x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x["uid"])[0]})
    b, se = float(m.params["g"]), float(m.bse["g"])
    return {"coef": round(b, 3), "ci": [round(b - 1.96 * se, 3), round(b + 1.96 * se, 3)], "n": int(m.nobs)}


def block(d: pd.DataFrame, group: str, cols: tuple[str, ...], n_boot: int) -> dict:
    out = {}
    for col in cols:
        out[col] = {"all": contrast(d, group, col, n_boot), "regression": regression(d, group, col),
                    "by_mining": {m: contrast(d[d["mining"] == m], group, col, n_boot) for m in ("pair", "one", "neither")}}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out_file = sample.output_file("response_dynamics.json")      # refuses before any work if a confirmation result exists
    ev = measure(s43.load())
    res = {"note": sample.describe(), "events": len(ev),
           "with_response": int(np.isfinite(ev["response"]).sum())}
    b2 = ev[~ev["lag_is_sdc"]].assign(cutter_is_sdc=lambda z: z["is_sdc"])
    res["B2_not_letting_the_sdc_in"] = block(b2, "cutter_is_sdc", ("response", "a_before", "a_during"), a.boot)
    b4 = ev[~ev["is_sdc"]].assign(follower_is_sdc=lambda z: z["lag_is_sdc"])
    res["B4_sdc_response"] = block(b4, "follower_is_sdc", ("response", "a_before", "a_during", "f_min_after"), a.boot)
    res["B3_cutter_brakes_after_cutting_in"] = block(b4, "follower_is_sdc", ("c_min_after",), a.boot)
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
