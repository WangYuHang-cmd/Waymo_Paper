"""Replica of the conference paper's map-free, eight-criterion cut-in detector (arXiv:2605.01485, Sec. IV).

The paper describes its detector in words; several choices are not stated. This module implements the rules on
the RAW WOMD values (stored positions, headings, velocities and box sizes, no smoothing, no map), in two steps:
  1. candidates(s, ...)   every lateral entry of a vehicle into the "lane" of a target, found with the loosest
                          version of each rule, with the measurements every rule needs;
  2. select(table, st)    the events of one Setting (one reading of the unstated choices).
CENTER is the reading fixed in advance from the text alone; family() lists the alternative readings. Neither
was chosen by looking at a comparison between SDC and non-SDC targets (see docs/REPLICATION.md).

Frame. The target vehicle T defines the frame at every step: origin at its box centre, x along its heading,
y to its left. A cutter C has longitudinal offset x and lateral offset y in it. (`axis="sdc"` uses the SDC's
heading as the x direction for every target, the literal reading of "AV-centric frame".)

Rules as implemented (numbers of the paper's list; a Setting fixes the quantities in capitals):
  2  lateral transition: C is in the adjacent band THR < |y| <= THR + ADJ_WIDTH on one side for at least N_PRE
     steps and then has |y| <= THR. The first such step is the ENTRY step t_e.
  4  duration: completion t_c is the first step from t_e on with |y| <= 1.5, 1.0 or 0.5 m (STAB = "y15", "y10",
     "y05"), or the first step from which |dy/dt| < 0.2 m/s holds for 3 steps (STAB = "v"); C must keep
     |y| <= THR from t_e to t_c; 0.5 s <= t_c - t_e <= 6.0 s. The paper's median duration is 0.60 s in both
     groups, which a full lane change cannot produce: its duration must cover a short lateral distance.
  1  speed: C's speed >= 2 m/s at every step from t_e to t_c.
  3  proximity at entry: PROX <= 25 m, PROX being the distance from T's front bumper to C's front bumper
     along x ("front"), the bumper-to-bumper gap ("gap") or the centre distance ("center").
     C must be ahead: gap > 0 (AHEAD = "gap") or x > 0 (AHEAD = "x").
  5  relative position: x > 0 at t_c.
  6  lateral velocity: max |dy/dt| over t_e-5 .. t_c is at least 0.3 m/s.
  7  no stationarity: C is of type VEHICLE (WOMD has no parked / stationary type) and is not the SDC.
  8  lane identity: |y| <= 1.5 m at min(t_c + POST, last step).
Targets: the SDC, and every other vehicle within 75 m of the SDC at t_e (NEAR = "entry") or at any step
(NEAR = "any"); TARGET_MOVING optionally requires T's speed >= 2 m/s at t_e.
One event per (target, cutter): the first entry that passes every rule.

Physical events. Overlapping 9.1 s windows of one 20 s segment share the coordinate frame and hold identical
states, so the same entry found in two windows has identical global positions of the cutter and of the target
at the entry step (`cx_e`, `cy_e`, `tx_e`, `ty_e`, metres). Rounded to the centimetre they identify the
physical event; object ids cannot, because they change between windows.

Metrics at the entry step (the paper's Sec. IV-B): gap = x - (len_C + len_T) / 2 (m); cut-in speed = C's speed
(km/h); speed difference = v_C - v_T (km/h); TTC = gap / (v_T - v_C) when v_T > v_C (s); minimum distance over
t_e .. t_c in three versions (bumper gap, centre distance, centre distance minus half lengths); duration
t_c - t_e (s); lead speed drop = v_T(t_e) - v_T(t_e + 2 s) (km/h, NaN when T is not valid then).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from womdcut.scenario import ScenarioArrays

DT = 0.1
THRS = (1.75, 1.85, 2.0, 2.25)  # m, lane-centre thresholds for which candidates are generated
STABS = {"y15": 1.5, "y10": 1.0, "y05": 0.5, "v": None}   # completion rules: |y| reached (m), or lateral speed
V_DONE = 0.2                    # m/s, lateral speed below which the manoeuvre is complete (STAB = "v")
PAIR_RANGE = 45.0               # m, pairs that never come this close are not examined
NEAR_SDC = 75.0                 # m
V_MIN = 2.0                     # m/s (rule 1)
V_LAT_MIN = 0.3                 # m/s (rule 6)
DUR_MIN, DUR_MAX = 0.5, 6.0     # s (rule 4)
PROX_MAX = 25.0                 # m (rule 3)
Y_LANE = 1.5                    # m (rule 8)


@dataclass(frozen=True)
class Setting:
    thr: float = 1.75            # THR, m
    adj_width: float = 3.7       # ADJ_WIDTH, m
    n_pre: int = 5               # N_PRE, steps in the adjacent band before the entry
    stab: str = "y15"            # STAB: a key of STABS
    prox: str = "front"          # PROX: "front", "gap" or "center"
    ahead: str = "gap"           # AHEAD: "gap" or "x"
    post: int = 5                # POST, steps after completion at which rule 8 is checked
    near: str = "entry"          # NEAR: "entry" or "any"
    target_moving: bool = False  # TARGET_MOVING
    axis: str = "target"         # "target" or "sdc"

    def label(self) -> str:
        d, c = asdict(self), asdict(CENTER)
        diff = [f"{k}={v}" for k, v in d.items() if v != c[k]]
        return "center" if not diff else ",".join(diff)


CENTER = Setting()


def family() -> list[Setting]:
    """The centre setting and the alternative readings: every one-factor change, and the full grid of the four
    factors that the text leaves most open (threshold, completion rule, pre-entry steps, proximity measure)."""
    out = [CENTER]
    one = {"adj_width": (3.0, 4.5), "n_pre": (3, 10), "ahead": ("x",), "post": (0, 10), "near": ("any",)}
    for key, values in one.items():
        out += [replace(CENTER, **{key: v}) for v in values]
    for thr in THRS:
        for stab in STABS:
            for n_pre in (1, 5):
                for prox in ("front", "gap", "center"):
                    for moving in (False, True):
                        for axis in ("target", "sdc"):
                            st = replace(CENTER, thr=thr, stab=stab, n_pre=n_pre, prox=prox, target_moving=moving,
                                         axis=axis)
                            if st not in out:
                                out.append(st)
    return out


def _first_run(mask: np.ndarray, start: int, length: int) -> int:
    """First index >= start from which `mask` is True for `length` consecutive entries, or -1."""
    run = 0
    for i in range(start, mask.size):
        run = run + 1 if mask[i] else 0
        if run >= length:
            return i - length + 1
    return -1


def candidates(s: ScenarioArrays, axis: str = "target", thrs: tuple[float, ...] = THRS,
               adj_max: float = 4.5, prefilter: bool = False) -> list[dict]:
    """Candidate entries of one scenario with their measurements (see the module docstring).

    One row per (target, cutter, threshold, entry step). Rules are NOT applied here, except the loosest form of
    rule 2 (one step in the band THR < |y| <= THR + adj_max, then |y| <= THR) and a coarse range (|x| <= 60 m).
    prefilter=True drops the rows that no reading of the rules can accept (see `acceptable`); it changes no
    result of `select` and keeps the tables of a whole split small.
    """
    sdc = int(s.sdc_track_index)
    n, n_steps = s.valid.shape
    if not 0 <= sdc < n or n_steps < 3:
        return []
    veh = s.is_vehicle
    pos = s.xyz[..., :2].astype(np.float64)
    valid = s.valid
    speed = np.hypot(s.vel[..., 0], s.vel[..., 1]).astype(np.float64)
    length = s.size[..., 0].astype(np.float64)
    heading = s.heading.astype(np.float64)

    d_sdc = np.hypot(*(pos - pos[sdc][None]).transpose(2, 0, 1))                  # [N, T]
    both_sdc = valid & valid[sdc][None]
    d_sdc = np.where(both_sdc, d_sdc, np.inf)
    near_any = d_sdc.min(axis=1) <= NEAR_SDC
    targets = np.flatnonzero(veh & (near_any | (np.arange(n) == sdc)))
    rows: list[dict] = []
    for tau in targets:
        ok = valid & valid[tau][None] & veh[:, None]
        ok[tau] = False
        if axis == "sdc" and tau != sdc:
            ok &= valid[sdc][None]
        rel = pos - pos[tau][None]
        dist = np.where(ok, np.hypot(rel[..., 0], rel[..., 1]), np.inf)
        cutters = np.flatnonzero(dist.min(axis=1) <= PAIR_RANGE)
        if cutters.size == 0:
            continue
        h = heading[sdc] if axis == "sdc" else heading[tau]
        ch, sh = np.cos(h)[None], np.sin(h)[None]
        relc = rel[cutters]
        x = relc[..., 0] * ch + relc[..., 1] * sh                                 # [P, T]
        y = -relc[..., 0] * sh + relc[..., 1] * ch
        okc = ok[cutters]
        for thr in thrs:
            inside = okc & (np.abs(y) <= thr)
            band = okc & (np.abs(y) > thr) & (np.abs(y) <= thr + adj_max)
            ent = inside[:, 1:] & band[:, :-1] & (np.abs(x[:, 1:]) <= 60.0)
            for p, t0 in zip(*np.nonzero(ent), strict=True):
                te = int(t0) + 1
                c = int(cutters[p])
                row = _measure(s, sdc, int(tau), c, te, float(thr), x[p], y[p], okc[p], speed, length, heading,
                               d_sdc, axis)
                if not prefilter or acceptable(row):
                    rows.append(row)
    return rows


def acceptable(row: dict) -> bool:
    """False if no Setting can accept this candidate: the cutter is the SDC (rule 7), it is not ahead of the
    target (x <= 0), the bumper gap exceeds 25 m (the loosest reading of rule 3), or under every completion rule
    the manoeuvre is not completed, lasts less than 0.5 s or more than 6 s (rule 4), or the cutter drops below
    2 m/s (rule 1)."""
    if row["cutter_is_sdc"] or row["x_e"] <= 0.0 or row["gap_e"] > PROX_MAX:
        return False
    for name in STABS:
        tc = row[f"t_c_{name}"]
        if tc >= 0 and DUR_MIN - 1e-9 <= (tc - row["t_e"]) * DT <= DUR_MAX + 1e-9 and row[f"v_min_{name}"] >= V_MIN:
            return True
    return False


def _measure(s, sdc, tau, c, te, thr, x, y, ok, speed, length, heading, d_sdc, axis) -> dict:
    n_steps = x.size
    nan = float("nan")
    side = 1 if y[te - 1] > 0 else -1                      # +1: C comes from the left of T
    ay = np.abs(y)
    # steps before the entry spent in the adjacent band on that side, for three band widths
    pre = {}
    for w in (3.0, 3.7, 4.5):
        k = 0
        while te - 1 - k >= 0 and ok[te - 1 - k] and thr < side * y[te - 1 - k] <= thr + w:
            k += 1
        pre[w] = k
    # how long C stays inside the lane (|y| <= thr) from the entry on
    stay = te
    while stay + 1 < n_steps and ok[stay + 1] and ay[stay + 1] <= thr:
        stay += 1
    vy = np.full(n_steps, np.nan)
    good = ok[1:] & ok[:-1]
    vy[1:][good] = (y[1:] - y[:-1])[good] / DT
    row = {"uid": int(s.uid), "target": tau, "cutter": c, "target_id": int(s.object_id[tau]), "cutter_id": int(s.object_id[c]),
           "target_is_sdc": tau == sdc, "cutter_is_sdc": c == sdc, "thr": thr, "axis": axis, "t_e": te, "side": side,
           "n_pre_30": pre[3.0], "n_pre_37": pre[3.7], "n_pre_45": pre[4.5], "stay_end": stay,
           "x_e": float(x[te]), "y_e": float(y[te]), "len_c": float(length[c, te]), "len_t": float(length[tau, te]),
           "v_c": float(speed[c, te]), "v_t": float(speed[tau, te]),
           "cx_e": float(s.origin[0] + s.xyz[c, te, 0]), "cy_e": float(s.origin[1] + s.xyz[c, te, 1]),
           "tx_e": float(s.origin[0] + s.xyz[tau, te, 0]), "ty_e": float(s.origin[1] + s.xyz[tau, te, 1]),
           "d_sdc_e": float(d_sdc[tau, te]) if tau != sdc else 0.0,
           "d_sdc_min": float(d_sdc[tau].min()) if tau != sdc else 0.0,
           "n_steps": int(n_steps)}
    half = 0.5 * (row["len_c"] + row["len_t"])
    row["gap_e"] = row["x_e"] - half
    row["front_e"] = row["x_e"] + 0.5 * row["len_c"] - 0.5 * row["len_t"]
    row["center_e"] = float(np.hypot(x[te], y[te]))
    te2 = te + 20
    row["v_t_2s"] = float(speed[tau, te2]) if te2 < n_steps and s.valid[tau, te2] else nan
    # completion under each rule; -1 when it is not reached while C stays inside
    calm = np.zeros(n_steps, dtype=bool)
    calm[np.isfinite(vy)] = np.abs(vy[np.isfinite(vy)]) < V_DONE
    for name, ydone in STABS.items():
        if ydone is None:
            tc = _first_run(calm[:stay + 1], te, 3)
        else:
            hit = np.flatnonzero(ay[te:stay + 1] <= ydone)
            tc = te + int(hit[0]) if hit.size else -1
        row[f"t_c_{name}"] = tc
        if tc < 0:
            for key in ("x_c", "v_min", "vy_peak", "dmin_gap", "dmin_center", "dmin_net", "y_post0", "y_post5", "y_post10"):
                row[f"{key}_{name}"] = nan
            continue
        win = slice(te, tc + 1)
        row[f"x_c_{name}"] = float(x[tc])
        row[f"v_min_{name}"] = float(speed[c, win].min())
        lat = np.abs(vy[max(te - 5, 1):tc + 1])
        row[f"vy_peak_{name}"] = float(np.nanmax(lat)) if np.isfinite(lat).any() else nan
        cen = np.hypot(x[win], y[win])
        halves = 0.5 * (length[c, win] + length[tau, win])
        row[f"dmin_gap_{name}"] = float((x[win] - halves).min())
        row[f"dmin_center_{name}"] = float(cen.min())
        row[f"dmin_net_{name}"] = float((cen - halves).min())
        for post in (0, 5, 10):
            u = min(tc + post, n_steps - 1)
            row[f"y_post{post}_{name}"] = float(ay[u]) if ok[u] else nan
    return row


def select(table, st: Setting):
    """Events of setting `st` from a candidate table (a pandas DataFrame of `candidates` rows generated with
    axis == st.axis): one row per (uid, target, cutter), with the paper's metrics added."""
    import pandas as pd

    t = table[(table["thr"] == st.thr) & (table["axis"] == st.axis)].copy()
    n_pre = t[{3.0: "n_pre_30", 3.7: "n_pre_37", 4.5: "n_pre_45"}[st.adj_width]]
    name = st.stab
    tc = t[f"t_c_{name}"]
    dur = (tc - t["t_e"]) * DT
    prox = {"front": t["front_e"], "gap": t["gap_e"], "center": t["center_e"]}[st.prox]
    ahead = t["gap_e"] > 0 if st.ahead == "gap" else t["x_e"] > 0
    near = t["d_sdc_e"] <= NEAR_SDC if st.near == "entry" else t["d_sdc_min"] <= NEAR_SDC
    ok = ((n_pre >= st.n_pre)                                             # rule 2
          & (tc >= 0) & (dur >= DUR_MIN - 1e-9) & (dur <= DUR_MAX + 1e-9)   # rule 4
          & (t[f"v_min_{name}"] >= V_MIN)                                 # rule 1
          & (prox <= PROX_MAX) & ahead                                    # rule 3
          & (t[f"x_c_{name}"] > 0)                                        # rule 5
          & (t[f"vy_peak_{name}"] >= V_LAT_MIN)                           # rule 6
          & ~t["cutter_is_sdc"]                                           # rule 7 (type VEHICLE holds by construction)
          & (t[f"y_post{st.post}_{name}"] <= Y_LANE)                      # rule 8
          & (t["target_is_sdc"] | near))
    if st.target_moving:
        ok &= t["v_t"] >= V_MIN
    ev = t[ok].sort_values(["uid", "target", "cutter", "t_e"]).drop_duplicates(["uid", "target", "cutter"]).copy()
    tc_ev = ev[f"t_c_{name}"]
    closing = ev["v_t"] - ev["v_c"]
    out = pd.DataFrame({
        "uid": ev["uid"], "target_id": ev["target_id"], "cutter_id": ev["cutter_id"], "target_is_sdc": ev["target_is_sdc"],
        "phys_key": (ev["cx_e"].round(2).astype(str) + "," + ev["cy_e"].round(2).astype(str) + ","
                     + ev["tx_e"].round(2).astype(str) + "," + ev["ty_e"].round(2).astype(str)),
        "t_e": ev["t_e"], "side": ev["side"], "gap": ev["gap_e"], "cutin_speed_kmh": 3.6 * ev["v_c"],
        "target_speed_kmh": 3.6 * ev["v_t"], "speed_diff_kmh": 3.6 * (ev["v_c"] - ev["v_t"]),
        "closing": closing, "ttc": np.where(closing > 0, ev["gap_e"] / closing.where(closing > 0), np.nan),
        "duration": (tc_ev - ev["t_e"]) * DT, "dmin_gap": ev[f"dmin_gap_{name}"], "dmin_center": ev[f"dmin_center_{name}"],
        "dmin_net": ev[f"dmin_net_{name}"], "lead_drop_kmh": 3.6 * (ev["v_t"] - ev["v_t_2s"]),
    })
    return out.reset_index(drop=True)
