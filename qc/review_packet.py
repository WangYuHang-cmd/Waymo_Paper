"""Packet for the manual review of the lane-change detector: a local page with a blinded sample of the DEVELOPMENT subset.

    python qc/review_packet.py [--out DIR] [--seed 20261222] [--parts 8]

Every item shows one car C (a possible cutter), the follower F in the lane beside it and the vehicles around them, from BEFORE s before to AFTER s
after a mark, as recorded (no smoothing of ours). The page does not say which class the program put the item in, nor which vehicle is the SDC. Items are rows of H1's risk set (human cutter within 60 m of the SDC, neither
participant mined, F fully behind C), drawn at random within class x kind of follower (QUOTA; every kind of follower the same number, so that
the precision of the detector can be compared between them):
  completed   the row's cutter starts a valid lane change (H1's outcome); mark: its onset
  returned    an attempt that reached the line and came back (womdcut.attempts), credited to the row; mark: its onset
  other       an attempt that crossed the line but is not a valid lane change, credited to the row; mark: its onset
  none        no attempt of the cutter within NONE_CLEAR s; mark: the row's instant
At most one item per segment. Writes DIR/review.html, which holds positions derived from WOMD and must stay on this machine (the licence
forbids redistribution), and DIR/key.csv (item -> class, kind of follower, uid, tracks, times), which the rater does not open before the labels are
complete. qc/review_score.py joins the labels with the key.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import attempt_rows as ar
from womdcut import paths, sample, store
from womdcut.opportunity import HORIZON
from womdcut.scenario import KIND_LANE, KIND_ROAD_EDGE, KIND_ROAD_LINE, ScenarioArrays

BEFORE, AFTER = 3.0, 10.0      # s shown before and after the mark (less at the ends of the segment)
NONE_CLEAR = 5.0               # s, no attempt of the cutter this close to a row of the class "none"
AROUND = 60.0                  # m, vehicles and map this close to C's path are shown
UNIT = 0.05                    # m per integer of the page
QUOTA = {"completed": 60, "returned": 30, "other": 25, "none": 25}      # items per kind of follower
TEMPLATE = Path(__file__).with_name("review_template.html")
MAP_KIND = {KIND_LANE: 1, KIND_ROAD_LINE: 2, KIND_ROAD_EDGE: 3}


def draw(items: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """QUOTA items per class and kind of follower, at most one per segment, in random order. `items`: cls, follower_is_sdc, uid, ...
    The scarcest cells choose first, so that they are not short of segments that a larger cell has used."""
    x = items.iloc[rng.permutation(len(items))]
    cells = sorted(((len(g), key, g) for key, g in x.groupby(["cls", "follower_is_sdc"])), key=lambda c: (c[0], str(c[1])))
    used: set[int] = set()
    out = []
    for _, (cls, _sdc), g in cells:
        g = g[~g["uid"].isin(used)].drop_duplicates("uid").head(QUOTA[cls])
        used |= set(g["uid"])
        out.append(g)
    x = pd.concat(out)
    x = x.iloc[rng.permutation(len(x))].reset_index(drop=True)
    return x.assign(item=[f"{i + 1:03d}" for i in range(len(x))])


def _ints(a: np.ndarray) -> list[int]:
    return np.rint(a).astype(int).ravel().tolist()


def page_item(s: ScenarioArrays, r: pd.Series) -> dict:
    """The JSON of one item: integer positions relative to C at the mark, x along C's heading there."""
    t = s.timestamps
    steps = np.flatnonzero((t >= r.t0 - BEFORE - 1e-6) & (t <= r.t0 + AFTER + 1e-6))
    c, xy = int(r.cutter_track), s.xyz[:, steps, :2].astype(float)
    ok = s.valid[:, steps]
    j0 = int(np.argmin(np.where(ok[c], np.abs(t[steps] - r.t0), np.inf)))
    origin, yaw = xy[c, j0], float(s.heading[c, steps[j0]])
    rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])

    def local(p: np.ndarray) -> np.ndarray:
        return (p - origin) @ rot.T / UNIT

    path = xy[c][ok[c]]
    near = np.array([ok[j].any() and np.min(np.linalg.norm(xy[j][ok[j]][:, None] - path[None], axis=2)) <= AROUND for j in range(s.n_tracks)])
    roles = {c: "C", int(r.follower_track): "F"}
    order = [c, *[j for j in roles if j != c], *[j for j in np.flatnonzero(near) if j not in roles]]
    vehicles = []
    for j in order:
        p, head = local(xy[j]), np.angle(np.exp(1j * (s.heading[j, steps].astype(float) - yaw)))
        size = np.nanmedian(np.where(s.valid[j][:, None], s.size[j], np.nan), axis=0)
        vehicles.append({"r": roles.get(j, ""), "l": round(float(size[0]), 2), "w": round(float(size[1]), 2),
                         "p": [[int(round(a)) for a in (*p[m], 100 * head[m])] if ok[j, m] else None for m in range(steps.size)]})
    lines = []
    for f in range(s.map.n_features):
        kind = MAP_KIND.get(int(s.map.kind[f]))
        if kind is None:
            continue
        q = s.map.polyline(f)[:, :2].astype(float)
        close = np.min(np.linalg.norm(q[:, None] - path[None, ::5], axis=2), axis=1) <= AROUND
        if close.any():
            a, b = np.flatnonzero(close)[[0, -1]]
            keep = np.unique(np.r_[np.arange(a, b + 1, 4), b])
            lines.append([kind, _ints(local(q[keep]))])
    cam = local(xy[c])
    cam[~ok[c]] = np.nan
    cam = pd.DataFrame(cam).interpolate(limit_direction="both").rolling(9, center=True, min_periods=1).mean().to_numpy()
    return {"id": r.item, "n": int(steps.size), "m": int(np.argmin(np.abs(t[steps] - r.t0))), "cam": [_ints(v) for v in cam], "map": lines, "v": vehicles}


def write(items: pd.DataFrame, out: Path, packet: str) -> None:
    """DIR/review.html and DIR/key.csv for the drawn items."""
    paths.assert_not_in_repo(out / "review.html")
    out.mkdir(parents=True, exist_ok=True)
    index = store.read_index(sample.split())
    page = []
    for r in items.itertuples(index=False):
        page.append(page_item(store.load_scenario(int(r.uid), index=index), r))
    data = json.dumps({"packet": packet, "items": page}, separators=(",", ":")).replace("</", "<\\/")
    (out / "review.html").write_text(TEMPLATE.read_text().replace("__DATA__", data))
    items.assign(packet=packet).to_csv(out / "key.csv", index=False)


KEEP = ["uid", "t", "side", "cutter_track", "cutter_id", "follower_track", "follower_id", "follower_is_sdc", "y", "sdc_dist", "lag_gap"]


def items_of(h1: pd.DataFrame, raw: pd.DataFrame, att: pd.DataFrame, changes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Candidate items of every class among H1's rows `h1` of some scenarios. raw, att: their stored rows and attempts (s46.companions);
    changes: their lane changes (s46.lane_changes). t0: the instant of the mark."""
    done = h1[h1["y"] == 1]
    done = done.assign(t0=done["t"] + onset_after(done, changes), cls="completed")
    credit = ar.credit(raw, att)
    at = att.iloc[credit["attempt"].to_numpy(int)]
    tried = h1[h1["y"] == 0].merge(credit.assign(t0=at["t_on"].to_numpy(), outcome=at["outcome"].to_numpy()), on=list(ar.OPPORTUNITY))
    tried["cls"] = tried["outcome"].map({"returned": "returned", "crossed_other": "other", "crossed_lost": "other"})
    quiet = h1.iloc[np.sort(rng.choice(len(h1), min(len(h1), 4000), replace=False))].reset_index(drop=True)
    near = quiet.reset_index().merge(att[["uid", "cutter_id", "t_on", "t_end"]], on=["uid", "cutter_id"])
    busy = near.loc[(near["t_on"] < near["t"] + NONE_CLEAR) & (near["t_end"] > near["t"] - NONE_CLEAR), "index"]
    quiet = quiet.drop(index=busy.unique()).assign(cls="none", t0=lambda z: z["t"])
    return pd.concat([done, tried.dropna(subset=["cls"]), quiet], ignore_index=True)[[*KEEP, "cls", "t0"]]


def onset_after(rows: pd.DataFrame, changes: pd.DataFrame) -> np.ndarray:
    """s from each row (y == 1) to the onset of the lane change it counts."""
    x = rows[["uid", "cutter_id", "t"]].reset_index(drop=True).reset_index()
    ev = changes[changes["valid"]].rename(columns={"object_id": "cutter_id"})[["uid", "cutter_id", "t_on"]]
    m = x.merge(ev, on=["uid", "cutter_id"])
    m = m[(m["t"] <= m["t_on"]) & (m["t_on"] < m["t"] + HORIZON)].drop_duplicates("index").set_index("index")
    if len(m) != len(x):
        raise ValueError("cut-ins without their lane change")
    return (m["t_on"] - m["t"]).reindex(x["index"]).to_numpy()


def candidates(limit: int | None, rng: np.random.Generator) -> pd.DataFrame:
    """The candidate items of the development subset (of its first `limit` stored parts)."""
    spec = importlib.util.spec_from_file_location("s46", paths.CODE / "scripts" / "s46_dev_cutin_checks.py")
    s46 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s46)
    files, filters = s46.s45._paths()
    out = []
    for path in files[:limit]:
        d = s46.s45._derive(s46.s45._part(path, [*s46.s45.FULL, "cutter_track", "follower_track"], filters).copy(), lean=False)
        h1 = d[(d["mining"] == "neither") & (d["sdc_dist"] <= s46.NEAR)]
        raw, att, _ = s46.companions(path, filters)
        out.append(items_of(h1, raw, att, s46.lane_changes(path), rng))
    return pd.concat(out, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.DATA / "derived" / "review")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--parts", type=int, default=None, help="only the first PARTS stored parts (a trial)")
    a = ap.parse_args(argv)
    if sample.name() != "dev":
        raise SystemExit("the review uses the development subset only")
    if (a.out / "review.html").exists():
        raise SystemExit(f"{a.out}/review.html exists: labels may already belong to it")
    rng = np.random.default_rng(a.seed)
    items = draw(candidates(a.parts, rng), rng)
    write(items, a.out, f"{a.seed}-{len(items)}")
    print(items.groupby(["cls", "follower_is_sdc"]).size().unstack().to_string())
    print(f"{len(items)} items, {(a.out / 'review.html').stat().st_size / 1e6:.1f} MB in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
