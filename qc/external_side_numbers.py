"""Numbers about WOMD's development subset that prereg/EXTERNAL_PLAN.md quotes and that no stage script gives.

    python qc/external_side_numbers.py            # results/external/side_numbers.json, aggregates only

lanes         how the SDC and the human followers beside it are spread over the number of lanes to the kerb, at every instant with both outside
              junctions, and the difference of the shares with a standard error over segments (s62 gives the same at the instants with an event only)
without_an_effect_of_the_sdc    what each estimator of womdcut.beside gives on these rows if the SDC has no effect and drivers cut in by the lane odds
              of nuPlan mini's human followers (results/external/nuplan_design.json, odds_by_lane): the counterpart on WOMD of that block of s57
late_boxes    what an odds ratio of 1 becomes if the boxes of the cutters come late against the pose of the follower, as nuPlan's do against the ego's:
              the human followers with lag gaps shortened by the delay times the cutter's speed against the same followers as they are, Mantel-Haenszel
              over H1's bands of gap and speed. For the delay that s62 allows for, and for half as much more.
Development subset only (womdcut.sample). The rows are those of womdcut.beside at every instant.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import beside, external, kerb, paths, sample, store
from womdcut import like_for_like as lfl
from womdcut import nuplan_h1 as nh

_spec = importlib.util.spec_from_file_location("s57", Path(__file__).resolve().parents[1] / "scripts" / "s57_nuplan_design.py")
s57 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s57)
s62 = s57.s62

DESIGN = paths.RESULTS / "external" / "nuplan_design.json"
OUT = paths.RESULTS / "external" / "side_numbers.json"
DELAYS = (s62.LATE_S, 1.5 * s62.LATE_S)


def shares(both: pd.DataFrame) -> dict:
    """The share of each class of lanes to the kerb among the rows of the SDC and of those beside it, and their difference; standard errors over segments."""
    who, segment = np.where(both["sdc"] == 1, 0, 1), pd.factorize(both["uid"])[0]
    size = np.zeros((segment.max() + 1, 2))
    np.add.at(size, (segment, who), 1.0)
    out = {}
    for k, name in enumerate(beside.CLASSES):
        inside = np.zeros_like(size)
        np.add.at(inside, (segment, who), (both["kerb"] == k).to_numpy(float))
        p = inside.sum(0) / size.sum(0)
        part = (inside - p * size) / size.sum(0)
        out[name] = {"sdc": round(float(p[0]), 4), "beside_it": round(float(p[1]), 4), "difference": round(float(p[0] - p[1]), 4),
                     "se": round(float(np.sqrt(((part[:, 0] - part[:, 1]) ** 2).sum())), 4)}
    return out


def late(d: pd.DataFrame, delay: float) -> np.ndarray:
    """[2, bands, 2]: rows and cut-ins of the human followers of d by H1's bands, as they are and with lag gaps too short by delay x the cutter's speed."""
    d, out = d[(d["sdc"] == 0) & (d["junction"] == 0)], np.zeros((2, lfl.BANDS, 2))
    gap, y = d["lag_gap"].to_numpy(float), d["y"].to_numpy(float)
    speed = np.digitize(d["v_c"], s62.s46.SPEED_CUTS)
    for i, g in enumerate((gap, gap - delay * d["v_c"].to_numpy(float))):
        seen = g > 0
        band = np.digitize(g, s62.s46.GAP_CUTS)[seen] * lfl.SPEEDS + speed[seen]
        out[i] = np.column_stack([np.bincount(band, minlength=lfl.BANDS), np.bincount(band, y[seen], minlength=lfl.BANDS)])
    return out


def mantel_haenszel(t: np.ndarray) -> float:
    (n0, e0), (n1, e1) = t[0].T, t[1].T
    w = np.maximum(n0 + n1, 1)
    return float((e1 * (n0 - e0) / w).sum() / (e0 * (n1 - e1) / w).sum())


def main() -> int:
    if sample.name() != "dev":
        raise SystemExit("development subset only")
    rows, shifted = [], {t: 0.0 for t in DELAYS}
    count = kerb.from_store(store.read_index("training_20s"))
    for p in nh.read_parts(s62.s46, set()):
        rows.append(beside.near_rows(p.h1, p.alike, p.records, count, every_instant=True))
        for t in DELAYS:
            shifted[t] = shifted[t] + late(p.h1, t)
    d = pd.concat(rows, ignore_index=True)
    segment = pd.factorize(d["uid"])[0]
    # No two segments share a map, so no other day tells of a lane, whatever `day` is; one day for all keeps the codes of beside.counted() within 64 bits.
    d = d.assign(now=segment.astype(np.int64) * 10_000 + d["step"].to_numpy(), unit=segment, street=0, day=0,
                 lane=pd.MultiIndex.from_arrays([segment, d["lane"]]).factorize()[0]).sort_values("now", kind="stable").reset_index(drop=True)
    both = beside.at_both(d[lfl.followers(d, "beside_sdc")])
    out = {"note": "WOMD development subset, outside junctions", "instants_with_both": int(both["now"].nunique()), "segments": int(both["uid"].nunique()),
           "rows": {"sdc": int((both["sdc"] == 1).sum()), "beside_it": int((both["sdc"] == 0).sum())}, "lanes": shares(both), "without_an_effect_of_the_sdc": {}}
    for name, lanes in json.loads(DESIGN.read_text())["odds_by_lane"].items():
        log = {k: v["log_odds_ratio"] for k, v in lanes["against_two_lanes_to_the_kerb"].items()}
        # by_place: the SDC and those beside it by the odds beside the ego, the others by those elsewhere
        where = np.where((d["sdc"] == 1) | lfl.followers(d, "beside_sdc"), "beside, ", "elsewhere, ") if name == "by_place" else np.full(len(d), "")
        odds = np.exp([log.get(f"{w}{beside.CLASSES[k]}", 0.0) for w, k in zip(where, d["kerb"], strict=True)])
        out["without_an_effect_of_the_sdc"][name] = {k: r["odds_ratio"] for k, r in s57.estimate(d, np.ones(len(d), dtype=bool), odds).items() if k in beside.ESTIMATORS}
    out["late_boxes"] = {f"{t:g} s": {"odds_ratio": round(mantel_haenszel(x), 4), "cut_ins": int(x[0, :, 1].sum())} for t, x in shifted.items()}
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(external.stamp(out), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
