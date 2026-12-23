"""Stage 54: is the excess of cut-ins in front of the SDC one in front of its lane (womdcut.lane_match)? Deviations D5 and V3.

    python scripts/s54_lane_match.py [--parts N]        # results/<sample>/lane_match.json

Post hoc: written when the results of D4 and V2 were known. The rows are those of scripts/s46_dev_cutin_checks.py (stored opportunities,
lane-change attempts, vehicle records, lane changes); the scenarios with an event are read again from the store, for the lanes on the map.
The main comparison of D4 is computed again on the way and must come out as in its own file. --parts N: only the first N stored parts, a
trial that writes nothing (development subset only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from womdcut import drives, lane_match, paths, sample, store

D4 = {"dev": "cutin_checks.json", "confirm": "cutin_checks.D4.json", "validation": "cutin_checks.V2.json"}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=None)
    a = ap.parse_args(argv)
    if a.parts is not None and sample.name() != "dev":
        raise SystemExit("--parts is for the development subset")
    out_file = sample.output_file("lane_match.json")                        # refuses before any work if a frozen result exists
    s46 = _script("s46_dev_cutin_checks")
    index = store.read_index(sample.split())

    def tell(rows: pd.DataFrame, beside: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), lane_match.UNTOLD)
        for uid, at in rows.groupby("uid").indices.items():
            out[at] = lane_match.tell_by_map(store.load_scenario(int(uid), index=index), rows.iloc[at], beside[beside["uid"] == uid])
        return out

    acc: dict = {}
    files, filters = s46.s45._paths()
    for path, d in zip(files[:a.parts], s46.s45.parts(), strict=False):
        h1 = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither")]
        raw, att, rec = s46.companions(path, filters)
        x = s46.alike(h1, raw, att, rec, s46.lane_changes(path)).assign(follower_id=h1["follower_id"].to_numpy())
        lane_match.collect(acc, x, rec, tell)
    res = {"note": sample.describe() + "; post hoc, deviations D5 and V3", **lane_match.result(acc, drives.components(sample.split()))}
    print(json.dumps(res, indent=1))
    if a.parts is not None:
        return 0
    with open(paths.CODE / "results" / sample.name() / D4[sample.name()]) as fh:
        d4 = json.load(fh)["post_hoc_h1_like_for_like"]["designs"]["outside_junctions"]["beside_sdc"]
    for outcome, r in res["main"].items():
        if abs(r["log_odds_ratio"] - d4[outcome]["conditional_logit"]["log_odds_ratio"]) > 1e-6:
            raise SystemExit(f"the main comparison ({outcome}) is not that of {D4[sample.name()]}: {r}")
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
