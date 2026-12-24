"""Stage 54: is the excess of cut-ins in front of the SDC one in front of its lane? Deviations D5 and V3.

    python scripts/s54_lane_match.py [--parts N]                       # development subset: results/dev/lane_match.json
    WOMD_SAMPLE=confirm WOMD_ALLOW_DEVIATION=D5 python scripts/s46_dev_cutin_checks.py        # held-out data: the guard reads them only from a
    WOMD_SAMPLE=validation WOMD_ALLOW_DEVIATION=V3 python scripts/s46_dev_cutin_checks.py     # script of the tag, which hands over to this one

Post hoc: written when the results of D4 and V2 were known. The rows are those of scripts/s46_dev_cutin_checks.py (stored opportunities,
lane-change attempts, vehicle records, lane changes); the scenarios with an event are read again from the store, for the lanes on the map.
  womdcut.lane_match         the lane of the SDC against that of the vehicles beside it, told by human followers farther along the road
  lanes_to_the_kerb          womdcut.beside: the main comparison of D4 with the number of lanes between the follower and the kerb held constant
D4's main comparison and its control of the lane are computed again on the way, the control by D4's own rule (d4s_control). Unless both equal those on
file (to TOL) nothing is printed or written. --parts N: only the first N stored parts, a trial that writes nothing (development subset only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from womdcut import beside, drives, kerb, lane_match, paths, sample, store

D4 = {"dev": "cutin_checks.json", "confirm": "cutin_checks.D4.json", "validation": "cutin_checks.V2.json"}
SPLIT = sample.split() if hasattr(sample, "split") else "training_20s"        # the guard of the confirmation part (tag prereg-v1) has no split()
TOL = 1e-6                                                                   # of a log odds ratio, against D4's on file


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def lanes_to_the_kerb(acc: dict) -> dict:
    """womdcut.beside for the rows collected: all its estimators but that by other days, which needs segments that share a map, and how the lanes are spread."""
    c = beside.Comparison(acc)
    return {"lanes": c.lanes(), **{outcome: {name: c.odds(name, outcome) for name, (_, lanes) in beside.ESTIMATORS.items() if lanes != "other_days"} for outcome in ("completed", "attempts")}}


def d4s_control(acc: dict) -> dict:
    """D4's control of the lane by D4's rule: of the human followers 15 to 40 m ahead of the SDC, those less than record_loss.BESIDE_LAT across its heading
    against all others. lane_match leaves out a follower that is as near to the lane of a vehicle beside the SDC as to the SDC's (`near_both`, rows at the
    instants with an event); D4 counts it in the SDC's lane."""
    rows, weigh = lane_match.frames(acc)["ahead_15_40_m"], lane_match.curves(acc["records"], "ahead_15_40_m")
    own, out = (rows["group"] == 0).to_numpy(), {"rows": len(rows), "near_both": int((rows["place"] == lane_match.UNTOLD).sum())}
    for outcome in lane_match.OUTCOMES:
        r = lane_match.fit([lane_match.block(rows, own, weigh, outcome)])
        out[outcome] = lane_match.odds(r["log"][0], r["cov"][0, 0], r["converged"]) if r else {"log_odds_ratio": None}
    return out


def differs(res: dict, d4: dict) -> list[str]:
    """What of D4's main comparison and of its control of the lane is not as on file (the block post_hoc_h1_like_for_like of s46)."""
    pairs = {"the main comparison": (res["main"], d4["designs"]["outside_junctions"]["beside_sdc"]),
             "the control of the lane": (res["d4s_control"], d4["lane_control"]["outside_junctions"])}
    return [f"{what} ({outcome})" for what, (new, old) in pairs.items() for outcome in lane_match.OUTCOMES
            if new[outcome]["log_odds_ratio"] is None or abs(new[outcome]["log_odds_ratio"] - old[outcome]["conditional_logit"]["log_odds_ratio"]) > TOL]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=None)
    a = ap.parse_args(argv)
    if a.parts is not None and sample.name() != "dev":
        raise SystemExit("--parts is for the development subset")
    out_file = sample.output_file("lane_match.json")                        # refuses before any work if a frozen result exists
    s46 = _script("s46_dev_cutin_checks")
    index = store.read_index(SPLIT)
    tell, count = lane_match.from_store(index), kerb.from_store(index)
    acc, near = {}, {}
    files, filters = s46.s45._paths()
    if isinstance(filters, bool):                                           # the branch of D4's run: the flag of the subset, not the filter
        filters = [("dev", "==", filters)]
    for path, d in zip(files[:a.parts], s46.s45.parts(), strict=False):
        h1 = d[(d["sdc_dist"] <= s46.NEAR) & (d["mining"] == "neither")]
        raw, att, rec = s46.companions(path, filters)
        x = s46.alike(h1, raw, att, rec, s46.lane_changes(path))
        lane_match.collect(acc, x.assign(follower_id=h1["follower_id"].to_numpy()), rec, tell)
        beside.collect(near, h1, x, rec, count)
    res = {"note": sample.describe() + "; post hoc, deviations D5 and V3", **lane_match.estimates(acc),
           "main_checks": lane_match.main_checks(acc, drives.components(SPLIT)), "lanes_to_the_kerb": lanes_to_the_kerb(near),
           "d4s_control": d4s_control(acc)}
    if a.parts is None:
        with open(paths.CODE / "results" / sample.name() / D4[sample.name()]) as fh:
            if bad := differs(res, json.load(fh)["post_hoc_h1_like_for_like"]):
                raise SystemExit(f"not as in {D4[sample.name()]}: {', '.join(bad)}. Nothing is shown or written.")
        with open(out_file, "w") as fh:
            json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
