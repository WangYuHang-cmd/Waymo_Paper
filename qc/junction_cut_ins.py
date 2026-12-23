"""What the cut-ins counted in junctions are: was the follower already behind the cutter? Development subset only, descriptive.

    python qc/junction_cut_ins.py            # results/dev/junction_cut_ins.json

In a junction the lanes of the map are turning paths, and several of them can start from one lane. Where two cars follow each other into
such a lane and the car ahead takes another path than the one assigned to the car behind, it leaves that car's lane; if its new path has
the car behind as its nearest follower, H1 counts a cut-in, although nothing was cut in. Rows: the cut-ins of deviation D4's comparison
(womdcut.like_for_like, near rows of the SDC and of the human followers beside it), in junctions and outside them. already_behind: at the
row's instant, by the online lane estimate, the follower is the nearest vehicle behind the cutter in the cutter's lane A, or its lane is A
or up to two links before it and also the target lane B or up to two links before that one, so that both paths start from where it drives.
"""
from __future__ import annotations

import argparse
import importlib.util
import json

import numpy as np
import pandas as pd

from womdcut import kinematics as km
from womdcut import laneassoc as la
from womdcut import lanegraph as lg
from womdcut import like_for_like as lfl
from womdcut import paths, sample, store
from womdcut.opportunity import MAX_BEHIND, _Occupancy
from womdcut.scenario import ScenarioArrays

OUT = paths.CODE / "results" / "dev" / "junction_cut_ins.json"


def leads_to(g: lg.LaneGraph, lane: int) -> set[int]:
    """The lane and the lanes up to two links before it."""
    before = {int(p) for p in g.pred[lane]}
    return {lane} | before | {int(q) for p in before for q in g.pred[p]}


def already_behind(s: ScenarioArrays, k: km.Kinematics, cutter: int, follower: int, t: float, lane_a: int, lane_b: int) -> bool:
    """cutter, follower: object ids; lane_a, lane_b: lane ids of the map; t: the row's instant, s."""
    g = lg.build(s.map)
    a = la.associate(s, g, k)
    c, f = (int(np.flatnonzero(s.object_id == i)[0]) for i in (cutter, follower))
    u = int(np.argmin(np.abs(s.timestamps - t)))
    on = np.flatnonzero(s.is_vehicle & k.ok[:, u] & (a.lane_c[:, u] >= 0))
    lanes = _Occupancy(a.lane_c[on, u].astype(np.int64), a.s_c[on, u], on)
    if lanes.behind(g, int(a.lane_c[c, u]), float(a.s_c[c, u]), MAX_BEHIND, c)[0] == f:
        return True
    where = int(a.lane_c[f, u])
    return all(where in leads_to(g, g.lane_index(b)) for b in (lane_a, lane_b))


def cut_ins(limit: int | None = None) -> pd.DataFrame:
    """The counted cut-ins: uid, t, cutter_id, follower_id, lane_a, lane_b, sdc, junction."""
    spec = importlib.util.spec_from_file_location("s46", paths.CODE / "scripts" / "s46_dev_cutin_checks.py")
    s46 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s46)
    files, filters = s46.s45._paths()
    out = []
    for path in files[:limit]:
        d = s46.s45._derive(s46.s45._part(path, [*s46.s45.FULL, *({"lane_b"} - set(s46.s45.FULL))], filters).copy(), lean=False)
        h1 = d[(d["mining"] == "neither") & (d["sdc_dist"] <= s46.NEAR)].reset_index(drop=True)
        x = s46.alike(h1, *s46.companions(path, filters), s46.lane_changes(path))
        keep = (x["y"] == 1).to_numpy() & x["near"].to_numpy(bool) & lfl.followers(x, "beside_sdc")
        out.append(h1.loc[keep, ["uid", "t", "cutter_id", "follower_id", "lane_a", "lane_b", "sdc", "junction"]])
    return pd.concat(out, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=int, default=None, help="only the first PARTS stored parts (a trial; writes nothing)")
    a = ap.parse_args(argv)
    if sample.name() != "dev":
        raise SystemExit("this check uses the development subset only")
    x = cut_ins(a.parts)
    index, hit = store.read_index(sample.split()), []
    for uid, rows in x.groupby("uid", sort=False):
        s = store.load_scenario(int(uid), index=index)
        k = km.smooth(s)
        hit += [(r.Index, already_behind(s, k, int(r.cutter_id), int(r.follower_id), float(r.t), int(r.lane_a), int(r.lane_b))) for r in rows.itertuples()]
    x["already_behind"] = pd.Series(dict(hit)).astype(bool)
    res = {"note": __doc__.strip()}
    for road, inside in (("in_junctions", 1), ("outside_junctions", 0)):
        res[road] = {}
        for who, sdc in (("sdc", 1), ("beside", 0)):
            q = x[(x["junction"] == inside) & (x["sdc"] == sdc)]
            res[road][who] = {"cut_ins": int(len(q)), "already_behind": int(q["already_behind"].sum())}
    print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))
    if a.parts is None:
        with open(OUT, "w") as fh:
            json.dump(sample.stamp(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
