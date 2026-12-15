"""Stage 47: where on the gap scale is the cut-in hazard in front of the SDC higher? DEVELOPMENT subset.

    python scripts/s47_dev_cutin_by_gap.py [--boot 1000]

Post hoc, after scripts/s45_dev_cutin_hazard.py and s46_dev_cutin_checks.py: in s45 the cut-in hazard in front of
the SDC fell with the lag gap (highest at 0-5 m) while the hazard in front of human followers rose with it. This
checks whether that pattern survives the two corrections of s46. Rows of s45 with the cutter within 60 m of the
SDC; for all rows and for the neither-mined stratum, per lag-gap band (0-5, 5-10, 10-20, 20-40, >40 m): cut-ins
per 1,000 opportunity-seconds of each group (full risk set, every weight 1), and the Mantel-Haenszel odds ratio within segment x
cutter-speed band (s46.mh_segments per stored part, s46.mh_combine; segment bootstrap; deviation D1, memory
only). Writes results/dev/cutin_by_gap.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from womdcut import sample

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s46", _here / "s46_dev_cutin_checks.py")
s46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s46)
BANDS = ("0-5 m", "5-10 m", "10-20 m", "20-40 m", ">40 m")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out_file = sample.output_file("cutin_by_gap.json")      # refuses before any work if a confirmation result exists
    rows, acc, segs = 0, {}, {}
    for d in s46.s45.parts():                                 # part by part (deviation D1: memory)
        d = d[d["sdc_dist"] <= 60].assign(gb=lambda z: np.digitize(z["lag_gap"], s46.GAP_CUTS))
        rows += len(d)
        for mining, x in (("all", d), ("neither_mined", d[d["mining"] == "neither"])):
            for b in range(len(BANDS)):
                g = x[x["gb"] == b]
                for grp, sel in (("sdc", g["sdc"] == 1), ("hdv", g["sdc"] == 0)):
                    s_ = acc.setdefault((mining, b, grp), [0, 0.0, 0.0])
                    s_[0] += int(g.loc[sel, "y"].sum())
                    s_[1] += float(g.loc[sel, "weight"].sum())
                    s_[2] += float((g.loc[sel, "y"] * g.loc[sel, "weight"]).sum())
                segs.setdefault((mining, b), []).append(s46.mh_segments(g))
    res: dict = {"note": sample.describe() + "; post hoc", "rows": rows}
    for mining in ("all", "neither_mined"):
        out = {}
        for b, name in enumerate(BANDS):
            r = {}
            for grp in ("sdc", "hdv"):
                y, w, yw = acc[(mining, b, grp)]
                r[grp] = [y, round(float(1000 * yw / (0.5 * w)), 2)]
            r["within_segment"] = s46.mh_combine(segs[(mining, b)], a.boot)
            out[name] = r
        res[mining] = out
    with open(out_file, "w") as fh:
        json.dump(sample.stamp(res), fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
