"""Score the labels of the manual review (qc/review_packet.py): how good is the detector, and as good ahead of the SDC as elsewhere?

    python qc/review_score.py --packet DIR LABELS.csv [LABELS2.csv]

Joins the exported labels with DIR/key.csv. By class and kind of follower: the answers to question 1, and the share that confirms the class among
the answers that are not "cannot tell" (completed: "changed"; returned: "returned"; other: not "none"; none: "none") with a Wilson interval; the
difference SDC - human with Newcombe's interval; the shares for the follower (question 2) and the onset (question 3), over the items whose class is
confirmed. With two raters: Cohen's kappa of question 1, and the shares by rater. Writes results/dev/review.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from womdcut import paths

CONFIRMS = {"completed": {"changed"}, "returned": {"returned"}, "other": {"changed", "returned"}, "none": {"none"}}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """Wilson's 95% interval of a share."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(mid - half, 4), round(mid + half, 4)]


def share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": round(k / n, 4) if n else None, "ci": wilson(k, n)}


def difference(a: dict, b: dict) -> dict | None:
    """Share a - share b with Newcombe's hybrid score interval (independent samples)."""
    if not (a["n"] and b["n"]):
        return None
    pa, pb = a["k"] / a["n"], b["k"] / b["n"]
    (la, ua), (lb, ub) = wilson(a["k"], a["n"]), wilson(b["k"], b["n"])
    return {"difference": round(pa - pb, 4), "ci": [round(pa - pb - math.hypot(pa - la, ub - pb), 4),
                                                    round(pa - pb + math.hypot(ua - pa, pb - lb), 4)]}


def kappa(a: pd.Series, b: pd.Series) -> float | None:
    """Cohen's kappa of two raters over the items both answered."""
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if not len(a):
        return None
    chance = float((a.value_counts(normalize=True) * b.value_counts(normalize=True)).fillna(0).sum())
    return round((float((a == b).mean()) - chance) / (1 - chance), 4) if chance < 1 else None


def score(d: pd.DataFrame) -> dict:
    """`d`: the key joined with one rater's labels (cls, follower_is_sdc, q1, q2, q3)."""
    out = {}
    for cls, x in d.groupby("cls"):
        r: dict = {}
        for name, g in (("sdc", x[x["follower_is_sdc"]]), ("human", x[~x["follower_is_sdc"]])):
            told = g[g["q1"].notna() & (g["q1"] != "unsure")]
            good = told[told["q1"].isin(CONFIRMS[cls])]
            r[name] = {"items": len(g), "labelled": int(g["q1"].notna().sum()), "answers": g["q1"].value_counts().to_dict(),
                       "confirmed": share(len(good), len(told)),
                       "follower_right": share(int((good["q2"] == "yes").sum()), int(good["q2"].isin(["yes", "no"]).sum())),
                       "onset_right": share(int((good["q3"] == "yes").sum()), int(good["q3"].isin(["yes", "early", "late"]).sum()))}
        for k in ("confirmed", "follower_right", "onset_right"):
            r[f"{k}_sdc_minus_human"] = difference(r["sdc"][k], r["human"][k])
        out[str(cls)] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("labels", type=Path, nargs="+")
    a = ap.parse_args(argv)
    key = pd.read_csv(a.packet / "key.csv", dtype={"item": str})
    raters = []
    for f in a.labels:
        lab = pd.read_csv(f, dtype=str)
        if set(lab["packet"]) != set(key["packet"].astype(str)):
            raise SystemExit(f"{f} belongs to another packet")
        raters.append(key.merge(lab[["item", "rater", "q1", "q2", "q3"]], on="item", how="left", validate="one_to_one"))
    res = {"packet": str(key["packet"].iloc[0]), "items": len(key),
           "raters": {f"rater_{i + 1}": score(d) for i, d in enumerate(raters)}}
    if len(raters) == 2:
        res["kappa_q1"] = kappa(raters[0]["q1"], raters[1]["q1"])
    out = paths.RESULTS / "dev" / "review.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
