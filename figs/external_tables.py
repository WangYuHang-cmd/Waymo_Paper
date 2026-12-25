"""docs/EXTERNAL_TABLES.md: every estimate of the checks outside WOMD, from the two files in results/external.

    python figs/external_tables.py                                      # after the final runs
    python figs/external_tables.py --nuplan FILE --tgsim FILE --out FILE   # other files, such as the dry runs

One table per block of scripts/s62_nuplan_h1.py (nuPlan) and scripts/s63_tgsim_bench.py (TGSIM), one row per estimate in the order of the file: its path
in the block, the estimate with its 95% interval, the events it rests on, and its ratio to WOMD's estimate or difference from it. A secondary odds ratio
from fewer than 15 cut-ins of a kind is marked `few` by s62; the plan gives the numbers of cut-ins only (also for what was fitted with it). Where s63 gives an odds ratio without an interval (the
estimate without one of the blocks does not exist, so there is no standard error) the row says so, and `none` where the odds ratio itself does not exist.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
NUPLAN, TGSIM, OUT = ROOT / "results/external/nuplan_h1.json", ROOT / "results/external/tgsim_bench.json", ROOT / "docs/EXTERNAL_TABLES.md"
BESIDE = ("over_womd", "minus_womd", "womd", "over_both_womd_samples")          # shown in the row of the estimate that they belong to
NOTES = {                                                                      # which errors stand behind the intervals of a block (plan, section 3)
    "first_question": "Errors over the day of a vehicle and the stretch of road, Student's t.",
    "second_question": "Errors over the day of a vehicle and the stretch of road, Student's t; H3 with the ego's values as if detected, and by its own track.",
    "attempts_by_the_same_rule": "Secondary. Errors over the day of a vehicle and the stretch of road, Student's t.",
    "estimators": "Secondary, not corrected for multiple tests. Errors over the day of a vehicle and the stretch of road, Student's t.",
    "taken_apart": "Secondary, not corrected for multiple tests. Errors over the day of a vehicle and the stretch of road, Student's t.",
    "by_city": "Secondary, not corrected for multiple tests. Errors over the day of a vehicle and the stretch of road, Student's t.",
    "lane": "Secondary, not corrected for multiple tests. Errors over the days of each vehicle ALONE and the normal distribution, as on WOMD: these intervals are narrower than those of the first question.",
    "registered": "Secondary, not corrected for multiple tests. Errors over the days of each vehicle ALONE (a bootstrap), as on WOMD.",
    "like_for_like": "Secondary, not corrected for multiple tests. Errors over the days of each vehicle ALONE and the normal distribution, as on WOMD: these intervals are narrower than those of the first question "
                     "(D4's main comparison, `designs, outside_junctions, beside_sdc, completed, conditional_logit`, is `completed, beside` in the block `estimators`, there with the errors of the first question).",
    "responses": "H2 to H4 are decided in the block `second_question`. H3 here is by the ego's OWN track, not the version that the plan decides. Errors over the day of a vehicle and the stretch of road, Student's t.",
    "responses_near_the_ego": "Secondary, not corrected for multiple tests. H3 by the ego's OWN track. Errors over the days of each vehicle ALONE and the normal distribution, as on WOMD: `all` is the estimate of the "
                              "second question with these narrower intervals, which decide nothing.",
}
MORE = {"taken_apart": ("lanes", "how_the_ego_drives", "without_one_day_of_a_vehicle", "without_one_stretch", "drives_that_met_as_one")}          # their numbers that are no odds ratio
PLAIN = ("data", "rows", "attempts", "windows", "cars", "blocks", "counts", "records", "coverage", "provenance")          # blocks of numbers without intervals


def reach(x: dict) -> float:
    """How many standard errors a 95% interval goes to either side: by Student's t distribution where the node has the degrees of freedom."""
    return float(student.ppf(0.975, x["df"])) if x.get("df") else 1.96


def fix(v: float, digits: int) -> str:
    """Halves away from zero on the stored decimal digits, as figs/paper_numbers.py rounds for the paper and qc/external_report.py for docs/EXTERNAL.md."""
    return f"{Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):f}"


def interval(ci: list[float], digits: int) -> str:
    return f"[{fix(ci[0], digits)}, {fix(ci[1], digits)}]"


def estimate(x: dict) -> str | None:
    """The estimate of a node with its 95% interval, None if the node is none."""
    if "log_odds_ratio" in x:
        if x.get("few") or x["log_odds_ratio"] is None:
            return "too few" if x.get("few") else "none"
        return f"{fix(math.exp(x['log_odds_ratio']), 2)} {interval(x['ci95'], 2)}"
    if "estimate" in x and "se" in x:
        b, se = x["estimate"], x["se"]
        return "none" if b is None else f"{fix(b, 3)} {interval(x.get('ci95') or [b + s * reach(x) * se for s in (-1, 1)], 3)}"
    if "value" in x and "ci95" in x:
        digits = 2 if "log" in x else 3
        return f"{fix(x['value'], digits)} {interval(x['ci95'], digits)}"
    if x.get("bare"):                                                           # s63: no estimate, or one whose standard error does not exist
        return "none" if x.get("value") is None else f"{fix(x['value'], 2)} (no interval)"
    return None


def events(x: dict) -> str:
    """The numbers of events of each kind, as the file has them."""
    n = x.get("events_in_those_strata") or x.get("events") or [x[k] for k in ("n_sdc", "n_hdv") if k in x]
    return " / ".join(f"{v:g}" for v in (n.values() if isinstance(n, dict) else n if isinstance(n, list) else [n]))


def beside(x: dict) -> str:
    """The ratio to WOMD's estimate, or the difference from it."""
    r = x.get("over_womd") or x.get("minus_womd")
    if not r or x.get("few"):
        return ""
    if "log_ratio" in r:
        return f"{fix(math.exp(r['log_ratio']), 2)} {interval(r['ci95'], 2)}"
    return estimate(r) or ""


def rows(x: object, path: tuple[str, ...] = ()) -> Iterator[tuple[str, dict]]:
    """Every estimate at or below x with its path."""
    if isinstance(x, dict):
        if estimate(x) is not None:
            yield ", ".join(path), x
        for k, v in x.items():
            if x.get("few") and k in ("lanes_to_the_kerb", "held"):             # the same fit on too few cut-ins
                continue
            if k == "odds_ratio" and isinstance(v, dict):                       # s63: the odds ratio with its events beside it
                yield ", ".join(path), {**v, "events": x.get("events"), "bare": "ci95" not in v}
            elif k == "above_the_one_without":                                  # s62: with the speeds, or these and the room, held against the one without
                if v and not x.get("few"):
                    yield ", ".join((*path, "over the one without them")), {"value": math.exp(v["log"]), "log": v["log"],
                                                                            "ci95": [math.exp(v["log"] + s * reach(x) * v["se"]) for s in (-1, 1)]}
            elif k not in BESIDE or estimate(x) is None:                        # s63 has a view called "womd"
                yield from rows(v, (*path, str(k)))


def block(name: str, x: object) -> list[str]:
    """The table of one block, no lines if it holds no estimate."""
    found = list(rows(x))
    if not found:
        return []
    wide = any(beside(r) for _, r in found)
    head = ["estimate of", "value [95% interval]", "events", *(["against WOMD's"] if wide else [])]
    note = [NOTES[name], ""] if name in NOTES else []
    lines = [f"### {name}", "", *note, "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join([path or "(the block)", estimate(r), events(r), *([beside(r)] if wide else [])]) + " |" for path, r in found] + [""]


def question(x: dict) -> dict:
    """The first question of the plan in the form of the other blocks: its estimate is given whatever it rests on, with both ratios to WOMD's."""
    n1 = {k: v for k, v in x["N1"].items() if k != "few"}
    both = x.get("over_both_womd_samples")
    return {"N1": {**n1, "over_womd": x.get("over_womd")}, **({"N1 against the mean of WOMD's two samples": {**n1, "lanes_to_the_kerb": None, "over_womd": both}} if both else {})}


def numbers(name: str, x: object) -> list[str]:
    """A block of plain numbers as it is in the file."""
    return [f"### {name}", "", "```json", json.dumps(x, indent=1), "```", ""]


def others(name: str, b: dict) -> list[str]:
    """What a block holds beside odds ratios and differences: shares of lanes, how the ego drives, the errors by complete refits, the number of clusters."""
    found = {k: {i: v for i, v in b[k].items() if k in ("lanes", "how_the_ego_drives") or i in ("units", "without_an_estimate", "se_by_refits", "se_over_days", "se_over_stretches", "by_city")}
             for k in MORE.get(name, ()) if b.get(k)}
    return ["Its other numbers:", "", "```json", json.dumps(found, indent=1), "```", ""] if found else []


def document(nuplan: dict | None, tgsim: dict | None) -> str:
    out = ["# Every estimate of the checks outside WOMD", "", "Generated by `figs/external_tables.py` from `results/external/`; the readings are in `docs/EXTERNAL.md`, the plan is",
           "`prereg/EXTERNAL_PLAN.md`. Events: ahead of (or after a cut-in ahead of) the recording vehicle / of the human followers it is compared with, in the order of the file.", ""]
    for title, x in (("nuPlan (`nuplan_h1.json`)", nuplan), ("TGSIM (`tgsim_bench.json`)", tgsim)):
        if x is None:
            continue
        out += [f"## {title}", ""]
        for name, b in x.items():
            if name in PLAIN and name != "provenance" and not list(rows(b)):
                out += numbers(name, b)
            elif isinstance(b, dict) and "N1" in b:
                out += [*block(name, question(b)), f"Reading: {b['reading']['row']}.", ""]
            else:
                out += block(name, b)
                out += others(name, b) if isinstance(b, dict) else []
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nuplan", type=Path, default=NUPLAN)
    ap.add_argument("--tgsim", type=Path, default=TGSIM)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    found = [json.loads(p.read_text()) if p.exists() else None for p in (a.nuplan, a.tgsim)]
    if found == [None, None]:
        print("no result of the external plan yet")
        return 1
    a.out.write_text(document(*found))
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
