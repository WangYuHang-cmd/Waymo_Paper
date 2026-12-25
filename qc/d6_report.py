"""The results of deviations D6 (confirmation part) and V4 (validation split) as Markdown tables for docs/, from figs/numbers.json
(the numbers of the manuscript, which figs/paper_numbers.py derives from the committed result files with the intervals of the reading).

    python qc/d6_report.py conf val dev        # samples as in figs/numbers.json: conf, val, dev; one block per sample

Every interval is 95%, with the largest of the errors over segments and over stretches of 250 m (sandwich and jackknife).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NAMES = {"conf": "Confirmation part (D6)", "val": "Validation split (V4)", "dev": "Development subset"}
ROWS = {"main": "`added`: the SDC against the humans beside it (D4's main comparison)", "place": "`by_place`: the same with the human followers at all places along the road",
        "own": "D5's `lane`: a human in the SDC's lane against one in a neighbour's", "beyond": "D5's `beyond_the_lane`: the SDC against a human in its lane",
        "total": "D5's `sdc_vs_beside`: the SDC against a human in a neighbour's lane"}
HELD = {"none": "as on file", "habit": "habit", "speed": "speeds", "room": "room", "hspeed": "habit and speeds", "drive": "speeds and room", "all": "all three",
        "curves": "all three, speeds and room as curves", "classes": "habit alone, in four classes"}
ERRORS = {"H1": "H1", "H2": "H2", "H3": "H3", "H4": "H4", "H5": "H5", "main": "`added`", "place": "`by_place`", "own": "`lane`", "beyond": "`beyond_the_lane`",
          "total": "`sdc_vs_beside`"}
LETTERS = {"main": "`added`", "place": "`by_place`", "own": "`lane`"}


def plain(s: str) -> str:
    """A number as the manuscript prints it, in Markdown"""
    for a, b in (("\\ensuremath{-}", "−"), ("~", " "), ("\\%", "%"), ("\\,", " "), ("$", "")):
        s = s.replace(a, b)
    return s


class Numbers:
    def __init__(self, file: Path):
        d = json.loads(file.read_text())
        self.n = d.get("numbers", d)

    def __call__(self, key: str) -> str:
        return plain(self.n[key]["text"]) if key in self.n else ""

    def both(self, key: str) -> str:
        return f"{self(key + '.or')} {self(key + '.ci')}".strip()


def table(head: list[str], rows: list[list[str]]) -> None:
    rows = [r for r in rows if any(c for c in r[1:])]
    if rows:
        print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for r in rows:
            print("| " + " | ".join(r) + " |")
        print()


def main(argv: list[str]) -> None:
    n = Numbers(Path(__file__).resolve().parents[1] / "figs" / "numbers.json" if len(argv) and not argv[0].endswith(".json") else Path(argv.pop(0)))
    for s in argv:
        if not n(f"street.{s}.n"):
            continue
        print(f"#### {NAMES[s]}\n")
        print(f"Stretches of 250 m with rows of H1: {n(f'street.{s}.n')}; a segment shares its own with {n(f'street.{s}.others')} others on average (the largest holds "
              f"{n(f'street.{s}.largest')} segments)." + (f" {n(f'shared.{s}.share')} of the segments lie on a stretch that also holds segments of the development subset."
                                                           if s == "conf" and n(f"shared.{s}.share") else "") + "\n")
        table(["Standard error over stretches against the one over segments", "250 m", "100 m", "500 m", "1,000 m", "Estimate's interval with the larger of the two (250 m)"],
              [[t, n(f"street.{s}.grow.{k}"), *(n(f"street.{s}.grow{m}.{k}") for m in (100, 500, 1000)), n(f"street.{s}.{k}.ci")] for k, t in ERRORS.items()])
        for o, what in (("", "completed cut-ins"), (".try", "attempts")):
            table([f"Odds ratio, {what}", *HELD.values()], [[t, *(n.both(f"left.{s}.{r}.{h}{o}") for h in HELD)] for r, t in ROWS.items()])
            table([f"Factor on the odds ratio, {what}", *list(HELD.values())[1:]], [[t, *(n.both(f"left.{s}.{r}.{h}{o}.change") for h in list(HELD)[1:])] for r, t in ROWS.items()])
            table([f"`by_place`, {what}", "with the two indicators alone", "all three"],
                  [["all instants", n.both(f"left.{s}.place.lane{o}"), n.both(f"left.{s}.place.all{o}")],
                   ["a human beside the SDC", n.both(f"left.{s}.place.lane.with{o}"), n.both(f"left.{s}.place.all.with{o}")],
                   ["nobody beside it", n.both(f"left.{s}.place.lane.without{o}"), n.both(f"left.{s}.place.all.without{o}")]])
        table(["Reading (letters of the log of deviations)", "Case"], [[t, n(f"left.{s}.case.{k}")] for k, t in LETTERS.items()])
        table(["How the SDC drives beside human followers", "SDC", "Humans beside it", "Difference (humans less the SDC)"],
              [[t, n(f"manner.{s}.{k}.sdc"), n(f"manner.{s}.{k}.beside"), f"{n(f'manner.{s}.{k}.less')} {n(f'manner.{s}.{k}.ci')}"] for k, t in
               (("speed", "speed, m/s"), ("room", "room to the vehicle ahead, m"), ("nobody", "nobody on record within 100 m ahead"), ("known", "room where both have somebody ahead, m"))])
        table(["`added` with the covariates of the registered models", "Cut-ins", "Attempts"],
              [[t, n.both(f"manner.{s}.{k}"), n.both(f"manner.{s}.{k}.try")] for k, t in (("total", "total model (as in D4)"), ("direct", "direct model (closing speed and accelerations as well)"))])
        table(["The lane on other trips", "The SDC", "Humans beside it", "Humans elsewhere"],
              [[t, *(n(f"habit.{s}.{w}.{k}") for w in ("sdc", "beside", "else"))] for k, t in
               (("share", "share of the other trips past the place in the lane of the row"), ("others", "other trips past the place, median"), ("none", "rows without another trip"))])
        if n(f"habit.{s}.slope.or"):
            print(f"How well the habit tells the lane of the SDC: odds ratio {n.both(f'habit.{s}.slope')} per unit; from the lowest class of the habit to the highest, "
                  f"{', '.join(n(f'habit.{s}.class{j}') for j in range(4))} of the rows are the SDC's.\n")


if __name__ == "__main__":
    main(sys.argv[1:])
