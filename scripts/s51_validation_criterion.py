"""Stage 51: the criterion of the secondary replication on the validation split (prereg/ANALYSIS_PLAN.md, section 9).

    WOMD_SAMPLE=validation python scripts/s51_validation_criterion.py

Plan section 9: a hypothesis replicates on the validation split if the validation estimate has the same direction as
the confirmation estimate and the confirmation estimate lies inside the validation 95% interval. A frozen validation
run only: sample.name() must be 'validation', which runs the guard of womdcut.sample (the code of the tag
prereg-v1-validation or a documented deviation V<k> named by WOMD_ALLOW_DEVIATION, the pinned inputs, no arguments).
Reads two results of scripts/s50_confirmatory.py:
  confirmation  results/confirm/confirmatory.json; refused unless its bytes equal its version in the tag
                prereg-v1-validation (womdcut.sample.TAG_VALIDATION, read with git in womdcut.sample.REPO);
  validation    results/validation/confirmatory.json when the frozen s50 run completed (the file exists), otherwise
                confirmatory.<id>.json, the result of s50 under the deviation <id> this run names (a missing file is
                refused).
Refuses unless the provenance of each result names its sample at the start and at the end of its run. For each of
H1-H5:
  confirmation                         value (odds ratio for H1), ci95 and decision, as s50 reported them
  validation                           value, ci95, n_sdc and n_hdv, as s50 reported them (None when missing)
  estimable                            the validation estimate and its SE are numbers and finite; a hypothesis that
                                       is not estimable has the two comparisons below None and does not replicate
  same_direction                       the two estimates have the same sign on the scale of the test (log odds
                                       ratio for H1, the coefficient otherwise); an estimate of 0 has no direction
  confirmation_inside_validation_ci95  the confirmation estimate lies in the closed validation 95% interval on the
                                       scale of the test (estimate +- 1.96 SE, as s50 computes it before rounding)
  replicated                           both
The post hoc overlap results of the validation run (cluster_by_drive and independent_segments of s50's
post_hoc.overlap_D2) are copied as context, labelled not part of the criterion. Writes, through sample.output_file,
results/validation/criterion.json, or criterion.<id>.json under a deviation, once (an existing file is never
replaced): the files read and their sha256 (`inputs`), the deviation in the provenance of the validation result
(`validation_deviation`), the criterion, and the provenance of this run (sample.stamp); prints a table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from womdcut import paths, sample

HYPOTHESES = ("H1", "H2", "H3", "H4", "H5")
Z95 = 1.96                    # the 95% interval of s50.decide: estimate +- 1.96 SE
RESULT = "confirmatory.json"  # the file s50 writes in results/<sample>/ (confirmatory.<id>.json under a deviation)
CONFIRMATION = f"results/confirm/{RESULT}"
CRITERION = "same direction, and the confirmation estimate inside the validation 95% interval (plan section 9)"


def confirmation() -> bytes:
    """The bytes of the confirmation result; raises sample.NotFrozen unless they equal the file's version in the tag
    TAG_VALIDATION, so the estimates the criterion compares with are those frozen with the validation plan."""
    raw = (paths.RESULTS / "confirm" / RESULT).read_bytes()
    blob = f"{sample.TAG_VALIDATION}:{CONFIRMATION}"
    tagged = subprocess.run(["git", "-C", str(sample.REPO), "cat-file", "blob", blob], capture_output=True)
    if tagged.returncode != 0 or tagged.stdout != raw:
        raise sample.NotFrozen(f"{CONFIRMATION} differs from its version in {sample.TAG_VALIDATION}")
    return raw


def validation_file() -> Path:
    """The validation result the criterion reads (module docstring): results/validation/confirmatory.json when it
    exists or when this run names no deviation, otherwise confirmatory.<id>.json of the deviation <id> it names. The
    file may be missing: reading it then refuses the run."""
    frozen = paths.RESULTS / "validation" / RESULT
    dev_id = sample.deviation("validation")
    if frozen.exists() or dev_id is None:
        return frozen
    return frozen.with_name(f"{frozen.stem}.{dev_id}{frozen.suffix}")


def check_sample(result: dict, name: str, file: str) -> None:
    """Raise ValueError unless the provenance of the s50 result in `file` names the sample `name` at the start and at
    the end of its run."""
    prov = result["provenance"]
    named = {prov["at_start"]["sample"], prov["at_end"]["sample"]}
    if named != {name}:
        raise ValueError(f"{file} was computed on the samples {sorted(named)}, not on {name!r}")


def estimable(entry: dict) -> bool:
    """True when an s50 entry holds an estimate and an SE that are numbers and finite."""
    return all(isinstance(entry.get(k), int | float) and math.isfinite(entry[k]) for k in ("estimate", "se"))


def criterion(conf: dict, val: dict) -> dict:
    """Plan section 9's criterion for one hypothesis, from its s50 entries of the confirmation and validation runs
    (the validation entry empty when the result lacks the hypothesis)."""
    out = {"what": conf["what"], "confirmation": {k: conf[k] for k in ("value", "ci95", "decision")},
           "validation": {k: val.get(k) for k in ("value", "ci95", "n_sdc", "n_hdv")}, "estimable": estimable(val)}
    if not out["estimable"]:
        return {**out, "same_direction": None, "confirmation_inside_validation_ci95": None, "replicated": False}
    b, v, se = conf["estimate"], val["estimate"], val["se"]
    same = b * v > 0
    inside = v - Z95 * se <= b <= v + Z95 * se
    return {**out, "same_direction": bool(same), "confirmation_inside_validation_ci95": bool(inside),
            "replicated": bool(same and inside)}


def evaluate(conf: dict, val: dict) -> dict:
    """The criterion of H1-H5 and the context, from the s50 results of the confirmation and validation runs."""
    overlap = val["post_hoc"]["overlap_D2"]
    return {"criterion": CRITERION,
            "hypotheses": {h: criterion(conf["hypotheses"][h], val["hypotheses"].get(h, {})) for h in HYPOTHESES},
            "post_hoc_overlap": {"label": "not part of the criterion",
                                 "source": "post_hoc.overlap_D2 of the validation result (s50, deviation D2)",
                                 "cluster_by_drive": overlap["cluster_by_drive"],
                                 "independent_segments": overlap["independent_segments"]}}


def _interval(r: dict) -> str:
    return f"{r['value']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"


def _yes(x: bool | None) -> str:
    return "-" if x is None else ("yes" if x else "no")


def table(res: dict) -> str:
    """The criterion as a text table, one row per hypothesis."""
    lines = [f"validation result: {res['inputs']['validation']['file']} (deviation {res['validation_deviation']})",
             f"{'':4}{'confirmation':>28}{'validation':>28}{'n_sdc':>8}{'n_hdv':>8}{'same direction':>16}"
             f"{'inside ci95':>13}{'replicated':>12}"]
    for h, r in res["hypotheses"].items():
        v = r["validation"]
        shown = _interval(v) if r["estimable"] else "not estimable"
        lines.append(f"{h:4}{_interval(r['confirmation']):>28}{shown:>28}{v['n_sdc']!s:>8}{v['n_hdv']!s:>8}"
                     f"{_yes(r['same_direction']):>16}{_yes(r['confirmation_inside_validation_ci95']):>13}"
                     f"{_yes(r['replicated']):>12}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    if sample.name() != "validation":                      # runs the guard of the validation sample
        raise sample.NotFrozen("the criterion is computed by a frozen validation run only (WOMD_SAMPLE=validation)")
    out_file = sample.output_file("criterion.json")        # refuses before any work if the result exists
    conf_raw = confirmation()
    val_file = validation_file()
    val_raw = val_file.read_bytes()
    val_name = f"results/validation/{val_file.name}"
    conf, val = json.loads(conf_raw), json.loads(val_raw)
    check_sample(conf, "confirm", CONFIRMATION)
    check_sample(val, "validation", val_name)
    res = {"note": "secondary replication of H1-H5 on the validation split (plan section 9)",
           "inputs": {"confirmation": {"file": CONFIRMATION, "sha256": hashlib.sha256(conf_raw).hexdigest()},
                      "validation": {"file": val_name, "sha256": hashlib.sha256(val_raw).hexdigest()}},
           "validation_deviation": val["provenance"]["at_start"]["deviation"], **evaluate(conf, val)}
    stamped = sample.stamp(res)
    with open(out_file, "x") as fh:                        # "x": never replaces a file written meanwhile
        json.dump(stamped, fh, indent=1)
    print(table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
