"""The guard of the analyses of external datasets (prereg/EXTERNAL_PLAN.md): development runs or the one final run.

Set by the environment variable WOMD_EXTERNAL (name()):
  dev    (default) the development site of TGSIM; results go to results/external/dev/ and may be rewritten;
  final  all sites, read once after the plan was frozen by the git tag TAG; results go to results/external/.

This is womdcut.sample for data that is not WOMD: the same checks with the same helpers, against a tag, a manifest and
deviation ids of its own (womdcut/sample.py is unchanged, and WOMD_SAMPLE has no part in it). A final run is allowed only if
(check_frozen, once per process)
  - TAG exists and contains the manifest of the inputs, prereg/data_manifest_external.json;
  - the running script is a file under `scripts/` of this checkout that is in the tag, run as the main program without
    arguments (womdcut.sample._script_problem);
  - the guard files (GUARD) equal the tag's, always;
  - `scripts/`, `womdcut/` and the top-level *.py files equal the tag and hold no untracked files, unless the run names a
    documented deviation with WOMD_ALLOW_DEVIATION=X<n>, a heading `## X<n>` in prereg/DEVIATIONS.md; naming one when the code
    equals the tag is refused;
  - every input of INPUTS has the size and the sha256 of the manifest, and the manifest lists nothing else (problems()).
A result of a final run is written once; under a deviation its name gets the id (`tgsim_bench.X1.json`). Its provenance names the
commit the tag points to. In every mode the running checkout must be the one that womdcut.paths names (WOMD_CODE): otherwise
inputs and results would be those of another checkout.

INPUTS lists what final runs read, as (root, pattern): a path below the root, or a glob pattern such as
("fast", "external/nuplan/events/*.parquet") that must match at least one file. Add the tables of another dataset here before
the freeze, then write the manifest (scripts/s64_external_manifest.py). require() makes a script name its inputs, so that one
that is not pinned is noticed. Worker processes must not call this module: a script asks name() once and passes it on.
"""
from __future__ import annotations

import functools
import json
import os
import re
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from womdcut import manifest, paths, sample, tgsim
from womdcut.sample import NotFrozen

TAG = "prereg-v1-external"
MODES = ("dev", "final")
MANIFEST_REL = "prereg/data_manifest_external.json"
STARTS = "final_starts.jsonl"           # in results/external/: when a final run was started, and what it was to write
GUARD = (MANIFEST_REL, "prereg/EXTERNAL_PLAN.md", "womdcut/external.py", "womdcut/sample.py", "womdcut/manifest.py")     # never excused by a deviation
DEVIATION_ID = re.compile(r"X[1-9][0-9]*")

INPUTS: tuple[tuple[str, str], ...] = (
    # TGSIM: cleaned rows and road geometry of every site (scripts/s61_tgsim_tables.py)
    *(("fast", f"external/tgsim/parquet/{site}{part}.parquet") for site in tgsim.SITES for part in ("", "_road")),
    # the measurement bench: error model, losses, heights and distances of WOMD's tracks, and the results it is compared with
    ("repo", "results/external/womd_repeatability.json"),
    ("repo", "results/external/dev/vantage_calibration.json"),
    ("repo", "results/dev/cutin_checks.json"),
    # nuPlan val and test: store and links (scripts/s60_nuplan_ingest.py), tables (s20, s22, s25, s58), the logs that mini holds too
    ("fast", "external/nuplan_valtest/store/index/nuplan_seg.parquet"),
    ("fast", "external/nuplan_valtest/links/nuplan_seg.parquet"),
    *(("fast", f"external/nuplan_valtest/store/nuplan_seg/{t}/*.parquet") for t in ("tracks", "maps")),
    *(("fast", f"external/nuplan_valtest/derived/v1/{t}/nuplan_seg/*.parquet") for t in ("events", "opportunity", "attempts", "records")),
    ("fast", "external/nuplan_valtest/derived/v1/cars_seen_twice.parquet"),
    ("repo", "prereg/nuplan_logs_in_mini.json"),
    ("repo", "prereg/nuplan_cars_that_met.json"),
    # the results on WOMD's confirmation part that both are set beside, and the main comparison on its other sample
    *(("repo", f"results/confirm/{name}.json") for name in ("confirmatory", "cutin_checks.D4", "headway_recovery.D4", "lane_match.D5")),
    ("repo", "results/validation/cutin_checks.V2.json"),
)


def _roots() -> dict[str, Path]:
    return {"data": paths.DATA, "fast": paths.FAST, "repo": paths.CODE}


# ---- the inputs ---------------------------------------------------------------------------------

def input_files() -> tuple[dict[str, Path], list[str]]:
    """({"root:path below it": file}, problems) of INPUTS as they are on disk; a missing file, or a pattern without a match, is a
    problem."""
    files, problems = {}, []
    for root, pattern in INPUTS:
        base = _roots()[root]
        found = sorted(base.glob(pattern)) if any(c in pattern for c in "*?[") else [base / pattern]
        found = [p for p in found if p.is_file()]
        if not found:
            problems.append(f"{root}:{pattern} missing")
        files.update({f"{root}:{p.relative_to(base).as_posix()}": p for p in found})
    return files, problems


def _state(p: Path) -> dict:
    return {"size": p.stat().st_size, "sha256": manifest._sha256(p)}


def manifest_file() -> Path:
    """The manifest of the checkout whose code runs (the one the tag is compared with)."""
    return sample.REPO / MANIFEST_REL


def collect() -> dict:
    """The current state of the inputs in the form of the manifest: size and sha256 per file, versions of the libraries."""
    files, _ = input_files()
    return {"inputs": {k: _state(p) for k, p in sorted(files.items())}, "software": manifest.software()}


def problems() -> list[str]:
    """What differs between the inputs on disk and the manifest: missing, changed and unlisted files; empty when all is well."""
    m = manifest_file()
    if not m.exists():
        return [f"{MANIFEST_REL} missing"]
    then = json.loads(m.read_text())["inputs"]
    files, out = input_files()
    out += [f"{k} not in the manifest" for k in sorted(set(files) - set(then))]
    for k in sorted(then):
        if k not in files:
            out.append(f"{k} in the manifest but not among the inputs")
        elif files[k].stat().st_size != then[k]["size"] or manifest._sha256(files[k]) != then[k]["sha256"]:
            out.append(f"{k} changed")
    return out


def write_manifest(force: bool = False) -> dict:
    """Write the manifest from the current inputs. Refuses missing inputs and, without `force`, an existing manifest."""
    m = manifest_file()
    if m.exists() and not force:
        raise FileExistsError(f"{m} exists; it pins the inputs of the final run (use --force only before the freeze)")
    _, missing = input_files()
    if missing:
        raise RuntimeError(f"{len(missing)} input problems: {missing[:5]}")
    now = collect()
    m.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
    return now


def require(files: Iterable[Path]) -> None:
    """Raise NotFrozen if a file a script is about to read is not among INPUTS (in every mode, so that it shows before the
    freeze)."""
    known = {p.resolve() for p in input_files()[0].values()}
    unknown = [str(p) for p in files if Path(p).resolve() not in known]
    if unknown:
        raise NotFrozen(f"not pinned by womdcut.external.INPUTS: {unknown[:5]}")


# ---- the guard ----------------------------------------------------------------------------------

@functools.cache
def deviation() -> str | None:
    """The documented deviation X<n> a final run names (WOMD_ALLOW_DEVIATION), or None."""
    dev_id = os.environ.get("WOMD_ALLOW_DEVIATION", "").strip()
    if not dev_id:
        return None
    if not DEVIATION_ID.fullmatch(dev_id):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} is not a deviation of the external analyses (X1, X2, ...)")
    log = sample.REPO / "prereg" / "DEVIATIONS.md"
    if not log.exists() or not re.search(rf"^## {dev_id}[ \t]*$", log.read_text(), re.M):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} has no heading '## {dev_id}' in prereg/DEVIATIONS.md")
    return dev_id


@functools.cache
def check_frozen() -> None:
    """Raise NotFrozen unless code and inputs of this run equal the frozen version (module docstring). Once per process."""
    if sample._git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        raise NotFrozen(f"the final run needs the frozen plan (git tag {TAG})")
    if sample._git("cat-file", "-e", f"{TAG}:{MANIFEST_REL}").returncode != 0:
        raise NotFrozen(f"{TAG} does not contain {MANIFEST_REL}: the inputs are not pinned by the freeze")
    problem = sample._script_problem(TAG)
    if problem:
        raise NotFrozen(f"the final run is a run of a frozen script: {problem}")
    if sample._git("diff", "--quiet", TAG, "--", *GUARD).returncode != 0:
        raise NotFrozen(f"{', '.join(GUARD)} differ from {TAG}; the guard and the pinned inputs cannot change")
    changed = sample._git("diff", "--quiet", TAG, "--", *sample.CODE).returncode != 0
    untracked = sample._git("ls-files", "--others", "--exclude-standard", "--", *sample.CODE).stdout.split()
    dev_id = deviation()
    if (changed or untracked) and dev_id is None:
        raise NotFrozen(f"{', '.join(sample.CODE)} differ from {TAG} (untracked: {untracked[:5]}); document the change in "
                        "prereg/DEVIATIONS.md and set WOMD_ALLOW_DEVIATION to its id (X...)")
    if dev_id is not None and not (changed or untracked):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} but the code equals {TAG}: unset it for the frozen run")
    if dev_id is not None and (untracked or sample._git("diff", "--quiet", "HEAD", "--", *sample.CODE, "prereg/DEVIATIONS.md").returncode):
        raise NotFrozen(f"commit the change of {dev_id} and its entry in prereg/DEVIATIONS.md before its run")
    found = problems()
    if found:
        raise NotFrozen(f"{len(found)} input problems against {MANIFEST_REL}: {found[:5]}")


def name() -> str:
    """The mode of this run (WOMD_EXTERNAL, default dev); final must pass check_frozen first. NotFrozen if womdcut.paths names another
    checkout than the running one."""
    mode = os.environ.get("WOMD_EXTERNAL", "dev")
    if mode not in MODES:
        raise ValueError(f"WOMD_EXTERNAL must be one of {MODES}, not {mode!r}")
    if paths.CODE.resolve() != sample.REPO.resolve():
        raise NotFrozen(f"the code runs in {sample.REPO}, but WOMD_CODE names {paths.CODE}: set it to the running checkout")
    if mode == "final":
        check_frozen()
    return mode


def describe() -> str:
    return {"dev": "exploratory, development site", "final": f"final run, frozen plan {TAG}"}[name()]


def output_file(filename: str) -> Path:
    """Where a result goes: results/external/dev/<filename> (dev, may be rewritten) or results/external/<filename> (final, written
    once; with the id of the deviation, `<stem>.X1.json`, under one). FileExistsError if a final result exists."""
    mode = name()
    folder = paths.RESULTS / "external"
    out = (folder / "dev" if mode == "dev" else folder) / filename
    if mode == "final":
        dev_id = deviation()
        if dev_id is not None:
            out = out.with_name(f"{out.stem}.{dev_id}{out.suffix}")
        if out.exists():
            raise FileExistsError(f"{out} exists: a final result is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    if mode == "final":
        with open(folder / STARTS, "a") as fh:                        # every start that got past the guard, before anything is read
            fh.write(json.dumps({"start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "script": Path(sys.argv[0]).name, "result": out.name, "pid": os.getpid(),
                                 "tag_commit": sample._git("rev-list", "-n", "1", TAG).stdout.strip()}) + "\n")
    return out


def software_changes() -> list[str]:
    """Libraries whose version differs from the one in the manifest (reported, not refused)."""
    m = manifest_file()
    then = json.loads(m.read_text()).get("software", {}) if m.exists() else {}
    now = manifest.software()
    return [f"{k}: {then.get(k)} -> {now.get(k)}" for k in sorted(set(then) | set(now)) if then and then.get(k) != now.get(k)]


def provenance() -> dict:
    """Mode, tag and its commit, commit, state of the code, arguments, deviation, sha256 of the manifest, library versions."""
    mode = name()
    return {"external": mode, "tag": TAG if mode == "final" else None,
            "tag_commit": sample._git("rev-list", "-n", "1", TAG).stdout.strip() if mode == "final" else None,
            "commit": sample._git("rev-parse", "HEAD").stdout.strip(),
            "code_modified_since_commit": sample._git("status", "--porcelain", "--", *sample.CODE).stdout.strip() != "",
            "argv": sys.argv[1:], "deviation": deviation() if mode == "final" else None,
            "manifest_sha256": sample._sha256(manifest_file()), "software": manifest.software(),
            "software_changed_since_freeze": software_changes()}


def stamp(result: dict, **more) -> dict:
    """A script's result with the provenance of its run and what the script adds to it."""
    return {**result, "provenance": {**provenance(), **more}}


def write(out_file: Path, result: dict) -> str:
    """Writes a result as JSON in one piece and returns the text: to a temporary file beside it, which then gets the name. A final result never
    replaces another one (FileExistsError), not even that of a run that was started at the same time."""
    text, tmp = json.dumps(result, indent=1) + "\n", out_file.with_name(f"{out_file.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if name() == "final":
            os.link(tmp, out_file)
        else:
            os.replace(tmp, out_file)
    finally:
        tmp.unlink(missing_ok=True)
    return text
