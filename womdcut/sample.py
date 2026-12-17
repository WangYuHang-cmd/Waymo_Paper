"""Which sample the analysis scripts read: the development subset, the confirmation part or the validation split.

Set by the environment variable WOMD_SAMPLE (name()):
  dev         (default) the development subset of training_20s: 15% of the shards (womdcut.splits);
  confirm     the other 85% of training_20s, read once after the analysis plan was frozen by the git tag TAG;
  validation  the secondary replication of plan section 9 on WOMD's validation split, whose overlapping 9.1 s windows
              are stitched into one pseudo-segment per group (store split validation_seg), read once after it was
              frozen by the git tag TAG_VALIDATION. It has no development subset: every row is in the sample.
split() is the store split of the sample, keep() selects its rows by their `dev` flags, and check_split() refuses
rows of another split.

A frozen sample (confirm, validation) is read only from code and inputs identical to its frozen version
(check_frozen, once per process), against its own tag and manifest (womdcut.manifest; prereg/data_manifest.json for
confirm, prereg/data_manifest_validation.json for validation):
  - the tag exists and contains the sample's manifest;
  - the running script is a file under `scripts/` of this checkout that is in the tag, run as the main program
    without arguments (the scripts' defaults), not interactively and not through another program (no `python -c`,
    `-m`, stdin, a wrapper that runs the script with runpy, `-i`, PYTHONINSPECT or IPython);
  - the sample's guard files (its manifest, womdcut/sample.py and womdcut/manifest.py) equal the tag's, and the
    input files match the manifest, always;
  - `scripts/`, `womdcut/` and the top-level *.py files equal the tag and hold no untracked files, unless the run
    names a documented code deviation of the sample with WOMD_ALLOW_DEVIATION=<id>: a heading `## <id>` in
    prereg/DEVIATIONS.md whose id starts with DEVIATION_PREFIX of the sample (D for confirm, V for validation);
    naming one when the code equals the tag is refused.
A deviation run writes its results to separate files (output_file), so the frozen result is never replaced.

The confirmation part is complete (docs/CONFIRMATION.md). womdcut/sample.py and womdcut/manifest.py are guard files
of TAG and were changed after it for the validation sample, so a confirm run from a checkout holding these versions
is refused, as intended: a later confirm run needs a checkout at a deviation commit whose guard files equal TAG.
Hence the binding of deviation ids to samples is enforced for validation runs only: a validation run refuses an id
without the prefix V. A confirm run runs the frozen guard, TAG's womdcut/sample.py, which accepts any heading of
prereg/DEVIATIONS.md, a V id included; for confirm the prefix D is a convention, and the confirm path of
deviation() in this module is never taken by a real confirm run.
"""
from __future__ import annotations

import builtins
import functools
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from womdcut.scenario import split_uid

TAG = "prereg-v1"                         # freezes the confirmation part (plan sections 1-8)
TAG_VALIDATION = "prereg-v1-validation"   # freezes the validation replication (plan section 9)
REPO = Path(__file__).resolve().parents[1]
SAMPLES = ("dev", "confirm", "validation")
FROZEN = ("confirm", "validation")        # read only from frozen code and inputs (check_frozen)
SPLIT = {"dev": "training_20s", "confirm": "training_20s", "validation": "validation_seg"}
CODE = ("scripts", "womdcut", ":(glob)*.py")
# Guard files of each frozen sample, never excused by a deviation; the first is the sample's manifest.
GUARD = ("prereg/data_manifest.json", "womdcut/sample.py", "womdcut/manifest.py")
GUARD_VALIDATION = ("prereg/data_manifest_validation.json", "womdcut/sample.py", "womdcut/manifest.py")
MANIFEST_REL = GUARD[0]
DEVIATION_PREFIX = {"confirm": "D", "validation": "V"}
NOUN = {"confirm": "the confirmation part", "validation": "the validation split"}   # a frozen sample in messages


class NotFrozen(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def _tag(s: str) -> str:
    """The git tag that froze the sample `s` (confirm or validation)."""
    return {"confirm": TAG, "validation": TAG_VALIDATION}[s]


def _guard(s: str) -> tuple[str, ...]:
    """The guard files of the frozen sample `s`; the first is its manifest."""
    return {"confirm": GUARD, "validation": GUARD_VALIDATION}[s]


def _sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


@functools.cache
def deviation(s: str) -> str | None:
    """The documented deviation a run of the frozen sample `s` names (WOMD_ALLOW_DEVIATION), or None. Raises
    NotFrozen unless the id starts with DEVIATION_PREFIX[s] and is a heading `## <id>` of prereg/DEVIATIONS.md."""
    dev_id = os.environ.get("WOMD_ALLOW_DEVIATION", "").strip()
    if not dev_id:
        return None
    if not dev_id.startswith(DEVIATION_PREFIX[s]):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} is not a deviation of the {s} sample: its ids start with "
                        f"{DEVIATION_PREFIX[s]!r}")
    log = REPO / "prereg" / "DEVIATIONS.md"
    if not log.exists() or not re.search(rf"^## {re.escape(dev_id)}[ \t]*$", log.read_text(), re.M):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} has no heading '## {dev_id}' in prereg/DEVIATIONS.md")
    return dev_id


def _program() -> str:
    """The file of the outermost frame of this thread: the program the interpreter was started with (`<string>` for
    python -c, `<stdin>`, runpy for -m, or the file of a wrapper that runs a script through runpy)."""
    top = sys._getframe()
    while top.f_back is not None:
        top = top.f_back
    return top.f_code.co_filename


def _script_problem(tag: str) -> str | None:
    script = sys.argv[0] if sys.argv else ""
    if sys.flags.interactive or sys.flags.inspect or hasattr(builtins, "__IPYTHON__") or "IPython" in sys.modules:
        return "an interactive session (-i, PYTHONINSPECT or IPython)"
    if not script.endswith(".py"):
        return f"{script!r} is not a script file"
    path = Path(script).resolve()
    if Path(_program()).resolve() != path:
        return f"{script} was started from {_program()!r} (python -c, -m, stdin or a wrapper), not as the program"
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if main is None or Path(main).resolve() != path:
        return f"{script} is not the main program"
    if REPO / "scripts" not in path.parents:
        return f"{script} is not a script of {REPO}/scripts"
    if _git("cat-file", "-e", f"{tag}:{path.relative_to(REPO).as_posix()}").returncode != 0:
        return f"{script} is not in {tag}"
    if len(sys.argv) > 1:
        return f"arguments {sys.argv[1:]}: a frozen run uses the scripts' defaults"
    return None


@functools.cache
def check_frozen(s: str) -> None:
    """Raise NotFrozen unless the code and inputs of this run equal the frozen version of the sample `s` (confirm or
    validation; the checks of the module docstring). Runs once per process and sample."""
    tag, guard = _tag(s), _guard(s)
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        raise NotFrozen(f"{NOUN[s]} is read only after the analysis plan is frozen (git tag {tag})")
    if _git("cat-file", "-e", f"{tag}:{guard[0]}").returncode != 0:
        raise NotFrozen(f"{tag} does not contain {guard[0]}: the inputs are not pinned by the freeze")
    problem = _script_problem(tag)
    if problem:
        raise NotFrozen(f"{NOUN[s]} is read only by a frozen script: {problem}")
    if _git("diff", "--quiet", tag, "--", *guard).returncode != 0:
        raise NotFrozen(f"{', '.join(guard)} differ from {tag}; the guard and the pinned inputs cannot change")
    changed = _git("diff", "--quiet", tag, "--", *CODE).returncode != 0
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *CODE).stdout.split()
    dev_id = deviation(s)
    if (changed or untracked) and dev_id is None:
        raise NotFrozen(f"{', '.join(CODE)} differ from {tag} (untracked: {untracked[:5]}); document the change in "
                        f"prereg/DEVIATIONS.md and set WOMD_ALLOW_DEVIATION to its id ({DEVIATION_PREFIX[s]}...)")
    if dev_id is not None and not (changed or untracked):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} but the code equals {tag}: unset it for the frozen run")
    from womdcut import manifest
    problems = manifest.check(s)
    if problems:
        raise NotFrozen(f"{len(problems)} input problems against {guard[0]}: {problems[:5]}")


def name() -> str:
    """The sample of this run (WOMD_SAMPLE, default dev); a frozen sample must pass check_frozen first."""
    s = os.environ.get("WOMD_SAMPLE", "dev")
    if s not in SAMPLES:
        raise ValueError(f"WOMD_SAMPLE must be one of {SAMPLES}, not {s!r}")
    if s in FROZEN:
        check_frozen(s)
    return s


def split() -> str:
    """The store split of the current sample: training_20s (dev, confirm) or validation_seg (validation)."""
    return SPLIT[name()]


def check_split(uids: np.ndarray) -> None:
    """Raise ValueError unless every uid decodes (womdcut.scenario.split_uid) to split(): rows of another split never
    enter the analysis of the current sample."""
    want = split()
    for u in np.unique(np.asarray(uids, dtype=np.int64)):
        try:
            got = split_uid(int(u))[0]
        except KeyError:                     # a split code that names no split
            got = None
        if got != want:
            raise ValueError(f"uid {int(u)} is a scenario of {got!r}, not of {want!r} (sample {name()!r})")


def keep(dev: np.ndarray) -> np.ndarray:
    """Mask of the rows of the current sample, given the rows' `dev` flags: the development rows (dev), the other
    rows (confirm), or every row (validation, which has no development subset)."""
    dev = np.asarray(dev, dtype=bool)
    s = name()
    if s == "validation":
        return np.ones(dev.shape, dtype=bool)
    return dev if s == "dev" else ~dev


def describe() -> str:
    s = name()
    if s == "dev":
        return "exploratory, development subset"
    if s == "confirm":
        return f"confirmatory, frozen plan {TAG}"
    return f"secondary replication on the validation split, frozen plan {TAG_VALIDATION}"


def provenance() -> dict:
    """The run's sample, commit, arguments, deviation, library versions, the sha256 of prereg/data_manifest.json
    (`manifest_sha256`), and for a frozen sample its tag and the sha256 of its own manifest (None for dev). Library
    versions are compared with the sample's manifest (dev: the confirmation manifest)."""
    from womdcut import manifest
    s = name()
    frozen = s in FROZEN
    head = _git("rev-parse", "HEAD").stdout.strip()
    dirty = _git("status", "--porcelain", "--", *CODE).stdout.strip() != ""
    return {"sample": s, "commit": head, "code_modified_since_commit": dirty, "argv": sys.argv[1:],
            "deviation": deviation(s) if frozen else None, "manifest_sha256": _sha256(REPO / MANIFEST_REL),
            "software": manifest.software(),
            "software_changed_since_freeze": manifest.software_changes(s if frozen else "confirm"),
            "tag": _tag(s) if frozen else None,
            "sample_manifest_sha256": _sha256(REPO / _guard(s)[0]) if frozen else None}


def output_file(filename: str) -> Path:
    """results/<sample>/<filename>. On a frozen sample (confirm, validation) a result is written once: under a
    deviation the name gets the deviation id (`confirmatory.<id>.json`), and an existing file is never replaced."""
    from womdcut import paths
    s = name()
    out = paths.RESULTS / s / filename
    if s in FROZEN:
        dev_id = deviation(s)
        if dev_id is not None:
            out = out.with_name(f"{out.stem}.{dev_id}{out.suffix}")
        if out.exists():
            raise FileExistsError(f"{out} exists: a result of {NOUN[s]} is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def stamp(result: dict) -> dict:
    """A script's result with the provenance of the run (commit, arguments, manifest hashes, library versions)."""
    return {**result, "provenance": provenance()}
