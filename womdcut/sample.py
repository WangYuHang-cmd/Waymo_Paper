"""Which part of training_20s the analysis scripts read: the development subset or the confirmation part.

Set by the environment variable WOMD_SAMPLE: `dev` (default; 15% of the shards, womdcut.splits) or `confirm` (the
other 85%). The confirmation part is read only after the analysis plan is frozen, from code and inputs identical to
the frozen version (check_frozen, once per process):
  - the git tag TAG exists and contains prereg/data_manifest.json;
  - the running script is a file under `scripts/` of this checkout that is in the tag, run as the main program
    without arguments (the scripts' defaults), not interactively (no `python -c`, stdin, `-i` or IPython);
  - prereg/data_manifest.json, womdcut/sample.py and womdcut/manifest.py equal the tag's, and the input files match
    the manifest (womdcut.manifest), always;
  - `scripts/`, `womdcut/` and the top-level *.py files equal the tag and hold no untracked files, unless the run
    names a documented code deviation (a heading `## <id>` in prereg/DEVIATIONS.md) with WOMD_ALLOW_DEVIATION=<id>;
    naming one when the code equals the tag is refused.
A deviation run writes its results to separate files (output_file), so the frozen result is never replaced.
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

TAG = "prereg-v1"
REPO = Path(__file__).resolve().parents[1]
SAMPLES = ("dev", "confirm")
CODE = ("scripts", "womdcut", ":(glob)*.py")
GUARD = ("prereg/data_manifest.json", "womdcut/sample.py", "womdcut/manifest.py")    # never excused by a deviation
MANIFEST_REL = GUARD[0]


class NotFrozen(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


@functools.lru_cache(maxsize=1)
def deviation() -> str | None:
    """The documented deviation this run names, or None. Raises if the id is not a heading of DEVIATIONS.md."""
    dev_id = os.environ.get("WOMD_ALLOW_DEVIATION", "").strip()
    if not dev_id:
        return None
    log = REPO / "prereg" / "DEVIATIONS.md"
    if not log.exists() or not re.search(rf"^## {re.escape(dev_id)}[ \t]*$", log.read_text(), re.M):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} has no heading '## {dev_id}' in prereg/DEVIATIONS.md")
    return dev_id


def _script_problem() -> str | None:
    script = sys.argv[0] if sys.argv else ""
    if sys.flags.interactive or hasattr(builtins, "__IPYTHON__") or "IPython" in sys.modules:
        return "an interactive session"
    if not script.endswith(".py"):
        return f"{script!r} is not a script file"
    path = Path(script).resolve()
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if main is None or Path(main).resolve() != path:
        return f"{script} is not the main program"
    if REPO / "scripts" not in path.parents:
        return f"{script} is not a script of {REPO}/scripts"
    if _git("cat-file", "-e", f"{TAG}:{path.relative_to(REPO).as_posix()}").returncode != 0:
        return f"{script} is not in {TAG}"
    if len(sys.argv) > 1:
        return f"arguments {sys.argv[1:]}: the confirmation run uses the scripts' defaults"
    return None


@functools.lru_cache(maxsize=1)
def check_frozen() -> None:
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        raise NotFrozen(f"the confirmation part is read only after the analysis plan is frozen (git tag {TAG})")
    if _git("cat-file", "-e", f"{TAG}:{MANIFEST_REL}").returncode != 0:
        raise NotFrozen(f"{TAG} does not contain {MANIFEST_REL}: the inputs are not pinned by the freeze")
    problem = _script_problem()
    if problem:
        raise NotFrozen(f"the confirmation part is read only by a frozen script: {problem}")
    if _git("diff", "--quiet", TAG, "--", *GUARD).returncode != 0:
        raise NotFrozen(f"{', '.join(GUARD)} differ from {TAG}; the guard and the pinned inputs cannot change")
    changed = _git("diff", "--quiet", TAG, "--", *CODE).returncode != 0
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *CODE).stdout.split()
    dev_id = deviation()
    if (changed or untracked) and dev_id is None:
        raise NotFrozen(f"{', '.join(CODE)} differ from {TAG} (untracked: {untracked[:5]}); document the change in "
                        "prereg/DEVIATIONS.md and set WOMD_ALLOW_DEVIATION to its id")
    if dev_id is not None and not (changed or untracked):
        raise NotFrozen(f"WOMD_ALLOW_DEVIATION={dev_id!r} but the code equals {TAG}: unset it for the frozen run")
    from womdcut import manifest
    problems = manifest.check()
    if problems:
        raise NotFrozen(f"{len(problems)} input problems against {MANIFEST_REL}: {problems[:5]}")


def name() -> str:
    s = os.environ.get("WOMD_SAMPLE", "dev")
    if s not in SAMPLES:
        raise ValueError(f"WOMD_SAMPLE must be one of {SAMPLES}, not {s!r}")
    if s == "confirm":
        check_frozen()
    return s


def keep(dev: np.ndarray) -> np.ndarray:
    """Mask of the rows of the current sample, given the rows' `dev` flags."""
    dev = np.asarray(dev, dtype=bool)
    return dev if name() == "dev" else ~dev


def describe() -> str:
    return "exploratory, development subset" if name() == "dev" else f"confirmatory, frozen plan {TAG}"


def provenance() -> dict:
    from womdcut import manifest
    head = _git("rev-parse", "HEAD").stdout.strip()
    dirty = _git("status", "--porcelain", "--", *CODE).stdout.strip() != ""
    m = REPO / MANIFEST_REL
    return {"sample": name(), "commit": head, "code_modified_since_commit": dirty, "argv": sys.argv[1:],
            "deviation": deviation() if name() == "confirm" else None,
            "manifest_sha256": hashlib.sha256(m.read_bytes()).hexdigest() if m.exists() else None,
            "software": manifest.software(), "software_changed_since_freeze": manifest.software_changes()}


def output_file(filename: str) -> Path:
    """results/<sample>/<filename>. On the confirmation part a result is written once: under a deviation the name
    gets the deviation id (`confirmatory.<id>.json`), and an existing file is never replaced."""
    from womdcut import paths
    s = name()
    out = paths.RESULTS / s / filename
    if s == "confirm":
        dev_id = deviation()
        if dev_id is not None:
            out = out.with_name(f"{out.stem}.{dev_id}{out.suffix}")
        if out.exists():
            raise FileExistsError(f"{out} exists: a confirmation result is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def stamp(result: dict) -> dict:
    """A script's result with the provenance of the run (commit, arguments, manifest hash, library versions)."""
    return {**result, "provenance": provenance()}
