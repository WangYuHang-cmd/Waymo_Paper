"""Which part of training_20s the analysis scripts read: the development subset or the confirmation part.

Set by the environment variable WOMD_SAMPLE: `dev` (default; 15% of the shards, womdcut.splits) or `confirm` (the
other 85%). The confirmation part is read only after the analysis plan is frozen, from code identical to the frozen
version: the git tag TAG must exist and `scripts/` and `womdcut/` must not differ from it. A documented deviation
(an entry `## <id>` in prereg/DEVIATIONS.md) can be run with WOMD_ALLOW_DEVIATION=<id>.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

TAG = "prereg-v1"
REPO = Path(__file__).resolve().parents[1]
SAMPLES = ("dev", "confirm")


class NotFrozen(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def check_frozen() -> None:
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        raise NotFrozen(f"the confirmation part is read only after the analysis plan is frozen (git tag {TAG})")
    if _git("diff", "--quiet", TAG, "--", "scripts", "womdcut").returncode != 0:
        dev_id = os.environ.get("WOMD_ALLOW_DEVIATION", "")
        log = REPO / "prereg" / "DEVIATIONS.md"
        if not dev_id or not log.exists() or f"## {dev_id}" not in log.read_text():
            raise NotFrozen(f"scripts/ or womdcut/ differ from {TAG}; document the change in prereg/DEVIATIONS.md "
                            "and set WOMD_ALLOW_DEVIATION to its id")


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
    head = _git("rev-parse", "HEAD").stdout.strip()
    dirty = _git("status", "--porcelain", "--", "scripts", "womdcut").stdout.strip() != ""
    return {"sample": name(), "commit": head, "code_modified_since_commit": dirty,
            "deviation": os.environ.get("WOMD_ALLOW_DEVIATION") or None}
