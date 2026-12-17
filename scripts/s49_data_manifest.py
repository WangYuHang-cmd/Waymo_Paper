"""Stage 49: pin the inputs of a frozen sample's runs (womdcut.manifest). File names, sizes and hashes only, no data.

    python scripts/s49_data_manifest.py [--sample validation] --write [--force]   # write the sample's manifest
    python scripts/s49_data_manifest.py [--sample validation]                     # compare the current files with it

--sample confirm (default) pins prereg/data_manifest.json, --sample validation prereg/data_manifest_validation.json
(written before the tag prereg-v1-validation). The comparison exits with 1 on a difference. womdcut.sample runs the
same check before it lets a script read a frozen sample; this script does not go through that guard.
--sample validation --write (with or without --force) refuses, with exit code 2 and nothing written, unless the
stitched store was built by the code that will be tagged (build_problems): results/validation/stitch_report.json,
the report of scripts/s23_stitch_validation.py, exists; it covers every part of validation_seg on disk; its provenance
(written by s23's provenance()) says that s23 ran from unmodified code (`changed`, the code files that differed from
HEAD or were untracked, is an empty list) of a commit (`git_head`, the full hex name) whose `scripts/`, `womdcut/` and
top-level *.py files (womdcut.sample.CODE) equal those of HEAD; and the working tree holds no modified or untracked
file there. Of the provenance only `git_head` and `changed` are read.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from womdcut import manifest, paths, sample, store


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(sample.REPO), *args], capture_output=True, text=True)


def stitch_report() -> Path:
    """The report of scripts/s23_stitch_validation.py (its default --report)."""
    return paths.RESULTS / "validation" / "stitch_report.json"


def build_problems() -> list[str]:
    """Why the validation inputs cannot be pinned by the checkout of sample.REPO (module docstring); empty when they
    can."""
    report = stitch_report()
    if not report.exists():
        return [f"{report} missing (scripts/s23_stitch_validation.py writes it)"]
    content = json.loads(report.read_text())
    prov = content.get("provenance") or {}
    split = manifest.INPUTS["validation"].split
    out = []
    uncovered = sorted(set(store.list_parts(split)) - set(content.get("parts", [])))
    if uncovered:
        out.append(f"{report.name} does not cover the parts {uncovered} of {split} (another run of s23 wrote them)")
    if prov.get("changed") != []:
        out.append(f"{report.name} does not record a build from unmodified code (provenance changed: "
                   f"{prov.get('changed')!r})")
    commit = prov.get("git_head")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        out.append(f"{report.name} does not name the commit of the build (provenance git_head: {commit!r})")
    elif _git("diff", "--quiet", commit, "HEAD", "--", *sample.CODE).returncode != 0:
        out.append(f"the code of the build ({commit}) differs from HEAD's, or the commit is unknown")
    if _git("diff", "--quiet", "HEAD", "--", *sample.CODE).returncode != 0:
        out.append(f"modified files under {', '.join(sample.CODE)}")
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *sample.CODE).stdout.split()
    if untracked:
        out.append(f"untracked files under {', '.join(sample.CODE)}: {untracked[:5]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", choices=manifest.SAMPLES, default="confirm")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing manifest (only before the freeze)")
    a = ap.parse_args(argv)
    file = manifest.manifest_file(a.sample)
    if a.write:
        problems = build_problems() if a.sample == "validation" else []
        if problems:
            print(f"refusing to write {file}:", *problems, sep="\n  ")
            return 2
        now = manifest.write(a.sample, force=a.force)
        n = sum(len(v) for v in now["derived"].values())
        print(f"wrote {file}: {n} derived files, {len(now['store'])} store entries")
        return 0
    diff = manifest.check(a.sample)
    if diff:
        print(f"{len(diff)} input files differ from {file.name}:", *diff[:20], sep="\n  ")
        return 1
    print(f"inputs match {file.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
