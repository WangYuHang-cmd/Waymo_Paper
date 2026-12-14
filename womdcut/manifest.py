"""The inputs of the confirmatory run, pinned by name, size and hash in prereg/data_manifest.json (no data).

Covers the derived tables the scripts of prereg/ANALYSIS_PLAN.md read (fast/derived/v1/{events, opportunity,
opportunity_dev}/training_20s: sha256 of every part, and every store part must have its derived part, with no
leftover temporary file) and the compact store of training_20s (its index: sha256; its track and map files: name
and size, too large to hash at every check). Paths come from womdcut.paths, so the check also fails when env.sh was
not sourced and the scripts would read another store. The manifest file itself lives in the checkout this module
belongs to (the one womdcut.sample checks against the tag). It also records the versions of the numerical
libraries at the freeze; a different version is reported in the provenance of a run, not refused.
womdcut.sample checks the inputs before the confirmation part is read; scripts/s49_data_manifest.py writes them.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import pyarrow.parquet as pq

from womdcut import events, paths, store

MANIFEST = Path(__file__).resolve().parents[1] / "prereg" / "data_manifest.json"
TABLES = ("events", "opportunity", "opportunity_dev")
LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels", "patsy", "pyarrow")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def software() -> dict:
    return {"python": platform.python_version(), **{lib: importlib.metadata.version(lib) for lib in LIBRARIES}}


def incomplete() -> list[str]:
    """Derived parts missing for a store part, parts of the full tables without rows (every store part holds
    hundreds of scenarios; only the development table has empty parts, for parts without development shards), and
    leftover temporary files."""
    expected = {f"part-{p:03d}.parquet" for p in store.list_parts("training_20s")}
    out = []
    for t in TABLES:
        root = events.default_root() / t / "training_20s"
        have = {p.name for p in root.glob("part-*.parquet")}
        out += [f"derived/{t}/{n} missing" for n in sorted(expected - have)]
        out += [f"derived/{t}/{p.name} temporary file" for p in sorted(root.glob("*.tmp"))]
        if t != "opportunity_dev":
            out += [f"derived/{t}/{p.name} has no rows" for p in sorted(root.glob("part-*.parquet"))
                    if pq.read_metadata(p).num_rows == 0]
    return out


def collect() -> dict:
    out: dict = {"derived": {}, "store": {}, "software": software()}
    for t in TABLES:
        root = events.default_root() / t / "training_20s"
        out["derived"][t] = {p.name: _sha256(p) for p in sorted(root.glob("part-*.parquet"))}
    index = paths.STORE / "index" / "training_20s.parquet"
    out["store"]["index/training_20s.parquet"] = _sha256(index) if index.exists() else None
    for sub in ("tracks", "maps"):
        for p in sorted((paths.STORE / "training_20s" / sub).rglob("*")):
            if p.is_file():
                out["store"][str(p.relative_to(paths.STORE))] = p.stat().st_size
    return out


def differences(then: dict, now: dict) -> list[str]:
    diff = []
    for t in TABLES:
        a, b = then["derived"].get(t, {}), now["derived"].get(t, {})
        diff += [f"derived/{t}/{n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]
    a, b = then["store"], now["store"]
    return diff + [f"store/{n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]


def check() -> list[str]:
    """Input problems: files that differ from the manifest, missing parts, temporary files; empty when all is well."""
    if not MANIFEST.exists():
        return [f"{MANIFEST} missing"]
    return incomplete() + differences(json.loads(MANIFEST.read_text()), collect())


def software_changes() -> list[str]:
    """Libraries whose version differs from the one recorded at the freeze (reported, not refused)."""
    if not MANIFEST.exists():
        return []
    then = json.loads(MANIFEST.read_text()).get("software", {})
    now = software()
    return [f"{k}: {then.get(k)} -> {now.get(k)}" for k in sorted(set(then) | set(now)) if then.get(k) != now.get(k)]


def write(force: bool = False) -> dict:
    if MANIFEST.exists() and not force:
        raise FileExistsError(f"{MANIFEST} exists; it pins the frozen inputs (use --force only before the freeze)")
    problems = incomplete()
    if problems:
        raise RuntimeError(f"the derived tables are incomplete: {problems[:5]}")
    now = collect()
    MANIFEST.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
    return now
