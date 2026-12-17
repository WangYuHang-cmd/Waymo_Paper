"""The inputs of the runs of a frozen sample, pinned by name, size and hash in the sample's manifest (no data).

Two samples are frozen (womdcut.sample), each pinned by its own manifest in the checkout this module belongs to (the
one womdcut.sample checks against the sample's tag):
  confirm     prereg/data_manifest.json: the derived tables the scripts of prereg/ANALYSIS_PLAN.md read
              (fast/derived/v1/{events, opportunity, opportunity_dev}/training_20s) and the compact store of
              training_20s;
  validation  prereg/data_manifest_validation.json (plan section 9): the derived tables {events,
              opportunity}/validation_seg, built from the pseudo-segments stitched from the overlapping windows of
              WOMD's validation split, the stitched store validation_seg, the store of the source windows
              (validation), and the link table that groups the windows (links/validation.parquet).
Derived tables: sha256 of every part; every store part of the sample's split must have its derived part, with no
leftover temporary file and no part without rows (every store part holds hundreds of scenarios; only the
development table has empty parts, for parts without development shards). Link tables: sha256, and they must exist.
Stores: the index (sha256) and the track and map files (name and size, too large to hash at every check); every
store split of the sample must have its index and at least one part. The stitched split validation_seg can be
rebuilt (scripts/s23_stitch_validation.py) apart from the tables that s20 and s22 build from it in other runs, so
for the validation sample the uids are checked as well (uid_problems): the index, the scenes table of womdcut.events
and the derived tables must hold the uids of the store parts they were built from. Paths come from womdcut.paths and
womdcut.events.default_root, so the check also fails when env.sh was not sourced and the scripts would read another
store. A manifest also records the versions of the numerical libraries at the freeze; a different version is
reported in the provenance of a run, not refused.
womdcut.sample checks the inputs before a frozen sample is read; scripts/s49_data_manifest.py writes and checks them.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from womdcut import events, paths, store

MANIFEST = Path(__file__).resolve().parents[1] / "prereg" / "data_manifest.json"
MANIFEST_VALIDATION = MANIFEST.with_name("data_manifest_validation.json")
SAMPLES = ("confirm", "validation")
TABLES = ("events", "opportunity", "opportunity_dev")       # the derived tables of the confirmation run
LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels", "patsy", "pyarrow")


@dataclass(frozen=True)
class Inputs:
    """What the manifest of a sample pins, and whether incomplete() checks the uids of its split."""

    split: str                      # split of the derived tables: one part per store part of this split
    tables: tuple[str, ...]         # derived tables of `split` under events.default_root()
    may_be_empty: tuple[str, ...]   # tables whose parts may hold no rows
    stores: tuple[str, ...]         # store splits: index sha256, track and map file sizes
    links: tuple[str, ...]          # link tables under events.default_root() / "links": sha256
    check_uids: bool = False        # `split` is rebuilt: incomplete() also reports uid_problems(split, tables)


INPUTS = {"confirm": Inputs("training_20s", TABLES, ("opportunity_dev",), ("training_20s",), ()),
          "validation": Inputs("validation_seg", ("events", "opportunity"), (), ("validation_seg", "validation"),
                               ("validation.parquet",), check_uids=True)}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_file(sample: str = "confirm") -> Path:
    """The manifest of a frozen sample."""
    return {"confirm": MANIFEST, "validation": MANIFEST_VALIDATION}[sample]


def software() -> dict:
    return {"python": platform.python_version(), **{lib: importlib.metadata.version(lib) for lib in LIBRARIES}}


def _store_problems(split: str) -> list[str]:
    """A store split without its index or without parts."""
    out = [] if store.index_path(split).exists() else [f"store/index/{split}.parquet missing"]
    return out + ([] if store.list_parts(split) else [f"store/{split} has no parts"])


def _rows(path: Path, columns: tuple[str, ...]) -> list[tuple[int, ...]]:
    """The values of `columns` of a Parquet file, one tuple per row, in file order."""
    table = pq.read_table(path, columns=list(columns))
    return list(zip(*(table.column(c).to_pylist() for c in columns), strict=True))


def _uids(path: Path) -> np.ndarray:
    """The uid column of a Parquet file (a derived table: up to millions of rows), as int64."""
    return pq.read_table(path, columns=["uid"]).column("uid").to_numpy().astype(np.int64)


def uid_problems(split: str, tables: tuple[str, ...]) -> list[str]:
    """Data built from the store split `split` that does not match its store parts, as a rebuild of the store leaves
    it when the data is not rebuilt: the index must list exactly the uids of the track parts, each at the part and
    row that hold it; each part of the scenes table (womdcut.events, one row per scenario) exactly the uids of the
    store part of the same number, each with its number of steps (n_steps, which a change of the windows of a
    pseudo-segment changes); each part of `tables` only uids of the store part of the same number. A missing scenes
    part is reported here; a missing index or part of `tables`, by incomplete()."""
    root = events.default_root()
    held = {p: _rows(store.part_path(split, p), ("uid", "n_steps")) for p in store.list_parts(split)}
    out = []
    index = store.index_path(split)
    index_rows = [(p, r, uid) for p, scenarios in held.items() for r, (uid, _) in enumerate(scenarios)]
    if index.exists() and sorted(_rows(index, ("part", "row", "uid"))) != index_rows:
        out.append(f"store/index/{split}.parquet does not list the uids of the parts of {split} at their rows")
    for p, scenarios in held.items():
        name = f"part-{p:03d}.parquet"
        scenes = root / "scenes" / split / name
        if not scenes.exists():
            out.append(f"derived/scenes/{name} missing")
        elif sorted(_rows(scenes, ("uid", "n_steps"))) != sorted(scenarios):
            out.append(f"derived/scenes/{name} does not list the uids and steps of store part {p:03d}")
        uids = np.array([uid for uid, _ in scenarios], dtype=np.int64)
        for t in tables:
            part = root / t / split / name
            if part.exists() and not np.isin(_uids(part), uids).all():
                out.append(f"derived/{t}/{name} holds uids that are not in store part {p:03d}")
    return out


def incomplete(sample: str = "confirm") -> list[str]:
    """Input problems that refuse a manifest before any hash is compared: a store split of the sample without its
    index or without parts; derived parts missing for a store part of the sample's split, parts without rows (except
    in the tables that may be empty), leftover temporary files; missing link tables; and for a rebuilt split
    (Inputs.check_uids: validation) the problems of uid_problems."""
    inp = INPUTS[sample]
    out = [problem for split in inp.stores for problem in _store_problems(split)]
    expected = {f"part-{p:03d}.parquet" for p in store.list_parts(inp.split)}
    for t in inp.tables:
        root = events.default_root() / t / inp.split
        have = {p.name for p in root.glob("part-*.parquet")}
        out += [f"derived/{t}/{n} missing" for n in sorted(expected - have)]
        out += [f"derived/{t}/{p.name} temporary file" for p in sorted(root.glob("*.tmp"))]
        if t not in inp.may_be_empty:
            out += [f"derived/{t}/{p.name} has no rows" for p in sorted(root.glob("part-*.parquet"))
                    if pq.read_metadata(p).num_rows == 0]
    out += [f"derived/links/{n} missing" for n in inp.links if not (events.default_root() / "links" / n).exists()]
    return out + (uid_problems(inp.split, inp.tables) if inp.check_uids else [])


def _store(split: str) -> dict:
    """Entries of one store split: its index (sha256, None when missing) and every track and map file (size)."""
    index = paths.STORE / "index" / f"{split}.parquet"
    out = {f"index/{split}.parquet": _sha256(index) if index.exists() else None}
    for sub in ("tracks", "maps"):
        for p in sorted((paths.STORE / split / sub).rglob("*")):
            if p.is_file():
                out[str(p.relative_to(paths.STORE))] = p.stat().st_size
    return out


def collect(sample: str = "confirm") -> dict:
    """The current state of the sample's inputs, in the form of its manifest."""
    inp = INPUTS[sample]
    root = events.default_root()
    derived = {t: {p.name: _sha256(p) for p in sorted((root / t / inp.split).glob("part-*.parquet"))}
               for t in inp.tables}
    if inp.links:
        derived["links"] = {n: _sha256(root / "links" / n) if (root / "links" / n).exists() else None
                            for n in inp.links}
    return {"derived": derived, "store": {k: v for split in inp.stores for k, v in _store(split).items()},
            "software": software()}


def differences(then: dict, now: dict) -> list[str]:
    """Derived files and store entries whose hash or size differs between two states (present in one only
    included)."""
    diff = []
    for t in sorted(set(then["derived"]) | set(now["derived"])):
        a, b = then["derived"].get(t, {}), now["derived"].get(t, {})
        diff += [f"derived/{t}/{n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]
    a, b = then["store"], now["store"]
    return diff + [f"store/{n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]


def check(sample: str = "confirm") -> list[str]:
    """Input problems of a frozen sample: the problems of incomplete() and the files that differ from its manifest;
    empty when all is well."""
    m = manifest_file(sample)
    if not m.exists():
        return [f"{m} missing"]
    return incomplete(sample) + differences(json.loads(m.read_text()), collect(sample))


def software_changes(sample: str = "confirm") -> list[str]:
    """Libraries whose version differs from the one recorded at the sample's freeze (reported, not refused)."""
    m = manifest_file(sample)
    if not m.exists():
        return []
    then = json.loads(m.read_text()).get("software", {})
    now = software()
    return [f"{k}: {then.get(k)} -> {now.get(k)}" for k in sorted(set(then) | set(now)) if then.get(k) != now.get(k)]


def write(sample: str = "confirm", force: bool = False) -> dict:
    """Write the sample's manifest from the current inputs; refuses inputs with problems (incomplete()) and, without
    `force`, an existing manifest."""
    m = manifest_file(sample)
    if m.exists() and not force:
        raise FileExistsError(f"{m} exists; it pins the frozen inputs (use --force only before the freeze)")
    problems = incomplete(sample)
    if problems:
        raise RuntimeError(f"{len(problems)} input problems: {problems[:5]}")
    now = collect(sample)
    m.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
    return now
