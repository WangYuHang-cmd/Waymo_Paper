"""All filesystem locations, derived from three environment variables (see env.sh).

Rules enforced here
- Raw data and large artefacts live under WOMD_DATA_ROOT (data disk).
- Frequently-read derived data may live under WOMD_FAST_ROOT (system SSD), including the compact store
  (WOMD_STORE_ROOT; env.sh sets it to WOMD_FAST_ROOT/store, the default without env.sh is the data disk).
  That directory is capped (FAST_CAP_GB) and writes are refused when the SSD is nearly full,
  in which case the caller falls back to the data disk.
- Nothing data-like is ever written inside the code repository except aggregate results.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

CODE = Path(os.environ.get("WOMD_CODE", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("WOMD_DATA_ROOT", "/data/backup/Waymo"))
FAST = Path(os.environ.get("WOMD_FAST_ROOT", CODE / "fast"))

WOMD_VERSION = "womd_v1_3_1"
BUCKET = "gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario"

RAW = DATA / "raw" / WOMD_VERSION / "scenario"
STORE = Path(os.environ.get("WOMD_STORE_ROOT", DATA / "store"))   # env.sh puts it on the SSD: FAST / "store"
DERIVED = DATA / "derived"
MODELS = DATA / "models"
MANIFESTS = DATA / "manifests"
LOGS = DATA / "logs"
TMP = DATA / "tmp"
EXT = DATA / "ext"

FAST_STORE = FAST / "store"
FAST_DERIVED = FAST / "derived"

RESULTS = CODE / "results"
FIGS = CODE / "figs"

# Splits we use and the shard-name pattern of each (verified against the bucket listing at download time).
SPLITS = {
    "training_20s": ("training_20s.tfrecord-{i:05d}-of-01000", 1000),
    "training": ("training.tfrecord-{i:05d}-of-01000", 1000),
    "validation": ("validation.tfrecord-{i:05d}-of-00150", 150),
}
# Store splits built from another split rather than downloaded (derived split -> source split): `validation_seg`
# holds the validation windows stitched into pseudo-segments (womdcut/stitch.py). Not in SPLITS, which lists raw
# splits only, so download and parse code never sees it and womdcut.splits gives it no development subset.
DERIVED_SPLITS = {"validation_seg": "validation"}
# Store splits made from other datasets by their adapters (prereg/EXTERNAL_PLAN.md): `nuplan_seg` holds 20 s segments
# of nuPlan logs (womdcut/nuplan.py), `tgsim` 20 s scenes around single vehicles of the TGSIM recordings
# (womdcut/tgsim.py). Kept in a store of their own (WOMD_STORE_ROOT), never in the WOMD store.
EXTERNAL_SPLITS = ("nuplan_seg", "tgsim")

FAST_CAP_GB = float(os.environ.get("WOMD_FAST_CAP_GB", 10.0))
SSD_MIN_FREE_GB = float(os.environ.get("WOMD_SSD_MIN_FREE_GB", 8.0))


def raw_shard(split: str, i: int) -> Path:
    pattern, n = SPLITS[split]
    if not 0 <= i < n:
        raise IndexError(f"{split} has {n} shards, got {i}")
    return RAW / split / pattern.format(i=i)


def dir_size_gb(p: Path) -> float:
    total = 0
    if p.exists():
        for root, _dirs, files in os.walk(p):
            for f in files:
                try:
                    total += os.lstat(os.path.join(root, f)).st_size
                except OSError:
                    pass
    return total / 1e9


def fast_ok(extra_gb: float = 0.0) -> bool:
    """True if `extra_gb` more may be written under FAST without breaking the cap or the SSD reserve."""
    FAST.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(FAST).free / 1e9
    if free_gb - extra_gb < SSD_MIN_FREE_GB:
        return False
    # cache/ holds only tiny tool caches; everything else counts toward the cap
    return dir_size_gb(FAST) + extra_gb <= FAST_CAP_GB


def fast_budget_gb() -> float:
    """GB that may still be written under FAST: the smaller of the room left under FAST_CAP_GB and the SSD's
    free space above SSD_MIN_FREE_GB (0 when either is used up)."""
    FAST.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(FAST).free / 1e9
    return max(0.0, min(FAST_CAP_GB - dir_size_gb(FAST), free_gb - SSD_MIN_FREE_GB))


def hot_dir(kind: str, run_id: str, extra_gb: float = 0.0) -> Path:
    """Directory for frequently-read derived data: on the SSD when allowed, else on the data disk."""
    base = FAST_DERIVED if fast_ok(extra_gb) else DERIVED
    p = base / run_id / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


def assert_not_in_repo(p: Path) -> None:
    """Guard against writing data files into the git repository."""
    p = Path(p).resolve()
    allowed = [RESULTS.resolve(), FIGS.resolve(), FAST.resolve(), (CODE / "qc").resolve(), (CODE / "docs").resolve()]
    if CODE.resolve() in p.parents and not any(a == p or a in p.parents for a in allowed):
        raise RuntimeError(f"refusing to write data inside the repository: {p}")
