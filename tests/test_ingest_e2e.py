"""End-to-end tests of womdcut.ingest on synthetic data:

    womdcut.synth scenes -> TFRecord shards -> ingest -> compact store -> load_scenario

Everything lives under pytest's tmp_path, laid out like the real data root (raw/<split>/<shard files>,
store/, logs/, manifests/); nothing touches the real data root or the repository. Shard indices and record
indices are 0-based; a part holds the shards with index // 10 == part.
"""
from __future__ import annotations

import csv
import dataclasses
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from google.protobuf.message import DecodeError

from womdcut import ingest, paths, store, synth
from womdcut.ingest import FLAG_BITS, IngestError
from womdcut.proto_io import parse_scenario
from womdcut.scenario import (
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
)
from womdcut.tfrecord import TFRecordError, write_records

SPLIT = "synthetic"
REPO = Path(__file__).resolve().parents[1]
REAL_MEM_AVAILABLE_GB = ingest.mem_available_gb


# ---- helpers ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def protos() -> list:
    """16 Scenario protos: the nine ready-made scenes (91 steps), three 199-step scenes with signals, noise,
    validity gaps and non-vehicle objects, and four scenes edited so that the parser sets flag bits."""
    short = [sc for sc, _ in synth.scene_all(T=91)]
    long = [sc for sc, _ in synth.scene_all(T=199, traffic_signals=True, add_pedestrian=True, add_cyclist=True,
                                            n_validity_gaps=3, pos_noise=0.05, seed=7)][:3]

    def edited(i: int, *, gap: bool = False, no_sdc: bool = False, jitter: bool = False):
        sc = type(short[i])()
        sc.CopyFrom(short[i])
        sc.scenario_id += "_edited"
        if gap:
            sc.tracks[sc.sdc_track_index].states[4].valid = False
        if no_sdc:
            sc.ClearField("sdc_track_index")
        if jitter:
            sc.timestamps_seconds[5] += 0.05
        return sc

    flagged = [edited(0, gap=True), edited(1, no_sdc=True), edited(2, jitter=True), edited(3, gap=True, jitter=True)]
    return short + long + flagged


def shard_name(i: int, total: int, split: str = SPLIT) -> str:
    return f"{split}.tfrecord-{i:05d}-of-{total:05d}"


@dataclasses.dataclass
class Roots:
    raw: Path        # directory of the split's shard files
    store: Path
    logs: Path
    manifest: Path   # remote listing (does not exist unless a test writes it)

    def kw(self) -> dict:
        """Keyword arguments of ingest_part."""
        return {"store_root": self.store, "log_dir": self.logs}

    def driver_kw(self) -> dict:
        """Keyword arguments of run_ingest."""
        return {"raw_dir": self.raw, "store_root": self.store, "log_dir": self.logs, "manifest": self.manifest}

    def part_files(self) -> list[str]:
        """Every file under the store, relative to it."""
        return sorted(str(p.relative_to(self.store)) for p in self.store.rglob("*") if p.is_file())


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver adapts to MemAvailable; the tests must not depend on the state of the machine."""
    monkeypatch.setattr(ingest, "mem_available_gb", lambda: 64.0)


@pytest.fixture
def roots(tmp_path: Path) -> Roots:
    r = Roots(tmp_path / "raw" / SPLIT, tmp_path / "store", tmp_path / "logs" / "ingest",
              tmp_path / "manifests" / f"remote_{SPLIT}.csv")
    r.raw.mkdir(parents=True)
    return r


def write_shards(raw: Path, layout: dict[int, list], total: int, split: str = SPLIT) -> dict[int, Path]:
    """Write one TFRecord file per entry of `layout` (shard index -> Scenario protos); returns index -> path."""
    out = {}
    for i, scenes in layout.items():
        out[i] = raw / shard_name(i, total, split)
        assert synth.write_synthetic_shard(out[i], scenes) == len(scenes)
    return out


def write_manifest(path: Path, files: dict[int, Path], sizes: dict[int, int] | None = None, split: str = SPLIT) -> None:
    """A remote listing like the one of womdcut.download: object path, size in bytes, base64 CRC32C."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        for i, p in sorted(files.items()):
            size = (sizes or {}).get(i, p.stat().st_size if p.exists() else 1)
            csv.writer(fh).writerow([f"uncompressed/scenario/{split}/{p.name}", size, "AAAAAA=="])


def same_array(got, ref, name: str) -> None:
    assert isinstance(got, np.ndarray), name
    assert got.dtype == ref.dtype, f"{name}: dtype {got.dtype} != {ref.dtype}"
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    assert got.tobytes() == ref.tobytes(), f"{name}: values differ"       # bit-exact, NaN included


def assert_same_scenario(got: ScenarioArrays, ref: ScenarioArrays) -> None:
    """Field by field; `extra` holds parser diagnostics and is not persisted."""
    for f in dataclasses.fields(ScenarioArrays):
        a, b = getattr(got, f.name), getattr(ref, f.name)
        if f.name == "extra":
            continue
        if f.name == "map":
            assert (a is None) == (b is None), "map presence"
            if b is not None:
                for g in dataclasses.fields(MapArrays):
                    same_array(getattr(a, g.name), getattr(b, g.name), f"map.{g.name}")
        elif isinstance(b, np.ndarray):
            same_array(a, b, f.name)
        else:
            assert a == b, f"{f.name}: {a!r} != {b!r}"


def direct(layout: dict[int, list], with_map: bool = True, split: str = SPLIT) -> dict[int, ScenarioArrays]:
    """uid -> the scenario parsed straight from the proto that went into the shard."""
    return {make_uid(split, i, rec): parse_scenario(sc.SerializeToString(), split, i, rec, with_map=with_map)
            for i, scenes in layout.items() for rec, sc in enumerate(scenes)}


def stat_key(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return st.st_ino, st.st_mtime_ns, st.st_size


def flip_byte(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x5A
    path.write_bytes(bytes(data))


# ---- one part: content -----------------------------------------------------------------------------

def test_part_roundtrip_field_by_field(roots: Roots, protos: list) -> None:
    layout = {3: protos[0:3] + [protos[12]], 7: [protos[9], protos[13], protos[15]]}     # both in part 0
    files = write_shards(roots.raw, layout, 12)
    log = ingest.ingest_part(SPLIT, 0, [files[7], files[3]], **roots.kw())                # order must not matter

    expected = direct(layout)
    assert log["status"] == "ok" and log["split"] == SPLIT and log["part"] == 0
    assert log["with_map"] is True and log["has_maps"] is True and log["stale_maps_removed"] is False
    assert [(d["shard"], d["name"], d["bytes"], d["records"]) for d in log["shards"]] == [
        (3, files[3].name, files[3].stat().st_size, 4), (7, files[7].name, files[7].stat().st_size, 3)]
    assert log["records_read"] == log["scenarios_written"] == 7
    assert log["bytes_in"] == files[3].stat().st_size + files[7].stat().st_size
    tracks, maps = store.part_path(SPLIT, 0, "tracks", roots.store), store.part_path(SPLIT, 0, "maps", roots.store)
    assert (log["tracks_path"], log["maps_path"]) == (str(tracks), str(maps))
    assert (log["tracks_bytes"], log["maps_bytes"]) == (tracks.stat().st_size, maps.stat().st_size)
    assert log["bytes_out"] == tracks.stat().st_size + maps.stat().st_size
    # flag bits: protos[12] has SDC gaps, [13] no SDC, [15] SDC gaps and a timestamp moved by +50 ms (a step of
    # 0.15 s plus rounding, which counts as a dropped frame, and a step of 0.05 s)
    want = {name: sum(bool(s.flags & bit) for s in expected.values()) for name, bit in FLAG_BITS.items()}
    assert want == {"len_mismatch": 0, "ts_irregular": 1, "sdc_invalid": 1, "unknown_fields": 0, "sdc_gaps": 2,
                    "ts_dropped": 1}
    assert log["flag_counts"] == want and log["n_flagged"] == 3
    assert log["seconds"] >= 0.0 and log["peak_rss_mb"] > 20.0
    log_path = roots.logs / SPLIT / "part-000.json"
    assert log["log_path"] == str(log_path) and json.loads(log_path.read_text()) == log
    assert roots.part_files() == [f"{SPLIT}/maps/part-000.parquet", f"{SPLIT}/tracks/part-000.parquet"]

    # rows are ordered by (shard index, record index), and every scenario equals the direct parse
    stored = list(store.read_part(SPLIT, 0, roots.store))
    assert [s.uid for s in stored] == sorted(expected) == [make_uid(SPLIT, i, r) for i in (3, 7) for r in range(len(layout[i]))]
    store.write_index(SPLIT, roots.store)
    index = store.read_index(SPLIT, roots.store)
    for uid, ref in expected.items():
        assert_same_scenario(store.load_scenario(uid, roots.store, index=index), ref)
        assert_same_scenario(store.load_scenario(uid, roots.store, with_map=False),
                             dataclasses.replace(ref, map=None))
    assert stored[3].flags == FLAG_SDC_GAPS and stored[4].n_steps == 199 and stored[4].map.sig_t.size > 0
    assert stored[5].flags == FLAG_SDC_INVALID and stored[5].sdc_track_index == -1
    assert stored[6].flags == FLAG_SDC_GAPS | FLAG_TS_IRREGULAR | FLAG_TS_DROPPED


def test_part_without_map(roots: Roots, protos: list) -> None:
    layout = {20: protos[4:6], 21: [protos[10]]}
    files = write_shards(roots.raw, layout, 30)
    log = ingest.ingest_part(SPLIT, 2, files.values(), with_map=False, **roots.kw())
    assert log["with_map"] is False and log["has_maps"] is False and log["maps_path"] is None
    assert log["maps_bytes"] == 0 and log["bytes_out"] == log["tracks_bytes"] > 0
    assert roots.part_files() == [f"{SPLIT}/tracks/part-002.parquet"]
    store.write_index(SPLIT, roots.store)
    for uid, ref in direct(layout, with_map=False).items():
        assert ref.map is None
        assert_same_scenario(store.load_scenario(uid, roots.store), ref)
    assert store.read_index(SPLIT, roots.store).column("n_features").to_pylist() == [-1, -1, -1]


def test_default_locations_come_from_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protos: list) -> None:
    for name in ("RAW", "STORE", "LOGS", "MANIFESTS"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    (tmp_path / "raw" / SPLIT).mkdir(parents=True)
    files = write_shards(tmp_path / "raw" / SPLIT, {0: protos[5:7]}, 1)
    parts, missing = ingest.plan_parts(SPLIT)
    assert parts == {0: [files[0]]} and missing == {}
    log = ingest.ingest_part(SPLIT, 0, parts[0])
    assert log["log_path"] == str(tmp_path / "logs" / "ingest" / SPLIT / "part-000.json")
    assert log["tracks_path"] == str(tmp_path / "store" / SPLIT / "tracks" / "part-000.parquet")
    assert Path(log["log_path"]).is_file() and Path(log["tracks_path"]).is_file()


def test_bad_shard_arguments(roots: Roots, protos: list) -> None:
    files = write_shards(roots.raw, {1: protos[5:6], 12: protos[5:6]}, 20)
    other = roots.raw / shard_name(1, 20, "validation")
    other.write_bytes(files[1].read_bytes())
    for args, text in (
        ((SPLIT, 0, [files[12]]), "belongs to part 1"),
        ((SPLIT, 0, [other]), "not a shard name"),
        ((SPLIT, 0, [files[1], roots.raw / "copy" / files[1].name]), "given twice"),
        ((SPLIT, 0, []), "no shards"),
        (("no_such_split", 0, [files[1]]), "unknown split"),
    ):
        with pytest.raises(ValueError, match=text):
            ingest.ingest_part(*args, **roots.kw())
    assert roots.part_files() == [] and not roots.logs.exists()


# ---- one part: idempotency -------------------------------------------------------------------------

def test_idempotent(roots: Roots, protos: list) -> None:
    layout = {0: protos[0:2], 1: protos[2:3], 2: protos[9:10]}
    files = write_shards(roots.raw, layout, 3)
    tracks, maps = store.part_path(SPLIT, 0, "tracks", roots.store), store.part_path(SPLIT, 0, "maps", roots.store)
    log_path = roots.logs / SPLIT / "part-000.json"
    first = ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    before = [stat_key(p) for p in (tracks, maps, log_path)]

    # same request: nothing is read or written (the shards could even be unreadable now)
    for p in files.values():
        os.chmod(p, 0)
    again = ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    for p in files.values():
        os.chmod(p, 0o644)
    assert again == {**first, "status": "skipped"}
    assert [stat_key(p) for p in (tracks, maps, log_path)] == before
    # the stored maps satisfy a request without maps as well
    assert ingest.ingest_part(SPLIT, 0, files.values(), with_map=False, **roots.kw())["status"] == "skipped"
    assert [stat_key(p) for p in (tracks, maps, log_path)] == before

    # force writes the same content again
    old = tracks.read_bytes(), maps.read_bytes()
    forced = ingest.ingest_part(SPLIT, 0, files.values(), force=True, **roots.kw())
    assert forced["status"] == "ok" and stat_key(tracks)[0] != before[0][0]
    assert (tracks.read_bytes(), maps.read_bytes()) == old

    # a request that leaves out shards of the part on disk is refused unless forced (it would drop scenarios)
    held = [stat_key(p) for p in (tracks, maps, log_path)]
    with pytest.raises(IngestError, match="holds shards 1 that this request leaves out"):
        ingest.ingest_part(SPLIT, 0, [files[0], files[2]], **roots.kw())
    assert [stat_key(p) for p in (tracks, maps, log_path)] == held
    assert not log_path.with_suffix(".error.json").exists()
    fewer = ingest.ingest_part(SPLIT, 0, [files[0], files[2]], force=True, **roots.kw())
    assert fewer["status"] == "ok" and fewer["scenarios_written"] == 3
    assert [s.uid for s in store.read_part(SPLIT, 0, roots.store)] == [
        make_uid(SPLIT, 0, 0), make_uid(SPLIT, 0, 1), make_uid(SPLIT, 2, 0)]
    assert ingest.ingest_part(SPLIT, 0, [files[2], files[0]], **roots.kw())["status"] == "skipped"
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "ok"   # more shards: no force needed

    # a shard that changed size, an output that is not what the log describes, a missing log: all redone
    synth.write_synthetic_shard(files[1], protos[2:4])
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["scenarios_written"] == 5
    maps.unlink()
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "ok" and maps.is_file()
    tracks.write_bytes(tracks.read_bytes()[:-8])
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "ok"
    log_path.unlink()
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "ok"
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "skipped"
    store.write_index(SPLIT, roots.store)
    for uid, ref in direct({0: protos[0:2], 1: protos[2:4], 2: protos[9:10]}).items():
        assert_same_scenario(store.load_scenario(uid, roots.store), ref)


def test_maps_follow_the_tracks(roots: Roots, protos: list) -> None:
    files = write_shards(roots.raw, {0: protos[0:2], 1: protos[2:3]}, 2)
    maps = store.part_path(SPLIT, 0, "maps", roots.store)

    # tracks only, then a request with maps: the part is redone with maps
    assert ingest.ingest_part(SPLIT, 0, files.values(), with_map=False, **roots.kw())["has_maps"] is False
    with_maps = ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    assert with_maps["status"] == "ok" and with_maps["has_maps"] is True
    kept = stat_key(maps)

    # a forced tracks-only run of the same shards keeps the maps file: it still belongs to these scenarios
    log = ingest.ingest_part(SPLIT, 0, files.values(), with_map=False, force=True, **roots.kw())
    assert log["with_map"] is False and log["has_maps"] is True and log["stale_maps_removed"] is False
    assert stat_key(maps) == kept and log["maps_bytes"] == kept[2] and log["bytes_out"] == log["tracks_bytes"]
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "skipped"
    assert all(s.map is not None for s in store.read_part(SPLIT, 0, roots.store))

    # a (forced) tracks-only run of other shards makes the maps file stale: it is removed, readers keep working
    log = ingest.ingest_part(SPLIT, 0, [files[1]], with_map=False, force=True, **roots.kw())
    assert log["has_maps"] is False and log["stale_maps_removed"] is True and not maps.exists()
    assert [s.map for s in store.read_part(SPLIT, 0, roots.store)] == [None]
    assert store.build_index(SPLIT, roots.store).num_rows == 1


def test_part_lock(roots: Roots, protos: list) -> None:
    files = write_shards(roots.raw, {0: protos[5:6]}, 1)
    lock = roots.logs / SPLIT / "part-000.lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "a") as fh:                       # stands for another process ingesting the part
        fcntl.flock(fh, fcntl.LOCK_EX)
        with pytest.raises(IngestError, match="being ingested by another process"):
            ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
        assert roots.part_files() == [] and sorted(p.name for p in lock.parent.iterdir()) == ["part-000.lock"]
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "ok"


# ---- one part: damaged input -----------------------------------------------------------------------

def damage_payload(path: Path) -> None:
    flip_byte(path, path.stat().st_size // 2)


def damage_length(path: Path) -> None:
    flip_byte(path, 3)


def truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-1000])


def not_a_scenario(path: Path) -> None:
    write_records(path, [b"\xff\xff\xff\xff not a Scenario proto"])     # intact TFRecord, garbage payload


@pytest.mark.parametrize(("damage", "cause"), [
    (damage_payload, TFRecordError), (damage_length, TFRecordError), (truncate, TFRecordError),
    (not_a_scenario, DecodeError), (Path.unlink, FileNotFoundError),
])
def test_damaged_shard_fails_the_part_without_output(roots: Roots, protos: list, damage, cause) -> None:
    files = write_shards(roots.raw, {10: protos[0:2], 11: protos[2:4], 12: protos[4:5]}, 20)
    damage(files[11])
    with pytest.raises(IngestError) as err:
        ingest.ingest_part(SPLIT, 1, files.values(), **roots.kw())
    assert isinstance(err.value.__cause__, cause)
    assert f"{SPLIT} part 001" in str(err.value) and cause.__name__ in str(err.value)
    if cause is not FileNotFoundError:
        assert "shard 00011" in str(err.value) and str(files[11]) in str(err.value)

    assert roots.part_files() == []                    # no part file, no temporary file
    assert not (roots.logs / SPLIT / "part-001.json").exists()
    error = json.loads((roots.logs / SPLIT / "part-001.error.json").read_text())
    assert error["status"] == "failed" and error["error"] == str(err.value) and error["part"] == 1
    with pytest.raises(FileNotFoundError):             # the store has no part
        store.build_index(SPLIT, roots.store)

    # once the shard is whole again the part goes through and the error file disappears
    synth.write_synthetic_shard(files[11], protos[2:4])
    assert ingest.ingest_part(SPLIT, 1, files.values(), **roots.kw())["scenarios_written"] == 5
    assert sorted(p.name for p in (roots.logs / SPLIT).iterdir()) == ["part-001.json", "part-001.lock"]


def test_damage_in_the_last_record_is_noticed_after_many_good_ones(roots: Roots, protos: list) -> None:
    """More scenarios than one store row group, so row groups were already written when the damage is met."""
    files = write_shards(roots.raw, {0: protos[:9] * 2, 1: protos[:9] * 2}, 2)
    flip_byte(files[1], files[1].stat().st_size - 100)
    with pytest.raises(IngestError, match=r"shard 00001 .*record 17: TFRecordError"):
        ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    assert roots.part_files() == []
    error = json.loads((roots.logs / SPLIT / "part-000.error.json").read_text())
    assert error["records_read"] == 18 + 17


def test_failed_rerun_keeps_the_earlier_output(roots: Roots, protos: list) -> None:
    files = write_shards(roots.raw, {0: protos[0:2], 1: protos[2:3]}, 2)
    first = ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    watched = [Path(first["tracks_path"]), Path(first["maps_path"]), Path(first["log_path"])]
    before = [(stat_key(p), p.read_bytes()) for p in watched]

    damage_payload(files[1])                           # same size, so the request is unchanged
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "skipped"
    with pytest.raises(IngestError):
        ingest.ingest_part(SPLIT, 0, files.values(), force=True, **roots.kw())
    assert [(stat_key(p), p.read_bytes()) for p in watched] == before
    assert roots.part_files() == [f"{SPLIT}/maps/part-000.parquet", f"{SPLIT}/tracks/part-000.parquet"]
    assert (roots.logs / SPLIT / "part-000.error.json").is_file()
    assert ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())["status"] == "skipped"


# ---- planning and the worker-count rule --------------------------------------------------------------

def test_worker_count_rule() -> None:
    # W = max(1, min(requested, floor((MemAvailable_GB - 3) / 1.2)))
    assert ingest.worker_count(6, 16.0) == 6            # floor(13 / 1.2) = 10
    assert ingest.worker_count(6, 10.0) == 5            # floor(7 / 1.2) = 5
    assert ingest.worker_count(6, 6.0) == 2             # floor(3 / 1.2) = 2
    assert ingest.worker_count(6, 5.39) == 1            # floor(2.39 / 1.2) = 1
    assert ingest.worker_count(6, 4.0) == 1             # floor(1 / 1.2) = 0 -> at least one
    assert ingest.worker_count(6, 0.5) == 1             # negative budget -> at least one
    assert ingest.worker_count(1, 64.0) == 1
    assert ingest.worker_count(12, 64.0) == 12
    assert ingest.worker_count(0, 64.0) == 1
    assert ingest.worker_count(4, float("inf")) == 4    # MemAvailable unknown
    for requested in range(1, 9):
        for tenths in range(0, 200):
            mem = tenths / 10
            want = max(1, min(requested, int(np.floor((mem - 3) / 1.2))))
            assert ingest.worker_count(requested, mem) == want
    assert 0.0 < REAL_MEM_AVAILABLE_GB() < 1e5          # GiB, read from /proc/meminfo


def test_parse_shard_spec() -> None:
    assert ingest.parse_shard_spec("0-19") == list(range(20))
    assert ingest.parse_shard_spec("0,3,7") == [0, 3, 7]
    assert ingest.parse_shard_spec("7, 3,0-1,3") == [0, 1, 3, 7]
    assert ingest.parse_shard_spec("5") == [5] and ingest.parse_shard_spec("5-5") == [5]
    for bad in ("", "a", "3-", "-3", "1,,2", "5-2", "1.5", "0-3-5"):
        with pytest.raises(ValueError):
            ingest.parse_shard_spec(bad)


def touch_shards(raw: Path, indices, total: int, size: int = 10) -> dict[int, Path]:
    out = {}
    for i in indices:
        out[i] = raw / shard_name(i, total)
        out[i].write_bytes(b"x" * size)
    return out


def test_plan_without_manifest(roots: Roots, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ingest.plan_parts(SPLIT, None, roots.raw.parent / "absent", roots.manifest) == ({}, {})
    assert ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest) == ({}, {})
    files = touch_shards(roots.raw, [*range(0, 15), *range(20, 25)], 25)
    # ignored: a download in progress, a hidden temporary file, another split, a directory with a shard's name
    (roots.raw / (shard_name(15, 25) + "_.gstmp")).write_bytes(b"x")
    (roots.raw / ("." + shard_name(16, 25) + ".123.tmp")).write_bytes(b"x")
    (roots.raw / shard_name(17, 25, "validation")).write_bytes(b"x")
    (roots.raw / shard_name(18, 25)).mkdir()

    # the split has 25 shards (from the file names): part 0 = 0-9, part 1 = 10-19, part 2 = 20-24
    parts, missing = ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)
    assert parts == {0: [files[i] for i in range(10)], 2: [files[i] for i in range(20, 25)]}
    assert missing == {1: [15, 16, 17, 18, 19]}

    # an explicit list: parts are planned with the listed shards that exist
    parts, missing = ingest.plan_parts(SPLIT, [12, 3, 17, 14, 3, 40], roots.raw, roots.manifest)
    assert parts == {0: [files[3]], 1: [files[12], files[14]]} and missing == {1: [17], 4: [40]}
    assert ingest.plan_parts(SPLIT, [], roots.raw, roots.manifest) == ({}, {})

    # the project scope (womdcut.download.SCOPE) limits what "all shards" means
    monkeypatch.setitem(ingest.SCOPE, SPLIT, 12)
    parts, missing = ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)
    assert parts == {0: [files[i] for i in range(10)], 1: [files[10], files[11]]} and missing == {}
    assert ingest.plan_parts(SPLIT, [22], roots.raw, roots.manifest) == ({2: [files[22]]}, {})

    touch_shards(roots.raw, [3], 30)
    with pytest.raises(ValueError, match="two files for shard 3"):
        ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)
    (roots.raw / shard_name(3, 30)).unlink()
    touch_shards(roots.raw, [26], 30)
    with pytest.raises(ValueError, match="disagree on the number of shards"):
        ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)


def test_plan_with_manifest(roots: Roots) -> None:
    files = touch_shards(roots.raw, range(0, 18), 30)
    listed = {i: roots.raw / shard_name(i, 30) for i in range(30)}
    write_manifest(roots.manifest, listed, sizes={i: 10 for i in range(30)})
    files[4].write_bytes(b"x" * 7)                      # partly downloaded: size differs from the listing
    stray = roots.raw / shard_name(25, 31)              # exists, but the listing does not name it
    stray.write_bytes(b"x" * 10)

    parts, missing = ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)
    assert parts == {} and missing == {0: [4], 1: [18, 19], 2: list(range(20, 30))}
    files[4].write_bytes(b"x" * 10)
    parts, missing = ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest)
    assert parts == {0: [files[i] for i in range(10)]} and sorted(missing) == [1, 2]

    files[4].write_bytes(b"x" * 11)
    parts, missing = ingest.plan_parts(SPLIT, [3, 4, 12, 25], roots.raw, roots.manifest)
    assert parts == {0: [files[3]], 1: [files[12]]} and missing == {0: [4], 2: [25]}

    # a listing of another split says nothing about this one: no shard is in scope
    write_manifest(roots.manifest, {i: roots.raw / shard_name(i, 30, "validation") for i in range(30)})
    assert ingest.plan_parts(SPLIT, None, roots.raw, roots.manifest) == ({}, {})


# ---- worker processes --------------------------------------------------------------------------------

def pool_task(task: dict) -> dict:
    """Runs inside a worker process, which imports this module by name."""
    start = time.monotonic()
    if task.get("die"):
        os.kill(os.getpid(), signal.SIGKILL)
    if "pid_file" in task:
        Path(task["pid_file"]).write_text(str(os.getpid()))
    time.sleep(task.get("sleep", 0.0))
    return {"status": "ok", "n": task["n"], "pid": os.getpid(), "start": start, "end": time.monotonic()}


def test_workers_one_task_at_a_time_two_tasks_per_process_and_death_is_reported() -> None:
    tasks = [{"n": n, "sleep": 0.05, "die": n == 3} for n in range(9)]
    out = list(ingest._run_tasks(tasks, 2, pool_task))
    assert sorted(task["n"] for task, _ in out) == list(range(9))          # every task reported exactly once
    by_n = {task["n"]: result for task, result in out}
    assert by_n[3]["status"] == "failed" and "worker process died (exit code -9)" in by_n[3]["error"]
    ok = [r for n, r in by_n.items() if n != 3]
    assert all(r["status"] == "ok" and r["pid"] != os.getpid() for r in ok)
    per_process = Counter(r["pid"] for r in ok)
    assert max(per_process.values()) <= ingest.MAX_TASKS_PER_CHILD == 2 and len(per_process) >= 4
    for pid in per_process:                                                # a worker never runs two tasks at once
        spans = sorted((r["start"], r["end"]) for r in ok if r["pid"] == pid)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    events = sorted([(r["start"], 1) for r in ok] + [(r["end"], -1) for r in ok])
    assert max(np.cumsum([step for _, step in events])) <= 2               # never more than n_workers tasks
    assert list(ingest._run_tasks([], 3, pool_task)) == []


def test_stopping_early_terminates_the_workers(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    t0 = time.monotonic()
    results = ingest._run_tasks([{"n": 0}, {"n": 1, "sleep": 300.0, "pid_file": str(pid_file)}], 2, pool_task)
    task, result = next(results)
    assert task["n"] == 0 and result["status"] == "ok"
    while not pid_file.exists() or not pid_file.read_text():           # the second worker has started its task
        assert time.monotonic() - t0 < 60.0
        time.sleep(0.01)
    results.close()
    assert time.monotonic() - t0 < 60.0
    for pid in (result["pid"], int(pid_file.read_text())):             # both workers are gone
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_no_new_task_while_memory_is_short(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    state = {"calls": 0, "recovered": None}

    def mem_available_gb() -> float:
        state["calls"] += 1
        if state["calls"] == 1:
            return 64.0                                # the first task starts
        if state["calls"] <= 8:
            return 2.4                                 # then MemAvailable is below 2.5 GB for seven looks
        if state["recovered"] is None:
            state["recovered"] = time.monotonic()
        return 2.6

    monkeypatch.setattr(ingest, "mem_available_gb", mem_available_gb)
    monkeypatch.setattr(ingest, "_POLL_S", 0.02)
    out = {task["n"]: r for task, r in ingest._run_tasks([{"n": 0}, {"n": 1}, {"n": 2}], 3, pool_task)}
    assert [out[n]["status"] for n in range(3)] == ["ok"] * 3
    assert state["recovered"] is not None
    assert out[1]["start"] >= state["recovered"] and out[2]["start"] >= state["recovered"]
    assert capsys.readouterr().out.count("no new part is started") == 1


# ---- the driver ----------------------------------------------------------------------------------------

def test_run_ingest_end_to_end(roots: Roots, protos: list, capsys: pytest.CaptureFixture,
                               monkeypatch: pytest.MonkeyPatch) -> None:
    # 23 shards: part 0 = 0-9, part 1 = 10-19, part 2 = 20-22; one scene per shard, two in shards 0 and 20
    layout = {i: [protos[i % len(protos)]] for i in range(23)}
    layout[0] = [protos[0], protos[12]]
    layout[20] = [protos[13], protos[11]]
    files = write_shards(roots.raw, layout, 23)
    write_manifest(roots.manifest, files)
    whole_19, whole_21 = files[19].read_bytes(), files[21].read_bytes()
    files[19].unlink()                                  # not downloaded yet
    files[21].write_bytes(whole_21[:-500])              # download in progress
    damage_payload(files[15])                           # damaged (same size), but shard 19 is missing anyway

    out = ingest.run_ingest(SPLIT, workers=2, **roots.driver_kw())
    text = capsys.readouterr().out
    assert (out["n_ok"], out["n_skipped"], out["n_failed"]) == (1, 0, 0) and out["missing"] == {1: [19], 2: [21]}
    assert [p["part"] for p in out["parts"]] == [0] and out["parts"][0]["scenarios_written"] == 11
    assert out["workers"] == 1                          # never more workers than parts
    assert text.count("part 000 (1/1) ok: 10 shards, 11 scenarios") == 1 and "not ready" in text
    assert roots.part_files() == [f"{SPLIT}/maps/part-000.parquet", f"{SPLIT}/tracks/part-000.parquet"]

    # the downloads finish; part 1 still holds the damaged shard 15
    files[19].write_bytes(whole_19)
    files[21].write_bytes(whole_21)
    out = ingest.run_ingest(SPLIT, workers=2, **roots.driver_kw())
    text = capsys.readouterr().out
    assert (out["n_ok"], out["n_skipped"], out["n_failed"]) == (1, 1, 1) and out["missing"] == {}
    assert out["workers"] == 2
    status = {p["part"]: p["status"] for p in out["parts"]}
    assert status == {0: "skipped", 1: "failed", 2: "ok"}
    assert "shard 00015" in out["parts"][1]["error"] and "TFRecordError" in out["parts"][1]["error"]
    assert text.count("already complete: 1 parts (0)") == 1
    assert sum("part 001" in line and "FAILED" in line for line in text.splitlines()) == 1
    assert sum("part 002" in line and " ok: 3 shards, 4 scenarios" in line for line in text.splitlines()) == 1
    assert roots.part_files() == [f"{SPLIT}/maps/part-000.parquet", f"{SPLIT}/maps/part-002.parquet",
                                  f"{SPLIT}/tracks/part-000.parquet", f"{SPLIT}/tracks/part-002.parquet"]
    assert (roots.logs / SPLIT / "part-001.error.json").is_file()

    # repaired: only part 1 is run; afterwards nothing is left to do and no worker is started
    synth.write_synthetic_shard(files[15], layout[15])
    out = ingest.run_ingest(SPLIT, workers=2, **roots.driver_kw())
    assert {p["part"]: p["status"] for p in out["parts"]} == {0: "skipped", 1: "ok", 2: "skipped"}

    def no_tasks(tasks, n_workers):
        assert tasks == []
        yield from ()

    with monkeypatch.context() as patch:
        patch.setattr(ingest, "_run_tasks", no_tasks)
        out = ingest.run_ingest(SPLIT, workers=2, **roots.driver_kw())
    assert (out["n_ok"], out["n_skipped"], out["n_failed"]) == (0, 3, 0)
    capsys.readouterr()

    # an explicit shard list: the part is made of the listed shards only (and replaces the fuller one)
    out = ingest.run_ingest(SPLIT, [20, 22, 23], workers=1, with_map=False, force=True, **roots.driver_kw())
    assert out["missing"] == {2: [23]} and out["parts"][0]["status"] == "ok"
    assert [d["shard"] for d in out["parts"][0]["shards"]] == [20, 22]
    assert "without their unusable shards (23): parts 2" in capsys.readouterr().out
    out = ingest.run_ingest(SPLIT, workers=2, **roots.driver_kw())
    assert {p["part"]: p["status"] for p in out["parts"]} == {0: "skipped", 1: "skipped", 2: "ok"}

    # ---- index content -------------------------------------------------------------------------------
    monkeypatch.setattr(paths, "fast_ok", lambda extra_gb=0.0: True)
    info = ingest.write_split_index(SPLIT, roots.store, roots.store.parent / "fast_index")
    index = store.read_index(SPLIT, roots.store)
    expected = direct(layout)
    assert info["rows"] == index.num_rows == len(expected) == 25 and info["parts"] == 3
    rows = {r["uid"]: r for r in index.to_pylist()}
    assert list(rows) == sorted(expected)               # ordered by (part, row) = (shard index, record index)
    row_in_part: Counter = Counter()
    for uid, ref in sorted(expected.items()):
        r = rows[uid]
        assert r["part"] == ref.shard // 10 and r["row"] == row_in_part[r["part"]]
        row_in_part[r["part"]] += 1
        assert (r["scenario_id"], r["n_tracks"], r["n_steps"]) == (ref.scenario_id, ref.n_tracks, ref.n_steps)
        assert (r["n_features"], r["flags"]) == (ref.map.n_features, ref.flags)
        assert r["sdc_track_index"] == ref.sdc_track_index
        assert r["n_vehicles"] == int((ref.object_type == TYPE_VEHICLE).sum())
        if ref.sdc_track_index < 0:
            assert r["sdc_max_run_ge5"] == 0 and np.isnan(r["sdc_mean_speed"])
            continue
        valid = ref.valid[ref.sdc_track_index]
        speed = ref.speed()[ref.sdc_track_index]
        run = best = 0
        for t in range(ref.n_steps):                    # longest run of valid states at 5 m/s or more
            run = run + 1 if valid[t] and speed[t] >= 5.0 else 0
            best = max(best, run)
        assert r["sdc_max_run_ge5"] == best
        assert r["sdc_mean_speed"] == pytest.approx(float(np.mean(speed[valid], dtype=np.float64)), rel=1e-12)
    assert {r["flags"] for r in rows.values()} >= {0, FLAG_SDC_GAPS, FLAG_SDC_INVALID}
    for uid in (make_uid(SPLIT, 0, 1), make_uid(SPLIT, 15, 0), make_uid(SPLIT, 20, 1), make_uid(SPLIT, 22, 0)):
        assert_same_scenario(store.load_scenario(uid, roots.store, index=index), expected[uid])


def test_index_copy_on_the_ssd(roots: Roots, protos: list, monkeypatch: pytest.MonkeyPatch) -> None:
    files = write_shards(roots.raw, {0: protos[0:2]}, 1)
    ingest.ingest_part(SPLIT, 0, files.values(), **roots.kw())
    fast = roots.store.parent / "fast" / "store" / "index"
    asked: list[float] = []

    def fast_ok(extra_gb: float = 0.0, allow: bool = True) -> bool:
        asked.append(extra_gb)
        return allow

    monkeypatch.setattr(paths, "fast_ok", fast_ok)
    info = ingest.write_split_index(SPLIT, roots.store, fast)
    main, copy = store.index_path(SPLIT, roots.store), fast / f"{SPLIT}.parquet"
    assert info == {"split": SPLIT, "path": str(main), "fast_path": str(copy), "rows": 2, "parts": 1,
                    "bytes": main.stat().st_size}
    assert copy.read_bytes() == main.read_bytes() and [p.name for p in fast.iterdir()] == [copy.name]
    assert asked == [pytest.approx(main.stat().st_size / 1e9)]

    # no room on the SSD: the store index is still written and the outdated copy is removed
    monkeypatch.setattr(paths, "fast_ok", lambda extra_gb=0.0: fast_ok(extra_gb, allow=False))
    info = ingest.write_split_index(SPLIT, roots.store, fast)
    assert info["fast_path"] is None and not copy.exists() and main.is_file()

    # the store itself on the SSD: the index is its own copy, so nothing is copied and nothing is removed
    monkeypatch.setattr(paths, "fast_ok", lambda extra_gb=0.0: pytest.fail("fast_ok must not be consulted"))
    info = ingest.write_split_index(SPLIT, roots.store, roots.store / "index")
    assert info["fast_path"] == info["path"] == str(main) and main.is_file()

    with pytest.raises(FileNotFoundError):
        ingest.write_split_index("validation", roots.store, fast)


def test_ssd_budget_limits_the_parts_started(roots: Roots, protos: list, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture) -> None:
    files = write_shards(roots.raw, {0: protos[0:2], 10: protos[2:3], 20: protos[3:4]}, 30)
    monkeypatch.setattr(paths, "FAST", roots.store.parent)            # the store lies inside the SSD directory
    need0 = ingest.STORE_RAW_RATIO * files[0].stat().st_size / 1e9      # estimate for part 0 (no part written yet)
    monkeypatch.setattr(paths, "fast_budget_gb", lambda: 1.0001 * need0)
    out = ingest.run_ingest(SPLIT, [0, 10, 20], workers=1, **roots.driver_kw())
    assert out["over_budget"] == [1, 2] and out["n_ok"] == 1 and out["n_failed"] == 0
    assert "SSD budget exhausted: 2 parts not started (1-2)" in capsys.readouterr().out
    assert sorted(p.name for p in (roots.store / SPLIT / "tracks").iterdir()) == ["part-000.parquet"]

    # the ratio of the parts written so far replaces the default
    log = json.loads((roots.logs / SPLIT / "part-000.json").read_text())
    assert ingest._store_raw_ratio(SPLIT, roots.logs) == pytest.approx(log["bytes_out"] / log["bytes_in"])

    monkeypatch.setattr(paths, "FAST", roots.store.parent / "elsewhere")   # store not on the SSD: no budget
    out = ingest.run_ingest(SPLIT, [0, 10, 20], workers=1, **roots.driver_kw())
    assert out["over_budget"] == [] and out["n_ok"] == 2 and out["n_skipped"] == 1


def test_fast_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "FAST", tmp_path)
    monkeypatch.setattr(paths, "SSD_MIN_FREE_GB", 0.0)
    monkeypatch.setattr(paths, "FAST_CAP_GB", 1e-5)                   # 10 kB
    (tmp_path / "a.bin").write_bytes(b"x" * 4000)
    assert paths.fast_budget_gb() == pytest.approx(6e-6)
    (tmp_path / "b.bin").write_bytes(b"x" * 8000)
    assert paths.fast_budget_gb() == 0.0
    monkeypatch.setattr(paths, "FAST_CAP_GB", 1e6)
    monkeypatch.setattr(paths, "SSD_MIN_FREE_GB", 1e9)                # far more than any disk: no room
    assert paths.fast_budget_gb() == 0.0


def _child(code: str, **env: str) -> str:
    """stdout of `python -c code` in a fresh process with the test environment plus `env`."""
    full = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **env}
    out = subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_lower_priority_in_a_child_process() -> None:
    psutil = pytest.importorskip("psutil")
    code = ("import os, psutil\nfrom womdcut import ingest\ningest.lower_priority()\n"
            "print(os.nice(0), int(psutil.Process().ionice().ioclass))")
    assert _child(code).split() == ["19", str(int(psutil.IOPRIO_CLASS_IDLE))]


def test_store_root_from_the_environment(tmp_path: Path) -> None:
    code = "from womdcut import paths\nprint(paths.STORE)"
    assert _child(code, WOMD_STORE_ROOT=str(tmp_path / "ssd" / "store")) == str(tmp_path / "ssd" / "store")
    env = {k: v for k, v in os.environ.items() if k != "WOMD_STORE_ROOT"}
    full = {**env, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "WOMD_DATA_ROOT": str(tmp_path / "d")}
    out = subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == str(tmp_path / "d" / "store")


# ---- command line ------------------------------------------------------------------------------------

def test_scripts(tmp_path: Path, protos: list) -> None:
    """scripts/s10_parse.py and scripts/s11_index.py with the data root moved to tmp_path (WOMD_DATA_ROOT)."""
    if REAL_MEM_AVAILABLE_GB() < 4.0:
        pytest.skip("the scripts wait for memory when MemAvailable is below 2.5 GB")
    split = "validation"
    data, fast = tmp_path / "data", tmp_path / "fast"
    raw = data / "raw" / paths.WOMD_VERSION / "scenario" / split
    raw.mkdir(parents=True)
    layout = {0: protos[0:2], 1: [protos[9]], 2: [protos[12]]}
    files = {i: raw / paths.SPLITS[split][0].format(i=i) for i in layout}
    for i, scenes in layout.items():
        synth.write_synthetic_shard(files[i], scenes)
    write_manifest(data / "manifests" / f"remote_{split}.csv", files, split=split)
    env = {**{k: v for k, v in os.environ.items() if k != "WOMD_STORE_ROOT"},   # never the real store on the SSD
           "WOMD_DATA_ROOT": str(data), "WOMD_FAST_ROOT": str(fast), "WOMD_SSD_MIN_FREE_GB": "0",
           "WOMD_CODE": str(REPO), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}

    def run(script: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(REPO / "scripts" / script), *args], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=120)

    done = run("s10_parse.py", "--split", split, "--shards", "0-1", "--workers", "2")
    assert done.returncode == 0, done.stderr
    assert "part 000 (1/1) ok: 2 shards, 3 scenarios" in done.stdout
    log = json.loads((data / "logs" / "ingest" / split / "part-000.json").read_text())
    assert log["status"] == "ok" and log["scenarios_written"] == 3 and log["has_maps"] is True
    assert log["tracks_path"] == str(data / "store" / split / "tracks" / "part-000.parquet")

    done = run("s11_index.py", "--split", split)
    assert done.returncode == 0, done.stderr
    main, copy = data / "store" / "index" / f"{split}.parquet", fast / "store" / "index" / f"{split}.parquet"
    assert copy.read_bytes() == main.read_bytes() and "index of 3 scenarios in 1 parts" in done.stdout
    expected = direct({0: layout[0], 1: layout[1]}, split=split)
    assert store.read_index(split, data / "store").column("uid").to_pylist() == sorted(expected)
    for uid, ref in expected.items():
        assert_same_scenario(store.load_scenario(uid, data / "store"), ref)

    # a damaged shard: exit status 1, the complete part of the first run stays
    damage_payload(files[2])
    done = run("s10_parse.py", "--split", split, "--shards", "0,1,2", "--no-map", "--force")
    assert done.returncode == 1 and "FAILED" in done.stdout and "TFRecordError" in done.stdout
    assert json.loads((data / "logs" / "ingest" / split / "part-000.json").read_text()) == log
    done = run("s10_parse.py", "--split", split, "--shards", "0-1")
    assert done.returncode == 0 and "already complete: 1 parts (0)" in done.stdout
    assert run("s10_parse.py", "--split", "synthetic").returncode == 2          # not a WOMD split
    assert run("s11_index.py", "--split", "training").returncode == 1           # no part on disk
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "fast"]       # nothing next to the roots
