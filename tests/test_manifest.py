"""womdcut.manifest on a throw-away store and derived tables."""
from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from womdcut import events, manifest, paths


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    store, derived = tmp_path / "store", tmp_path / "derived"
    for part in (0, 1):
        for sub in ("tracks", "maps"):
            (store / "training_20s" / sub).mkdir(parents=True, exist_ok=True)
            (store / "training_20s" / sub / f"part-{part:03d}.parquet").write_bytes(b"x" * (10 + part))
        for t in manifest.TABLES:
            (derived / t / "training_20s").mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"uid": [part, part + 10]}), derived / t / "training_20s" / f"part-{part:03d}.parquet")
    (store / "index").mkdir()
    (store / "index" / "training_20s.parquet").write_bytes(b"index")
    monkeypatch.setattr(paths, "STORE", store)
    monkeypatch.setattr(events, "default_root", lambda: derived)
    monkeypatch.setattr(manifest, "MANIFEST", tmp_path / "data_manifest.json")
    return store, derived


def test_written_manifest_matches(inputs) -> None:
    m = manifest.write()
    assert set(m["derived"]) == set(manifest.TABLES) and len(m["store"]) == 5 and "numpy" in m["software"]
    assert manifest.check() == [] and manifest.software_changes() == []
    with pytest.raises(FileExistsError):
        manifest.write()


@pytest.mark.parametrize("change", ["missing_part", "tmp_file", "changed_part", "store_size", "extra_store_file",
                                    "missing_index", "empty_part"])
def test_check_reports_every_change(inputs, change) -> None:
    store, derived = inputs
    manifest.write()
    part = derived / "opportunity" / "training_20s" / "part-001.parquet"
    if change == "missing_part":
        part.unlink()
    elif change == "tmp_file":
        (part.parent / "part-001.parquet.tmp").write_bytes(b"")
    elif change == "changed_part":
        pq.write_table(pa.table({"uid": [1, 2, 3]}), part)
    elif change == "store_size":
        (store / "training_20s" / "maps" / "part-000.parquet").write_bytes(b"y" * 99)
    elif change == "extra_store_file":
        (store / "training_20s" / "tracks" / "part-002.parquet").write_bytes(b"z")
    elif change == "missing_index":
        (store / "index" / "training_20s.parquet").unlink()
    else:
        pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}), part)
    assert manifest.check()


def test_write_refuses_incomplete_tables(inputs) -> None:
    _, derived = inputs
    (derived / "events" / "training_20s" / "part-000.parquet").unlink()
    with pytest.raises(RuntimeError):
        manifest.write()


def test_software_change_is_reported_not_refused(inputs) -> None:
    manifest.write()
    m = json.loads(manifest.MANIFEST.read_text())
    m["software"]["numpy"] = "0.0"
    manifest.MANIFEST.write_text(json.dumps(m))
    assert manifest.check() == [] and manifest.software_changes()


def test_write_refuses_an_empty_part_of_a_full_table(inputs) -> None:
    _, derived = inputs
    pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}), derived / "events" / "training_20s" / "part-001.parquet")
    with pytest.raises(RuntimeError):
        manifest.write()
    pq.write_table(pa.table({"uid": [1]}), derived / "events" / "training_20s" / "part-001.parquet")
    pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}), derived / "opportunity_dev" / "training_20s" / "part-001.parquet")
    manifest.write()                                  # an empty development part is normal
