"""womdcut.manifest on a throw-away store and derived tables, and scripts/s49_data_manifest.py, which pins the
validation inputs only when the report of s23 names a build from the code of HEAD (in a throw-away checkout)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from womdcut import events, manifest, paths, sample


def _script(name: str, file: str):
    """scripts/<file> as the module `name` (its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s49 = _script("s49", "s49_data_manifest.py")
s23 = _script("s23", "s23_stitch_validation.py")      # writes the report whose provenance s49 reads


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


# The pseudo-segments of the stitched store of validation_inputs: part -> (uid, n_steps) of each, in file order.
SEG = {0: [(11, 185), (12, 141)], 1: [(21, 185)]}


def _tracks(store: Path, part: int, scenarios: list[tuple[int, int]]) -> None:
    """A track part of validation_seg with the columns the manifest reads (uid, n_steps)."""
    uid, n_steps = zip(*scenarios, strict=True)
    (store / "validation_seg" / "tracks").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"uid": pa.array(uid, pa.uint32()), "n_steps": pa.array(n_steps, pa.uint16())}),
                   store / "validation_seg" / "tracks" / f"part-{part:03d}.parquet")


def _index(store: Path, parts: dict[int, list[tuple[int, int]]]) -> None:
    """The index of validation_seg (womdcut.store: uid, part and row of every scenario) of the track parts `parts`."""
    rows = [(u, p, r) for p, scenarios in parts.items() for r, (u, _) in enumerate(scenarios)]
    uid, part, row = zip(*rows, strict=True)
    pq.write_table(pa.table({"uid": pa.array(uid, pa.uint32()), "part": pa.array(part, pa.uint16()),
                             "row": pa.array(row, pa.uint32())}), store / "index" / "validation_seg.parquet")


def _scenes(derived: Path, part: int, scenarios: list[tuple[int, int]]) -> None:
    """A part of the scenes table of validation_seg (womdcut.events: one row per scenario, with its n_steps)."""
    uid, n_steps = zip(*scenarios, strict=True)
    (derived / "scenes" / "validation_seg").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"uid": list(uid), "n_steps": list(n_steps)}),
                   derived / "scenes" / "validation_seg" / f"part-{part:03d}.parquet")


def _table(derived: Path, t: str, part: int, uids: list[int]) -> None:
    """A part of the derived table `t` of validation_seg with one row per entry of `uids`."""
    (derived / t / "validation_seg").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"uid": uids}), derived / t / "validation_seg" / f"part-{part:03d}.parquet")


@pytest.fixture
def validation_inputs(tmp_path, monkeypatch):
    """The inputs of the validation sample: the stitched store validation_seg (the 2 parts of SEG and their index),
    the store of the source windows (3 parts), the scenes table and the derived tables of validation_seg built from
    its parts, and the link table. Only the files the manifest reads are Parquet files; the others only have sizes."""
    store, derived = tmp_path / "store", tmp_path / "derived"
    for part in (0, 1, 2):
        for sub in ("tracks", "maps"):
            (store / "validation" / sub).mkdir(parents=True, exist_ok=True)
            (store / "validation" / sub / f"part-{part:03d}.parquet").write_bytes(b"x" * (10 + part))
    (store / "index").mkdir()
    (store / "index" / "validation.parquet").write_bytes(b"validation")
    (store / "validation_seg" / "maps").mkdir(parents=True)
    for part, scenarios in SEG.items():
        (store / "validation_seg" / "maps" / f"part-{part:03d}.parquet").write_bytes(b"x" * (10 + part))
        _tracks(store, part, scenarios)
        _scenes(derived, part, scenarios)
        for t in ("events", "opportunity"):
            _table(derived, t, part, [uid for uid, _ in scenarios] * 2)
    _index(store, SEG)
    (derived / "links").mkdir()
    pq.write_table(pa.table({"uid": [1, 2], "anchor": [2, 2]}), derived / "links" / "validation.parquet")
    monkeypatch.setattr(paths, "STORE", store)
    monkeypatch.setattr(events, "default_root", lambda: derived)
    monkeypatch.setattr(manifest, "MANIFEST", tmp_path / "data_manifest.json")
    monkeypatch.setattr(manifest, "MANIFEST_VALIDATION", tmp_path / "data_manifest_validation.json")
    return store, derived


def test_validation_manifest_pins_its_own_inputs(validation_inputs) -> None:
    assert manifest.incomplete("validation") == []
    m = manifest.write("validation")
    assert set(m["derived"]) == {"events", "opportunity", "links"} and set(m["derived"]["links"]) == {"validation.parquet"}
    assert all(len(m["derived"][t]) == 2 for t in ("events", "opportunity"))     # one part per validation_seg part
    assert {k for k in m["store"] if k.startswith("index/")} == {"index/validation_seg.parquet", "index/validation.parquet"}
    assert len(m["store"]) == 2 + 2 * 2 + 2 * 3 and "numpy" in m["software"]
    assert manifest.check("validation") == [] and manifest.software_changes("validation") == []
    assert json.loads(manifest.MANIFEST_VALIDATION.read_text()) == m
    assert not manifest.MANIFEST.exists() and manifest.check("confirm") == [f"{manifest.MANIFEST} missing"]
    with pytest.raises(FileExistsError):
        manifest.write("validation")


@pytest.mark.parametrize("change", ["missing_part", "tmp_file", "changed_part", "empty_part", "new_store_part",
                                    "stitched_store_size", "source_store_size", "extra_source_file",
                                    "missing_stitched_index", "changed_source_index", "changed_links", "missing_links"])
def test_validation_check_reports_every_change(validation_inputs, change) -> None:
    store, derived = validation_inputs
    manifest.write("validation")
    part = derived / "opportunity" / "validation_seg" / "part-001.parquet"
    if change == "missing_part":
        (derived / "events" / "validation_seg" / "part-000.parquet").unlink()
    elif change == "tmp_file":
        (part.parent / "part-001.parquet.tmp").write_bytes(b"")
    elif change == "changed_part":
        _table(derived, "opportunity", 1, [21])
    elif change == "empty_part":
        pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}), part)
    elif change == "new_store_part":
        _tracks(store, 2, [(31, 185)])
    elif change == "stitched_store_size":
        (store / "validation_seg" / "maps" / "part-000.parquet").write_bytes(b"y" * 99)
    elif change == "source_store_size":
        (store / "validation" / "tracks" / "part-002.parquet").write_bytes(b"y" * 99)
    elif change == "extra_source_file":
        (store / "validation" / "maps" / "part-003.parquet").write_bytes(b"z")
    elif change == "missing_stitched_index":
        (store / "index" / "validation_seg.parquet").unlink()
    elif change == "changed_source_index":
        (store / "index" / "validation.parquet").write_bytes(b"another index")
    elif change == "changed_links":
        pq.write_table(pa.table({"uid": [1, 2], "anchor": [1, 1]}), derived / "links" / "validation.parquet")
    else:
        (derived / "links" / "validation.parquet").unlink()
    assert manifest.check("validation")


@pytest.mark.parametrize("change, problem", [
    ("store_part_without_derived_part", "derived/events/part-002.parquet missing"),
    ("empty_part", "derived/opportunity/part-000.parquet has no rows"),
    ("tmp_file", "derived/events/part-000.parquet.tmp temporary file"),
    ("missing_links", "derived/links/validation.parquet missing"),
    ("missing_stitched_index", "store/index/validation_seg.parquet missing"),
    ("missing_source_index", "store/index/validation.parquet missing"),
    ("stitched_store_without_parts", "store/validation_seg has no parts"),
    ("source_store_without_parts", "store/validation has no parts"),
    ("stale_index",
     "store/index/validation_seg.parquet does not list the uids of the parts of validation_seg at their rows"),
    ("missing_scenes_part", "derived/scenes/part-001.parquet missing"),
    ("scenes_of_other_pseudo_segments",
     "derived/scenes/part-001.parquet does not list the uids and steps of store part 001"),
    ("scenes_of_other_windows", "derived/scenes/part-000.parquet does not list the uids and steps of store part 000"),
    ("events_of_a_dropped_pseudo_segment", "derived/events/part-000.parquet holds uids that are not in store part 000"),
    ("opportunity_of_another_part", "derived/opportunity/part-001.parquet holds uids that are not in store part 001"),
])
def test_validation_write_refuses_incomplete_inputs(validation_inputs, change, problem) -> None:
    store, derived = validation_inputs
    if change == "store_part_without_derived_part":
        _tracks(store, 2, [(31, 185)])
    elif change == "empty_part":
        pq.write_table(pa.table({"uid": pa.array([], type=pa.int64())}),
                       derived / "opportunity" / "validation_seg" / "part-000.parquet")
    elif change == "tmp_file":
        (derived / "events" / "validation_seg" / "part-000.parquet.tmp").write_bytes(b"")
    elif change == "missing_links":
        (derived / "links" / "validation.parquet").unlink()
    elif change == "missing_stitched_index":           # s23 stopped after its parts, before write_index
        (store / "index" / "validation_seg.parquet").unlink()
    elif change == "missing_source_index":
        (store / "index" / "validation.parquet").unlink()
    elif change in ("stitched_store_without_parts", "source_store_without_parts"):
        split = "validation_seg" if change == "stitched_store_without_parts" else "validation"
        for f in (store / split / "tracks").glob("*"):
            f.unlink()
    elif change == "stale_index":                       # a part rewritten in another order, the index not rebuilt
        _index(store, {0: SEG[0][::-1], 1: SEG[1]})
    elif change == "missing_scenes_part":
        (derived / "scenes" / "validation_seg" / "part-001.parquet").unlink()
    elif change == "scenes_of_other_pseudo_segments":   # built from a store in which another group was kept
        _scenes(derived, 1, [(22, 185)])
    elif change == "scenes_of_other_windows":           # the same groups, re-stitched from fewer windows
        _scenes(derived, 0, [(11, 141), (12, 141)])
    elif change == "events_of_a_dropped_pseudo_segment":
        _table(derived, "events", 0, [11, 12, 13])
    else:
        _table(derived, "opportunity", 1, [21, 11])
    assert problem in manifest.incomplete("validation")
    with pytest.raises(RuntimeError, match="input problems"):
        manifest.write("validation")
    assert not manifest.MANIFEST_VALIDATION.exists()


@pytest.mark.parametrize("change, problem", [("missing_index", "store/index/training_20s.parquet missing"),
                                             ("no_parts", "store/training_20s has no parts")])
def test_write_refuses_a_store_without_index_or_parts(inputs, change, problem) -> None:
    store, _ = inputs
    if change == "missing_index":
        (store / "index" / "training_20s.parquet").unlink()
    else:
        for f in (store / "training_20s" / "tracks").glob("*"):
            f.unlink()
    assert manifest.incomplete() == [problem]          # the uids are checked for the validation sample only
    with pytest.raises(RuntimeError, match="input problems"):
        manifest.write()


# ---- s49: the validation inputs are pinned only when the code that will be tagged built them ---------------------

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _stitch_report(provenance: dict | None, parts: tuple[int, ...] = (0, 1)) -> None:
    """The report of s23 for the stitched `parts`, with `provenance` (none when None, as s23 wrote it before
    2026-12-17)."""
    report = {"parts": list(parts), "groups": {"windows": 6}}
    if provenance is not None:
        report["provenance"] = provenance
    path = paths.RESULTS / "validation" / "stitch_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))


@pytest.fixture
def built(validation_inputs, tmp_path, monkeypatch) -> Path:
    """A throw-away checkout (code in scripts/, womdcut/ and a top-level module, a plan outside the code) whose HEAD
    built the validation inputs: the report of s23 names it with unmodified code, its provenance holding nothing
    else."""
    repo = tmp_path / "repo"
    for rel in ("scripts/s23.py", "womdcut/stitch.py", "setup.py", "prereg/PLAN.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "the code of the build")
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    _stitch_report({"git_head": _git(repo, "rev-parse", "HEAD"), "changed": []})
    return repo


@pytest.mark.parametrize("more", [{}, {"sha256": {"womdcut/stitch.py": "0" * 64}, "software": {"numpy": "2"}}])
def test_s49_pins_validation_inputs_built_by_the_code_of_head(built, capsys, more) -> None:
    _stitch_report({"git_head": _git(built, "rev-parse", "HEAD"), "changed": [], **more})
    _git(built, "commit", "-q", "--allow-empty", "-m", "after the build, the code unchanged")
    (built / "prereg" / "PLAN.md").write_text("edited outside the code\n")
    assert s49.main(["--sample", "validation", "--write"]) == 0
    assert "wrote" in capsys.readouterr().out and manifest.check("validation") == []
    (paths.RESULTS / "validation" / "stitch_report.json").unlink()
    assert s49.main(["--sample", "validation"]) == 0           # the comparison needs no report


@pytest.mark.parametrize("change, problem", [
    ("no_report", "stitch_report.json missing"),
    ("no_provenance", "provenance changed: None"),
    ("built_from_modified_code", "provenance changed: ['womdcut/stitch.py']"),
    ("no_commit", "provenance git_head: None"),
    ("symbolic_commit", "provenance git_head: 'HEAD'"),
    ("unknown_commit", "differs from HEAD's"),
    ("code_changed_after_the_build", "differs from HEAD's"),
    ("modified_file", "modified files under scripts, womdcut"),
    ("untracked_file", "untracked files under scripts, womdcut"),
    ("part_of_another_run", "does not cover the parts [1] of validation_seg"),
])
def test_s49_refuses_validation_inputs_not_built_by_the_code_of_head(built, capsys, change, problem) -> None:
    head = _git(built, "rev-parse", "HEAD")
    if change == "no_report":
        (paths.RESULTS / "validation" / "stitch_report.json").unlink()
    elif change == "no_provenance":
        _stitch_report(None)
    elif change == "built_from_modified_code":
        _stitch_report({"git_head": head, "changed": ["womdcut/stitch.py"]})
    elif change == "no_commit":
        _stitch_report({"changed": []})
    elif change == "symbolic_commit":
        _stitch_report({"git_head": "HEAD", "changed": []})
    elif change == "unknown_commit":
        _stitch_report({"git_head": "0" * 40, "changed": []})
    elif change == "code_changed_after_the_build":
        (built / "womdcut" / "stitch.py").write_text("x = 2\n")
        _git(built, "commit", "-qam", "a change of the stitching rules")
    elif change == "modified_file":
        (built / "womdcut" / "stitch.py").write_text("x = 2\n")
    elif change == "untracked_file":
        (built / "womdcut" / "new.py").write_text("")
    else:                                               # part 1 left from an earlier run of s23
        _stitch_report({"git_head": head, "changed": []}, parts=(0,))
    for force in ([], ["--force"]):
        assert s49.main(["--sample", "validation", "--write", *force]) == 2
        assert problem in capsys.readouterr().out
    assert not manifest.MANIFEST_VALIDATION.exists()


def test_s49_reads_the_provenance_that_s23_writes(built, capsys) -> None:
    """The report's provenance as s23.provenance() writes it on the throw-away checkout: a build from modified code is
    refused even when the checkout is clean again; a build from the code of HEAD is pinned."""
    for name in s23.CODE:                               # the scripts whose sha256 s23 records
        (built / "scripts" / name).write_text(f"# {name}\n")
    _git(built, "add", ".")
    _git(built, "commit", "-qm", "the scripts that build the tables")
    rules = built / "womdcut" / "stitch.py"
    rules.write_text("x = 2\n")
    _stitch_report(s23.provenance(built))               # built from modified code
    rules.write_text("x = 1\n")
    assert s49.main(["--sample", "validation", "--write"]) == 2
    assert "provenance changed: ['womdcut/stitch.py']" in capsys.readouterr().out
    _stitch_report(s23.provenance(built))
    assert s49.main(["--sample", "validation", "--write"]) == 0 and manifest.check("validation") == []


def test_s49_pins_the_confirmation_inputs_without_a_stitch_report(inputs, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    assert s49.main(["--write"]) == 0 and manifest.check() == []
