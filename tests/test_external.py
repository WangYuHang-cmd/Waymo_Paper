"""womdcut.external: development by default; a final run only from the frozen code, script and inputs, written once; and
scripts/s64_external_manifest.py, which pins the inputs."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from womdcut import external, paths, sample

TAG = "prereg-v1-external-test"
MANIFEST = external.MANIFEST_REL


def _load_s64():
    path = Path(external.__file__).resolve().parents[1] / "scripts" / "s64_external_manifest.py"
    spec = importlib.util.spec_from_file_location("s64_external_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clear() -> None:
    external.check_frozen.cache_clear()
    external.deviation.cache_clear()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True,
                   capture_output=True)


def _run_as(monkeypatch, script: Path, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)
    monkeypatch.setattr(sample, "_program", lambda: str(script))


@pytest.fixture
def world(tmp_path, monkeypatch) -> Path:
    """A throw-away checkout with inputs on the data disk and in the repository, frozen by TAG, whose scripts/a.py runs."""
    repo, data = tmp_path / "repo", tmp_path / "data"
    files = {repo / "scripts/a.py": "x = 1\n", repo / "womdcut/b.py": "y = 2\n", repo / "womdcut/external.py": "# guard\n",
             repo / "womdcut/sample.py": "# guard\n", repo / "womdcut/manifest.py": "# hashes\n", repo / "results/old.json": "{}\n",
             repo / "prereg/DEVIATIONS.md": "# Deviations\n\n## D1\nOf WOMD.\n\n## X12\nA documented change.\n",
             data / "tables/one.parquet": "rows", data / "parts/p-0.parquet": "a", data / "parts/p-1.parquet": "b"}
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(paths, "CODE", repo)
    monkeypatch.setattr(paths, "DATA", data)
    monkeypatch.setattr(paths, "RESULTS", repo / "results")
    monkeypatch.setattr(external, "TAG", TAG)
    monkeypatch.setattr(external, "INPUTS", (("data", "tables/one.parquet"), ("data", "parts/*.parquet"), ("repo", "results/old.json")))
    _clear()
    external.write_manifest()
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "frozen")
    _git(repo, "tag", TAG)
    _run_as(monkeypatch, repo / "scripts" / "a.py")
    monkeypatch.setenv("WOMD_EXTERNAL", "final")
    monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    yield repo
    _clear()


def test_the_default_is_the_development_run(world, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_EXTERNAL")
    monkeypatch.setattr(external, "TAG", "no-such-tag")
    assert external.name() == "dev" and external.describe().startswith("exploratory")
    out = external.output_file("x.json")
    assert out == world / "results" / "external" / "dev" / "x.json"
    out.write_text("{}")
    assert external.output_file("x.json") == out                                # may be rewritten
    prov = external.stamp({"a": 1})["provenance"]
    assert prov["external"] == "dev" and prov["tag"] is None and prov["deviation"] is None


def test_an_unknown_mode_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_EXTERNAL", "confirm")
    with pytest.raises(ValueError, match="WOMD_EXTERNAL"):
        external.name()


def test_the_frozen_run_passes_and_records_its_tag_and_manifest(world) -> None:
    assert external.name() == "final"
    prov = external.provenance()
    assert prov["tag"] == TAG and prov["deviation"] is None and prov["code_modified_since_commit"] is False
    assert prov["manifest_sha256"] == hashlib.sha256((world / MANIFEST).read_bytes()).hexdigest()
    assert prov["software_changed_since_freeze"] == []


def test_the_provenance_names_the_commit_of_the_tag_and_what_the_script_adds(world) -> None:
    tagged = sample._git("rev-parse", "HEAD").stdout.strip()
    (world / "README.md").write_text("later\n")
    _git(world, "add", "README.md")
    _git(world, "commit", "-qm", "not part of the code")
    prov = external.stamp({"a": 1}, tables={"x": "abc"})["provenance"]
    assert prov["tag_commit"] == tagged != prov["commit"] and prov["tables"] == {"x": "abc"}


@pytest.mark.parametrize("mode", ["dev", "final"])
def test_the_code_of_one_checkout_does_not_work_with_the_files_of_another(world, monkeypatch, tmp_path, mode) -> None:
    monkeypatch.setenv("WOMD_EXTERNAL", mode)
    monkeypatch.setattr(paths, "CODE", tmp_path / "another")
    with pytest.raises(sample.NotFrozen, match="WOMD_CODE names"):
        external.name()


def test_a_worktree_of_its_own_at_the_tag_is_not_stopped_by_work_in_another_checkout(world, monkeypatch, tmp_path) -> None:
    """A final run takes several starts; between two of them somebody adds a comment in the shared checkout."""
    own = tmp_path / "own"
    _git(world, "worktree", "add", "-q", "--detach", str(own), TAG)
    assert external.name() == "final"
    (world / "womdcut" / "b.py").write_text("y = 2\n# a comment\n")
    _clear()
    with pytest.raises(sample.NotFrozen, match="differ from"):
        external.name()
    for module, name, value in ((sample, "REPO", own), (paths, "CODE", own), (paths, "RESULTS", own / "results")):
        monkeypatch.setattr(module, name, value)
    _run_as(monkeypatch, own / "scripts" / "a.py")
    _clear()
    assert external.name() == "final" and external.output_file("x.json") == own / "results" / "external" / "x.json"


def test_a_final_result_is_written_once(world, monkeypatch) -> None:
    out = external.output_file("bench.json")
    assert out == world / "results" / "external" / "bench.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError, match="written once"):
        external.output_file("bench.json")
    (world / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "X12")
    _clear()
    assert external.output_file("bench.json").name == "bench.X12.json"
    assert external.provenance()["deviation"] == "X12"


@pytest.mark.parametrize(("change", "match"), [
    ("wrong_tag", "needs the frozen plan"),
    ("tag_without_manifest", "does not contain"),
    ("edit", "differ from"),
    ("untracked", "differ from"),
    ("top_level_module", "differ from"),
    ("guard", "cannot change"),
    ("manifest", "cannot change"),
    ("arguments", "arguments"),
    ("new_script", "is not in"),
    ("script_outside_scripts", "not a script of"),
    ("wrapper", "was started from"),
    ("changed_input_same_size", "one.parquet changed"),
    ("missing_input", "one.parquet missing"),
    ("additional_part", "p-2.parquet not in the manifest"),
    ("removed_part", "p-1.parquet in the manifest but not"),
    ("needless_deviation", "unset it"),
    ("deviation_of_womd", "not a deviation of the external"),
    ("undocumented_deviation", "no heading"),
])
def test_the_guard_refuses(world, monkeypatch, change, match) -> None:
    data = paths.DATA
    if change == "wrong_tag":
        monkeypatch.setattr(external, "TAG", "prereg-v1-external-other")
    elif change == "tag_without_manifest":
        _git(world, "rm", "-q", "--cached", MANIFEST)
        _git(world, "commit", "-qm", "no manifest")
        _git(world, "tag", "-f", TAG)
    elif change == "edit":
        (world / "womdcut" / "b.py").write_text("y = 3\n")
    elif change == "untracked":
        (world / "scripts" / "c.py").write_text("")
    elif change == "top_level_module":
        (world / "json.py").write_text("")
    elif change == "guard":
        (world / "womdcut" / "external.py").write_text("# weaker\n")
    elif change == "manifest":
        (world / MANIFEST).write_text('{"inputs": {}}\n')
    elif change == "arguments":
        _run_as(monkeypatch, world / "scripts" / "a.py", "--windows", "10")
    elif change == "new_script":
        (world / "scripts" / "new.py").write_text("")
        _git(world, "add", "scripts/new.py")
        _git(world, "commit", "-qm", "after the freeze")
        _run_as(monkeypatch, world / "scripts" / "new.py")
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "X12")
    elif change == "script_outside_scripts":
        _run_as(monkeypatch, world / "womdcut" / "b.py")
    elif change == "wrapper":
        monkeypatch.setattr(sample, "_program", lambda: "<string>")
    elif change == "changed_input_same_size":
        (data / "tables" / "one.parquet").write_text("ROWS")
    elif change == "missing_input":
        (data / "tables" / "one.parquet").unlink()
    elif change == "additional_part":
        (data / "parts" / "p-2.parquet").write_text("c")
    elif change == "removed_part":
        (data / "parts" / "p-1.parquet").unlink()
    elif change == "needless_deviation":
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "X12")
    else:
        (world / "womdcut" / "b.py").write_text("y = 3\n")
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", {"deviation_of_womd": "D1", "undocumented_deviation": "X1"}[change])
    with pytest.raises(sample.NotFrozen, match=match):
        external.name()
    with pytest.raises(sample.NotFrozen):
        external.output_file("bench.json")


def test_a_deviation_excuses_neither_the_guard_nor_the_inputs(world, monkeypatch) -> None:
    (world / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "X12")
    external.check_frozen()                                                      # the documented code change alone passes
    for rel in external.GUARD:
        old = (world / rel).read_text()
        (world / rel).write_text(old + "\n")
        _clear()
        with pytest.raises(sample.NotFrozen, match="cannot change"):
            external.check_frozen()
        (world / rel).write_text(old)
    (paths.DATA / "tables" / "one.parquet").write_text("ROWS")
    _clear()
    with pytest.raises(sample.NotFrozen, match="input problems"):
        external.check_frozen()


def test_require_names_files_that_are_not_pinned(world, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_EXTERNAL")
    external.require([paths.DATA / "parts" / "p-1.parquet", world / "results" / "old.json"])
    with pytest.raises(sample.NotFrozen, match="new.json"):
        external.require([world / "results" / "old.json", world / "results" / "new.json"])


def test_the_real_list_names_the_tables_of_every_site() -> None:
    names = [pattern for _, pattern in external.INPUTS]
    assert len(names) == len(set(names))
    for site in ("7zjf-a4zf", "tpsq-zrwa", "6a6e-vfvi", "9uas-hf8b", "97n2-kuqi"):
        assert f"external/tgsim/parquet/{site}.parquet" in names and f"external/tgsim/parquet/{site}_road.parquet" in names
    assert {"results/external/womd_repeatability.json", "results/confirm/confirmatory.json"} <= set(names)


def test_s64_writes_once_and_reports_differences(world, capsys) -> None:
    s64 = _load_s64()
    assert s64.main([]) == 0
    with pytest.raises(FileExistsError):
        s64.main(["--write"])
    then = json.loads((world / MANIFEST).read_text())
    assert set(then["inputs"]) == {"data:tables/one.parquet", "data:parts/p-0.parquet", "data:parts/p-1.parquet", "repo:results/old.json"}
    assert then["inputs"]["data:tables/one.parquet"] == {"size": 4, "sha256": hashlib.sha256(b"rows").hexdigest()}
    (paths.DATA / "tables" / "one.parquet").write_text("other")
    assert s64.main([]) == 1 and "one.parquet changed" in capsys.readouterr().out
    assert s64.main(["--write", "--force"]) == 0 and s64.main([]) == 0
    (paths.DATA / "tables" / "one.parquet").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        s64.main(["--write", "--force"])
