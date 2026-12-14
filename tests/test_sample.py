"""womdcut.sample: the development subset by default; the confirmation part only from frozen code and inputs."""
from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from womdcut import manifest, paths, sample


def _clear() -> None:
    sample.check_frozen.cache_clear()
    sample.deviation.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_guard():
    _clear()
    yield
    _clear()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


def _repo(tmp: Path, with_manifest: bool = True) -> Path:
    """A throw-away git repository with the frozen paths, tagged prereg-v1-test."""
    files = {"scripts/a.py": "x = 1\n", "womdcut/b.py": "y = 2\n", "womdcut/sample.py": "# guard\n",
             "womdcut/manifest.py": "# inputs\n", "prereg/DEVIATIONS.md": "# Deviations\n\n## 12\nA documented change.\n"}
    if with_manifest:
        files["prereg/data_manifest.json"] = "{}\n"
    for rel, text in files.items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_text(text)
    _git(tmp, "init", "-q")
    _git(tmp, "add", ".")
    _git(tmp, "commit", "-qm", "frozen")
    _git(tmp, "tag", "prereg-v1-test")
    if not with_manifest:
        (tmp / "prereg" / "data_manifest.json").write_text("{}\n")     # written after the tag, untracked
    return tmp


def _run_as(monkeypatch, script: Path, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(sample, "TAG", "prereg-v1-test")
    monkeypatch.setattr(manifest, "check", lambda: [])
    _run_as(monkeypatch, repo / "scripts" / "a.py")
    monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    return repo


def test_default_is_the_development_subset(monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    assert sample.name() == "dev"
    assert sample.keep(np.array([True, False])).tolist() == [True, False]
    assert sample.describe().startswith("exploratory")


def test_confirmation_part_needs_the_freeze_tag(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "confirm")
    monkeypatch.setattr(sample, "TAG", "no-such-tag-for-tests")
    with pytest.raises(sample.NotFrozen):
        sample.name()
    with pytest.raises(sample.NotFrozen):
        sample.keep(np.array([True]))


def test_unknown_sample_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "all")
    with pytest.raises(ValueError):
        sample.name()


def test_guard_passes_frozen_code_and_inputs(frozen) -> None:
    sample.check_frozen()


@pytest.mark.parametrize("change, match", [
    ("edit", "differ from"),
    ("untracked", "differ from"),
    ("top_level_module", "differ from"),
    ("manifest_file", "cannot change"),
    ("inputs", "input problems"),
    ("foreign_script", "not a script of"),
    ("python_c", "not a script file"),
    ("not_main", "not the main program"),
    ("interactive", "interactive"),
    ("tagged_file_outside_scripts", "not a script of"),
    ("arguments", "arguments"),
    ("needless_deviation", "unset it"),
])
def test_guard_refuses(frozen, monkeypatch, change, match) -> None:
    if change == "edit":
        (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    elif change == "untracked":
        (frozen / "womdcut" / "c.py").write_text("z = 0\n")
    elif change == "top_level_module":
        (frozen / "json.py").write_text("")                   # would shadow the standard library
    elif change == "manifest_file":
        (frozen / "prereg" / "data_manifest.json").write_text('{"derived": {}}\n')
    elif change == "inputs":
        monkeypatch.setattr(manifest, "check", lambda: ["derived/events/part-000.parquet"])
    elif change == "foreign_script":
        _run_as(monkeypatch, Path("/elsewhere/scripts/a.py"))
    elif change == "python_c":
        monkeypatch.setattr(sys, "argv", ["-c"])
    elif change == "not_main":
        monkeypatch.setattr(sys.modules["__main__"], "__file__", str(frozen / "scripts" / "other.py"), raising=False)
    elif change == "interactive":
        monkeypatch.setattr(builtins, "__IPYTHON__", True, raising=False)
    elif change == "tagged_file_outside_scripts":
        _run_as(monkeypatch, frozen / "womdcut" / "b.py")
    elif change == "arguments":
        _run_as(monkeypatch, frozen / "scripts" / "a.py", "--boot", "200")
    else:
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "12")      # documented, but nothing differs from the tag
    with pytest.raises(sample.NotFrozen, match=match):
        sample.check_frozen()


def test_guard_refuses_a_tag_without_the_manifest(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, with_manifest=False)
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(sample, "TAG", "prereg-v1-test")
    monkeypatch.setattr(manifest, "check", lambda: [])
    _run_as(monkeypatch, repo / "scripts" / "a.py")
    monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    with pytest.raises(sample.NotFrozen, match="does not contain"):
        sample.check_frozen()


def test_a_script_added_after_the_tag_is_refused_even_under_a_deviation(frozen, monkeypatch) -> None:
    new = frozen / "scripts" / "new.py"
    new.write_text("")
    _git(frozen, "add", "scripts/new.py")
    _git(frozen, "commit", "-qm", "after the freeze")
    _run_as(monkeypatch, new)
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "12")
    with pytest.raises(sample.NotFrozen, match="is not in"):
        sample.check_frozen()


def test_a_deviation_never_excuses_the_guard_or_the_inputs(frozen, monkeypatch) -> None:
    (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "1")          # "## 12" must not match "1"
    with pytest.raises(sample.NotFrozen, match="no heading"):
        sample.check_frozen()
    _clear()
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "12")
    sample.check_frozen()                                      # a documented code change passes
    for target, text in (("womdcut/manifest.py", "# changed\n"), ("womdcut/sample.py", "# changed\n"),
                         ("prereg/data_manifest.json", '{"derived": {"x": 1}}\n')):
        old = (frozen / target).read_text()
        (frozen / target).write_text(text)
        _clear()
        with pytest.raises(sample.NotFrozen, match="cannot change"):
            sample.check_frozen()
        (frozen / target).write_text(old)
    monkeypatch.setattr(manifest, "check", lambda: ["store/index/training_20s.parquet"])
    _clear()
    with pytest.raises(sample.NotFrozen, match="input problems"):
        sample.check_frozen()


def test_confirmation_results_are_written_once(frozen, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "confirm")
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    out = sample.output_file("confirmatory.json")
    assert out == tmp_path / "results" / "confirm" / "confirmatory.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        sample.output_file("confirmatory.json")
    (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", "12")
    _clear()
    assert sample.output_file("confirmatory.json").name == "confirmatory.12.json"


def test_development_results_may_be_rewritten(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    sample.output_file("x.json").write_text("{}")
    assert sample.output_file("x.json").exists()
