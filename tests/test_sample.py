"""womdcut.sample: the development subset by default; the confirmation part and the validation split only from frozen
code and inputs, each against its own tag, manifest and deviations."""
from __future__ import annotations

import builtins
import hashlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from womdcut import manifest, paths, sample

TAGS = {"confirm": "prereg-v1-test", "validation": "prereg-v1-validation-test"}
MANIFESTS = {"confirm": "prereg/data_manifest.json", "validation": "prereg/data_manifest_validation.json"}
DEVIATIONS = {"confirm": "D12", "validation": "V12"}      # a documented deviation of each sample in the test log
OTHER = {"confirm": "validation", "validation": "confirm"}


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


def _repo(tmp: Path, untagged: tuple[str, ...] = (), tags: tuple[str, ...] = tuple(TAGS.values())) -> Path:
    """A throw-away git repository with the frozen paths, tagged with `tags` (both test tags); the files of `untagged`
    are written only after the tags (untracked)."""
    files = {"scripts/a.py": "x = 1\n", "womdcut/b.py": "y = 2\n", "womdcut/sample.py": "# guard\n",
             "womdcut/manifest.py": "# inputs\n", MANIFESTS["confirm"]: "{}\n", MANIFESTS["validation"]: '{"v": 1}\n',
             "prereg/DEVIATIONS.md": "# Deviations\n\n## D12\nA documented change.\n\n## V12\nA documented change of "
                                     "the validation run.\n"}
    for rel, text in files.items():
        if rel not in untagged:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).write_text(text)
    _git(tmp, "init", "-q")
    _git(tmp, "add", ".")
    _git(tmp, "commit", "-qm", "frozen")
    for tag in tags:
        _git(tmp, "tag", tag)
    for rel in untagged:
        (tmp / rel).write_text(files[rel])
    return tmp


def _run_as(monkeypatch, script: Path, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)
    monkeypatch.setattr(sample, "_program", lambda: str(script))


def _point_at(monkeypatch, repo: Path, s: str) -> None:
    """Make `repo` the checkout of sample `s`, run as its frozen script scripts/a.py, with inputs that match the
    manifest of `s` (and only of `s`)."""
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(sample, "TAG", TAGS["confirm"])
    monkeypatch.setattr(sample, "TAG_VALIDATION", TAGS["validation"])
    monkeypatch.setattr(manifest, "check", lambda m: [] if m == s else [f"checked against the manifest of {m}"])
    _run_as(monkeypatch, repo / "scripts" / "a.py")
    monkeypatch.setenv("WOMD_SAMPLE", s)
    monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)


@pytest.fixture(params=sample.FROZEN)
def s(request) -> str:
    return request.param


@pytest.fixture
def frozen(s, tmp_path, monkeypatch) -> Path:
    repo = _repo(tmp_path)
    _point_at(monkeypatch, repo, s)
    return repo


def test_default_is_the_development_subset(monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    assert sample.name() == "dev"
    assert sample.keep(np.array([True, False])).tolist() == [True, False]
    assert sample.describe().startswith("exploratory")
    prov = sample.provenance()
    assert prov["deviation"] is None and prov["tag"] is None and prov["sample_manifest_sha256"] is None


@pytest.mark.parametrize("name, split, kept, note", [
    ("dev", "training_20s", [True, False], "exploratory, development subset"),
    ("confirm", "training_20s", [False, True], "confirmatory, frozen plan prereg-v1"),
    ("validation", "validation_seg", [True, True],
     "secondary replication on the validation split, frozen plan prereg-v1-validation"),
])
def test_split_rows_and_description_of_each_sample(monkeypatch, name, split, kept, note) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", name)
    monkeypatch.setattr(sample, "check_frozen", lambda s: None)     # the guard is tested below
    assert sample.split() == split
    assert sample.keep(np.array([True, False])).tolist() == kept
    assert sample.describe() == note


def test_a_frozen_sample_needs_its_own_freeze_tag(tmp_path, monkeypatch, s) -> None:
    repo = _repo(tmp_path, tags=(TAGS[OTHER[s]],))
    _point_at(monkeypatch, repo, s)
    with pytest.raises(sample.NotFrozen, match=f"after the analysis plan is frozen \\(git tag {TAGS[s]}\\)"):
        sample.name()
    with pytest.raises(sample.NotFrozen):
        sample.keep(np.array([True]))


def test_unknown_sample_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("WOMD_SAMPLE", "all")
    with pytest.raises(ValueError):
        sample.name()


def test_guard_passes_frozen_code_and_inputs(frozen, s) -> None:
    sample.check_frozen(s)
    assert sample.name() == s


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
    ("inspect", "interactive"),
    ("wrapper", "was started from"),
    ("tagged_file_outside_scripts", "not a script of"),
    ("arguments", "arguments"),
    ("needless_deviation", "unset it"),
])
def test_guard_refuses(frozen, s, monkeypatch, change, match) -> None:
    if change == "edit":
        (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    elif change == "untracked":
        (frozen / "womdcut" / "c.py").write_text("z = 0\n")
    elif change == "top_level_module":
        (frozen / "json.py").write_text("")                   # would shadow the standard library
    elif change == "manifest_file":
        (frozen / MANIFESTS[s]).write_text('{"derived": {}}\n')
    elif change == "inputs":
        monkeypatch.setattr(manifest, "check", lambda m: ["derived/events/part-000.parquet"])
    elif change == "foreign_script":
        _run_as(monkeypatch, Path("/elsewhere/scripts/a.py"))
    elif change == "python_c":
        monkeypatch.setattr(sys, "argv", ["-c"])
    elif change == "not_main":
        monkeypatch.setattr(sys.modules["__main__"], "__file__", str(frozen / "scripts" / "other.py"), raising=False)
    elif change == "interactive":
        monkeypatch.setattr(builtins, "__IPYTHON__", True, raising=False)
    elif change == "inspect":                                 # PYTHONINSPECT=1: a prompt after the script
        real = {k: getattr(sys.flags, k) for k in dir(sys.flags) if not k.startswith("_") and not callable(getattr(sys.flags, k))}
        monkeypatch.setattr(sys, "flags", types.SimpleNamespace(**{**real, "interactive": 0, "inspect": 1}))
    elif change == "wrapper":                                 # python -c / -m / a wrapper running it with runpy
        monkeypatch.setattr(sample, "_program", lambda: "<string>")
    elif change == "tagged_file_outside_scripts":
        _run_as(monkeypatch, frozen / "womdcut" / "b.py")
    elif change == "arguments":
        _run_as(monkeypatch, frozen / "scripts" / "a.py", "--boot", "200")
    else:
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[s])     # documented, but nothing differs from the tag
    with pytest.raises(sample.NotFrozen, match=match):
        sample.check_frozen(s)


def test_guard_refuses_a_tag_without_the_manifest_of_the_sample(tmp_path, monkeypatch, s) -> None:
    repo = _repo(tmp_path, untagged=(MANIFESTS[s],))
    _point_at(monkeypatch, repo, s)
    with pytest.raises(sample.NotFrozen, match="does not contain"):
        sample.check_frozen(s)


def test_guard_does_not_need_the_manifest_of_the_other_sample(tmp_path, monkeypatch, s) -> None:
    repo = _repo(tmp_path, untagged=(MANIFESTS[OTHER[s]],))     # prereg-v1 holds no validation manifest
    _point_at(monkeypatch, repo, s)
    sample.check_frozen(s)


def test_each_sample_runs_the_scripts_of_its_own_tag(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, tags=(TAGS["confirm"],))
    new = repo / "scripts" / "new.py"                         # written after prereg-v1, frozen by the validation tag
    new.write_text("")
    _git(repo, "add", "scripts/new.py")
    _git(repo, "commit", "-qm", "the validation run")
    _git(repo, "tag", TAGS["validation"])
    _point_at(monkeypatch, repo, "validation")
    _run_as(monkeypatch, new)
    sample.check_frozen("validation")
    _point_at(monkeypatch, repo, "confirm")
    _run_as(monkeypatch, new)
    with pytest.raises(sample.NotFrozen, match=f"is not in {TAGS['confirm']}"):
        sample.check_frozen("confirm")


def test_a_script_added_after_the_tag_is_refused_even_under_a_deviation(frozen, s, monkeypatch) -> None:
    new = frozen / "scripts" / "new.py"
    new.write_text("")
    _git(frozen, "add", "scripts/new.py")
    _git(frozen, "commit", "-qm", "after the freeze")
    _run_as(monkeypatch, new)
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[s])
    with pytest.raises(sample.NotFrozen, match="is not in"):
        sample.check_frozen(s)


def test_a_deviation_never_excuses_the_guard_or_the_inputs(frozen, s, monkeypatch) -> None:
    (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[s][:-1])     # "## D12" must not match "D1"
    with pytest.raises(sample.NotFrozen, match="no heading"):
        sample.check_frozen(s)
    _clear()
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[s])
    sample.check_frozen(s)                                     # a documented code change passes
    for target in {"confirm": sample.GUARD, "validation": sample.GUARD_VALIDATION}[s]:
        old = (frozen / target).read_text()
        (frozen / target).write_text('{"changed": 1}\n')
        _clear()
        with pytest.raises(sample.NotFrozen, match="cannot change"):
            sample.check_frozen(s)
        (frozen / target).write_text(old)
    monkeypatch.setattr(manifest, "check", lambda m: ["store/index/training_20s.parquet"])
    _clear()
    with pytest.raises(sample.NotFrozen, match="input problems"):
        sample.check_frozen(s)


def _the_deviation_of_the_other_sample_is_refused(repo: Path, s: str, monkeypatch, code_changed: bool) -> None:
    if code_changed:
        (repo / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[OTHER[s]])     # documented, but for the other sample
    with pytest.raises(sample.NotFrozen, match=f"not a deviation of the {s} sample"):
        sample.check_frozen(s)


@pytest.mark.parametrize("s", ["validation"])
@pytest.mark.parametrize("code_changed", [True, False])
def test_a_deviation_of_the_confirmation_part_is_refused_in_a_validation_run(frozen, s, monkeypatch,
                                                                             code_changed) -> None:
    _the_deviation_of_the_other_sample_is_refused(frozen, s, monkeypatch, code_changed)


@pytest.mark.parametrize("s", ["confirm"])
@pytest.mark.parametrize("code_changed", [True, False])
def test_the_confirm_path_of_this_module_never_taken_by_a_real_confirm_run_refuses_a_validation_deviation(
        frozen, s, monkeypatch, code_changed) -> None:
    """A real confirm run passes the guard only with guard files equal to prereg-v1, so it runs the frozen
    womdcut/sample.py, which accepts any heading of prereg/DEVIATIONS.md (module docstring of womdcut.sample)."""
    _the_deviation_of_the_other_sample_is_refused(frozen, s, monkeypatch, code_changed)


def test_results_of_a_frozen_sample_are_written_once(frozen, s, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    out = sample.output_file("confirmatory.json")
    assert out == tmp_path / "results" / s / "confirmatory.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        sample.output_file("confirmatory.json")
    (frozen / "womdcut" / "b.py").write_text("y = 3\n")
    monkeypatch.setenv("WOMD_ALLOW_DEVIATION", DEVIATIONS[s])
    _clear()
    assert sample.output_file("confirmatory.json").name == f"confirmatory.{DEVIATIONS[s]}.json"


def test_provenance_records_the_tag_and_the_manifest_of_the_sample(frozen, s) -> None:
    prov = sample.provenance()
    assert prov["sample"] == s and prov["tag"] == TAGS[s] and prov["deviation"] is None
    assert prov["sample_manifest_sha256"] == hashlib.sha256((frozen / MANIFESTS[s]).read_bytes()).hexdigest()
    assert prov["manifest_sha256"] == hashlib.sha256((frozen / MANIFESTS["confirm"]).read_bytes()).hexdigest()
    assert {"commit", "code_modified_since_commit", "argv", "software", "software_changed_since_freeze"} <= set(prov)


def test_development_results_may_be_rewritten(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    sample.output_file("x.json").write_text("{}")
    assert sample.output_file("x.json").exists()


def test_program_is_the_file_the_interpreter_was_started_with(tmp_path) -> None:
    """The outermost frame names the program: the script itself, never a wrapper that runs it with runpy."""
    root = Path(sample.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}
    script = tmp_path / "s.py"
    script.write_text("from womdcut import sample\nprint(sample._program())\n")
    wrapper = tmp_path / "w.py"
    wrapper.write_text(f"import runpy\nrunpy.run_path({str(script)!r}, run_name='__main__')\n")

    def run(*args: str) -> str:
        return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, check=True).stdout.strip()

    assert Path(run(str(script))).resolve() == script.resolve()
    assert Path(run(str(wrapper))).resolve() == wrapper.resolve()
    assert run("-c", f"import runpy; runpy.run_path({str(script)!r}, run_name='__main__')") == "<string>"
