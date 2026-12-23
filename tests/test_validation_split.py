"""The validation sample (plan section 9): the analysis scripts read the stitched split validation_seg, rows of another
split are refused, and s51 applies the replication criterion to the results of s50, as a validation run (the guard
switched off, its refusals simulated): the confirmation result of the tag, the validation result in the file s50
writes (confirmatory.json, or confirmatory.<id>.json under a deviation)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from womdcut import events, manifest, paths, sample, store
from womdcut.scenario import make_uid

_scripts = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _scripts / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s48 = _load("s48", "s48_dev_headway_recovery.py")
s44, s43 = s48.s44, s48.s43
s45 = _load("s45", "s45_dev_cutin_hazard.py")
s51 = _load("s51", "s51_validation_criterion.py")

SEG = [make_uid("validation_seg", 7, 12), make_uid("validation_seg", 7, 40), make_uid("validation_seg", 91, 3)]
FOREIGN = {"source window": make_uid("validation", 7, 12), "training_20s": make_uid("training_20s", 7, 12),
           "unknown split code": 200 << 24}


@pytest.fixture
def validation(monkeypatch):
    """WOMD_SAMPLE=validation with the guard switched off (tested in test_sample.py)."""
    monkeypatch.setenv("WOMD_SAMPLE", "validation")
    monkeypatch.setattr(sample, "check_frozen", lambda s: None)


@pytest.fixture
def derived(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(events, "default_root", lambda: tmp_path)
    return tmp_path


def _write(d: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, index=False)


def _events(uids: list[int]) -> pd.DataFrame:
    """Lane changes that pass every filter of s43.load, one per uid."""
    n = len(uids)
    return pd.DataFrame({
        "uid": np.array(uids, dtype=np.int64), "dev": False, "valid": True, "junction": False, "is_sdc": False,
        "lag_is_sdc": False, "lag_track": 1, "lag_id": 5, "lag_id_on": 5, "t_on": 2.0, "t_x": 4.0,
        "t_on_censored": False, "lag_gap_path_on": 12.0, "lag_gap_path_x": 10.0, "lag_v_rear_on": 9.0,
        "lag_v_rear_x": 8.5, "lag_closing_on": 0.5, "peak_v_lat": 0.6, "side": "left", "lane_type_to": 2,
        "cutter_in_ooi": False, "lag_in_ooi": False, "cutter_v_on": 9.5, "object_id": np.arange(n, dtype=np.int64) + 100,
        "sdc_dist_lag_x": 20.0})


def _opportunity(uids: list[int], dev: list[bool]) -> pd.DataFrame:
    """Opportunity rows (the lean columns of s45) of human cutters with the follower fully behind, one per uid."""
    n = len(uids)
    return pd.DataFrame({
        "uid": np.array(uids, dtype=np.int64), "dev": dev, "t": 1.0, "cutter_id": np.arange(n, dtype=np.int64),
        "side": "left", "follower_id": 50, "lane_b": 3, "cutter_is_sdc": False, "follower_is_sdc": False,
        "lag_gap": 8.0, "lag_dist": 12.0, "v_c": 10.0, "v_f": 11.0, "y_on": False, "ev_lag_is_f": False, "weight": 1.0,
        "sdc_dist": 20.0, "cutter_in_ooi": False, "follower_in_ooi": False})


def test_s43_reads_the_events_of_validation_seg(validation, derived) -> None:
    _write(_events(SEG), derived / "events" / "validation_seg" / "part-000.parquet")
    _write(_events([FOREIGN["training_20s"]]), derived / "events" / "training_20s" / "part-000.parquet")
    assert sorted(s43.load()["uid"]) == sorted(SEG)
    _write(_events([FOREIGN["source window"]]), derived / "events" / "validation_seg" / "part-001.parquet")
    with pytest.raises(ValueError, match="not of 'validation_seg'"):
        s43.load()


def test_s45_reads_every_row_of_the_full_opportunity_table_of_validation_seg(validation, derived) -> None:
    table = derived / "opportunity" / "validation_seg" / "part-000.parquet"
    _write(_opportunity(SEG, [False, True, False]), table)          # no development filter: the dev flag is ignored
    _write(_opportunity(SEG, [True, True, True]), derived / "opportunity_dev" / "validation_seg" / "part-000.parquet")
    _write(_opportunity([FOREIGN["training_20s"]], [False]), derived / "opportunity" / "training_20s" / "part-000.parquet")
    assert s45._paths() == ([str(table)], None)
    d = s45.load(lean=True)
    assert sorted(d["uid"]) == sorted(SEG)
    assert [len(x) for x in s45.parts(lean=True)] == [len(SEG)]
    _write(_opportunity([FOREIGN["source window"]], [False]), table.with_name("part-001.parquet"))
    with pytest.raises(ValueError, match="not of 'validation_seg'"):
        s45.load(lean=True)


class _IndexRead(Exception):
    pass


def _stop_at_index(split: str, *args, **kwargs):
    raise _IndexRead(split)


@pytest.mark.parametrize("script", ["s44", "s48"])
def test_s44_and_s48_load_scenarios_through_the_index_of_validation_seg(validation, monkeypatch, script) -> None:
    measure = {"s44": s44.measure, "s48": s48.measure}[script]
    monkeypatch.setattr(store, "read_index", _stop_at_index)
    with pytest.raises(_IndexRead, match="^validation_seg$"):
        measure(_events(SEG))
    with pytest.raises(ValueError, match="not of 'validation_seg'"):    # refused before any scenario is read
        measure(_events([SEG[0], FOREIGN["source window"]]))


@pytest.mark.parametrize("foreign", sorted(FOREIGN))
def test_check_split_refuses_foreign_uids(validation, foreign) -> None:
    sample.check_split(np.array(SEG, dtype=np.uint32))
    sample.check_split([])
    with pytest.raises(ValueError):
        sample.check_split([*SEG, FOREIGN[foreign]])


def test_check_split_of_the_development_subset_refuses_validation_seg(monkeypatch) -> None:
    monkeypatch.delenv("WOMD_SAMPLE", raising=False)
    sample.check_split([FOREIGN["training_20s"]])
    with pytest.raises(ValueError, match="not of 'training_20s'"):
        sample.check_split([SEG[0]])


# ---- s51: the criterion of plan section 9 on synthetic s50 results ----------------------------------------------

TAG = "prereg-v1-validation-test"


def _entry(estimate: float, se: float, log: bool = False) -> dict:
    """A hypothesis entry as s50.decide writes it (value and ci95 on the odds-ratio scale when `log`)."""
    ci = [estimate - 1.96 * se, estimate + 1.96 * se]
    value = math.exp(estimate) if log else estimate
    ci = [math.exp(v) for v in ci] if log else ci
    return {"estimate": estimate, "se": se, "n_sdc": 40, "n_hdv": 400, "what": "synthetic", "value": round(value, 4),
            "ci95": [round(v, 4) for v in ci], "decision": "difference"}


def _result(sample_name: str, entries: dict, deviation: str | None = None) -> dict:
    prov = {"sample": sample_name, "deviation": deviation, "commit": "0" * 40}
    return {"provenance": {"at_start": prov, "at_end": prov}, "hypotheses": entries,
            "post_hoc": {"overlap_D2": {"note": "post hoc", "cluster_by_drive": {"H1": {"value": 1.5}},
                                        "independent_segments": {"H1": {"value": 1.4}}}}}


CONFIRMATION = {"H1": _entry(0.5, 0.05, log=True), "H2": _entry(-0.10, 0.03), "H3": _entry(-0.09, 0.03),
                "H4": _entry(0.06 + 1.96 * 0.04, 0.03), "H5": _entry(0.15, 0.06)}
VALIDATION = {"H1": _entry(0.4, 0.1, log=True),      # same sign, 0.5 inside [0.204, 0.596]: replicated
              "H2": _entry(-0.30, 0.05),              # same sign, -0.10 above [-0.398, -0.202]: not inside
              "H3": _entry(0.02, 0.08),               # opposite sign, -0.09 inside [-0.137, 0.177]: not the same direction
              "H4": _entry(0.06, 0.04),               # the confirmation estimate is the upper bound (closed interval)
              "H5": _entry(0.0, 0.2)}                 # an estimate of 0 has no direction
REPLICATED = [True, False, False, True, False]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _fresh_deviation():
    """sample.deviation reads WOMD_ALLOW_DEVIATION once per process and sample; the tests change it."""
    sample.deviation.cache_clear()
    yield
    sample.deviation.cache_clear()


@pytest.fixture
def checkout(validation, tmp_path, monkeypatch) -> Path:
    """A validation run (the guard switched off) in a throw-away checkout whose tag TAG holds the confirmation result
    and the deviation log (heading V1); its results/ is the results root, which holds no validation result yet."""
    repo = tmp_path / "repo"
    files = {s51.CONFIRMATION: json.dumps(_result("confirm", CONFIRMATION)),
             "prereg/DEVIATIONS.md": "# Deviations\n\n## V1\nA documented change of the validation run.\n"}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "frozen")
    _git(repo, "tag", TAG)
    monkeypatch.setattr(sample, "REPO", repo)
    monkeypatch.setattr(sample, "TAG_VALIDATION", TAG)
    monkeypatch.setattr(paths, "RESULTS", repo / "results")
    monkeypatch.setattr(manifest, "MANIFEST_VALIDATION", tmp_path / "data_manifest_validation.json")
    monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    return repo / "results"


def _name(monkeypatch, deviation: str | None) -> None:
    """Runs from now on name `deviation` (WOMD_ALLOW_DEVIATION; none when None)."""
    if deviation is None:
        monkeypatch.delenv("WOMD_ALLOW_DEVIATION", raising=False)
    else:
        monkeypatch.setenv("WOMD_ALLOW_DEVIATION", deviation)
    sample.deviation.cache_clear()


def _s50(monkeypatch, entries: dict, deviation: str | None = None) -> Path:
    """The validation result of an s50 run under `deviation`, written where s50 writes it (sample.output_file)."""
    _name(monkeypatch, deviation)
    path = sample.output_file(s51.RESULT)
    path.write_text(json.dumps(_result("validation", entries, deviation)))
    return path


def test_s51_applies_the_criterion_of_plan_section_9(checkout, monkeypatch, capsys) -> None:
    val = _s50(monkeypatch, VALIDATION)
    assert s51.main([]) == 0
    out = json.loads((checkout / "validation" / "criterion.json").read_text())
    h = out["hypotheses"]
    assert [h[k]["estimable"] for k in s51.HYPOTHESES] == [True] * 5
    assert [h[k]["same_direction"] for k in s51.HYPOTHESES] == [True, True, False, True, False]
    assert [h[k]["confirmation_inside_validation_ci95"] for k in s51.HYPOTHESES] == [True, False, True, True, True]
    assert [h[k]["replicated"] for k in s51.HYPOTHESES] == REPLICATED
    assert h["H1"]["confirmation"] == {k: CONFIRMATION["H1"][k] for k in ("value", "ci95", "decision")}
    assert h["H1"]["validation"] == {k: VALIDATION["H1"][k] for k in ("value", "ci95", "n_sdc", "n_hdv")}
    assert out["post_hoc_overlap"]["label"] == "not part of the criterion"
    assert out["post_hoc_overlap"]["cluster_by_drive"] == {"H1": {"value": 1.5}}
    assert out["post_hoc_overlap"]["independent_segments"] == {"H1": {"value": 1.4}}
    assert out["inputs"] == {
        "confirmation": {"file": "results/confirm/confirmatory.json",
                         "sha256": _sha256(checkout / "confirm" / s51.RESULT)},
        "validation": {"file": "results/validation/confirmatory.json", "sha256": _sha256(val)}}
    assert out["validation_deviation"] is None
    prov = out["provenance"]                                      # of this run (sample.stamp)
    assert prov["sample"] == "validation" and prov["tag"] == TAG and prov["deviation"] is None and prov["commit"]
    assert "H5" in capsys.readouterr().out
    with pytest.raises(FileExistsError):                       # written once
        s51.main([])


def test_s51_reads_the_result_of_the_deviation_when_the_frozen_s50_run_did_not_complete(checkout, monkeypatch) -> None:
    val = _s50(monkeypatch, VALIDATION, "V1")
    assert val.name == "confirmatory.V1.json"
    s51.main([])
    out = json.loads((checkout / "validation" / "criterion.V1.json").read_text())
    assert out["inputs"]["validation"] == {"file": "results/validation/confirmatory.V1.json", "sha256": _sha256(val)}
    assert out["validation_deviation"] == "V1" and out["provenance"]["deviation"] == "V1"
    assert [out["hypotheses"][k]["replicated"] for k in s51.HYPOTHESES] == REPLICATED
    assert not (checkout / "validation" / "criterion.json").exists()


def test_s51_reads_the_frozen_result_when_the_frozen_s50_run_completed(checkout, monkeypatch) -> None:
    frozen = _s50(monkeypatch, VALIDATION)
    _s50(monkeypatch, {h: _entry(-1.0, 0.1) for h in s51.HYPOTHESES}, "V1")     # after a fix of another script
    s51.main([])                                                                 # under V1, as the guard requires
    out = json.loads((checkout / "validation" / "criterion.V1.json").read_text())
    assert out["inputs"]["validation"] == {"file": "results/validation/confirmatory.json", "sha256": _sha256(frozen)}
    assert out["validation_deviation"] is None and out["provenance"]["deviation"] == "V1"
    assert [out["hypotheses"][k]["replicated"] for k in s51.HYPOTHESES] == REPLICATED


@pytest.mark.parametrize("written, named", [(None, None), (None, "V1"), ("V1", None)])
def test_s51_refuses_without_the_validation_result_it_reads(checkout, monkeypatch, written, named) -> None:
    """No validation result; a deviation named whose result is missing; only the result of a deviation that the run
    does not name."""
    if written is not None:
        _s50(monkeypatch, VALIDATION, written)
    _name(monkeypatch, named)
    with pytest.raises(FileNotFoundError):
        s51.main([])
    assert not list((checkout / "validation").glob("criterion*"))


@pytest.mark.parametrize("which, at", [("validation", "at_start"), ("validation", "at_end"), ("confirm", "at_start")])
def test_s51_refuses_a_result_of_another_sample(checkout, monkeypatch, which, at) -> None:
    _s50(monkeypatch, VALIDATION)
    path = checkout / which / s51.RESULT
    r = json.loads(path.read_text())
    r["provenance"][at] = {**r["provenance"][at], "sample": "dev"}
    path.write_text(json.dumps(r))
    if which == "confirm":                                      # tagged so, to pass the comparison with the tag
        _git(checkout.parent, "commit", "-qam", "a confirmation result of another sample")
        _git(checkout.parent, "tag", "-f", TAG)
    with pytest.raises(ValueError, match="computed on the samples"):
        s51.main([])
    assert not (checkout / "validation" / "criterion.json").exists()


@pytest.mark.parametrize("change", ["edited_after_the_tag", "not_in_the_tag"])
def test_s51_refuses_a_confirmation_result_other_than_the_tagged_one(checkout, monkeypatch, change) -> None:
    _s50(monkeypatch, VALIDATION)
    if change == "edited_after_the_tag":
        edited = _result("confirm", {**CONFIRMATION, "H2": VALIDATION["H2"]})
        (checkout / "confirm" / s51.RESULT).write_text(json.dumps(edited))
    else:                                                       # untracked since the tagged commit
        _git(checkout.parent, "rm", "-q", "--cached", s51.CONFIRMATION)
        _git(checkout.parent, "commit", "-qm", "without the confirmation result")
        _git(checkout.parent, "tag", "-f", TAG)
    with pytest.raises(sample.NotFrozen, match="differs from its version in"):
        s51.main([])
    assert not (checkout / "validation" / "criterion.json").exists()


def test_s51_runs_under_the_guard_of_the_validation_sample(checkout, monkeypatch) -> None:
    _s50(monkeypatch, VALIDATION)
    guarded: list[str] = []
    monkeypatch.setattr(sample, "check_frozen", guarded.append)
    s51.main([])
    assert set(guarded) == {"validation"}


def _refuse(s: str) -> None:
    raise sample.NotFrozen(f"{s}: the code differs from the tag")


@pytest.mark.parametrize("run, match", [("dev", "frozen validation run only"),
                                        ("confirm", "frozen validation run only"),
                                        ("refused_by_the_guard", "the code differs from the tag")])
def test_s51_refuses_any_other_run(checkout, monkeypatch, run, match) -> None:
    _s50(monkeypatch, VALIDATION)
    if run == "dev":
        monkeypatch.delenv("WOMD_SAMPLE")
    elif run == "confirm":                                      # with the guard switched off
        monkeypatch.setenv("WOMD_SAMPLE", "confirm")
    else:
        monkeypatch.setattr(sample, "check_frozen", _refuse)
    with pytest.raises(sample.NotFrozen, match=match):
        s51.main([])
    assert not list(checkout.rglob("criterion*"))


def test_s51_reports_hypotheses_that_are_not_estimable(checkout, monkeypatch, capsys) -> None:
    entries = {"H1": VALIDATION["H1"],
               "H2": {**VALIDATION["H2"], "se": math.inf},      # same sign, and inside its infinite interval
               "H3": {**VALIDATION["H3"], "estimate": math.nan},
               "H4": {**VALIDATION["H4"], "se": None}}         # H5 missing
    _s50(monkeypatch, entries)
    s51.main([])
    h = json.loads((checkout / "validation" / "criterion.json").read_text())["hypotheses"]
    assert [h[k]["estimable"] for k in s51.HYPOTHESES] == [True, False, False, False, False]
    assert [h[k]["replicated"] for k in s51.HYPOTHESES] == [True, False, False, False, False]
    assert all(h[k]["same_direction"] is None and h[k]["confirmation_inside_validation_ci95"] is None
               for k in ("H2", "H3", "H4", "H5"))
    assert h["H5"]["validation"] == {"value": None, "ci95": None, "n_sdc": None, "n_hdv": None}
    assert capsys.readouterr().out.count("not estimable") == 4
