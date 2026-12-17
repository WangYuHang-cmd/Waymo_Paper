"""Tests of the stitching scripts. scripts/s23_stitch_validation.py runs end to end on a synthetic `validation` store in
tmp_path (windows emulated from synthetic segments as in test_stitch.py); s20 and s22 then run on the stitched split
validation_seg. The scripts run as subprocesses with WOMD_STORE_ROOT and WOMD_FAST_ROOT moved to tmp_path, so the real
store and the derived tables are never touched; s23's provenance is tested on a git repository made in tmp_path. The
comparisons of scripts/s24_stitch_check.py are tested on synthetic segments in memory.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stitch import SDC_ID, TRIPLE, assert_same, drive, emulate, make_segment, s22, window_uids  # noqa: E402

from womdcut import events, manifest, stitch, store, synth  # noqa: E402
from womdcut.fphash import fp_dims_series  # noqa: E402
from womdcut.proto_io import parse_scenario  # noqa: E402
from womdcut.scenario import TYPE_VEHICLE, ScenarioArrays, make_uid, split_uid  # noqa: E402
from womdcut.segments import window_from_segment  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def script(name: str) -> types.ModuleType:
    """scripts/<name>.py as a module (its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name.split("_")[0], REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s23, s24 = script("s23_stitch_validation"), script("s24_stitch_check")


def write_windows(windows: list[ScenarioArrays], root: Path) -> None:
    """The windows as the store split `validation` under root, each in part shard // 10, and its index."""
    by_part: dict[int, list[ScenarioArrays]] = {}
    for w in windows:
        by_part.setdefault(w.shard // 10, []).append(w)
    for part, ws in by_part.items():
        store.write_part(ws, "validation", part, root)
    store.write_index("validation", root)


def runner(tmp: Path) -> Callable[..., subprocess.CompletedProcess]:
    """A function that runs a script of scripts/ as a subprocess in tmp, on the store tmp/store and with the derived
    tables under tmp/fast."""
    env = {**os.environ, "WOMD_STORE_ROOT": str(tmp / "store"), "WOMD_FAST_ROOT": str(tmp / "fast"),
           "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}

    def run(name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(REPO / "scripts" / name), *args], env=env, cwd=tmp,
                              capture_output=True, text=True, timeout=300)
    return run


def lane_change_segment() -> ScenarioArrays:
    """A synthetic scene of 185 steps with two lane changes (crossings at 7.5 s and 12.5 s), its box sizes jittered at
    every step so that fp_dims identifies each step, as in a real segment."""
    road = synth.straight_road(n_lanes=3, length=420.0)
    vehicles = [
        synth.VehicleSpec(5.29, 2.33, 2.33, lane=1, s0=40.0, speed=13.0),                                       # SDC
        synth.VehicleSpec(4.6, 1.9, 1.5, lane=0, s0=55.0, speed=13.6, lane_change=synth.LaneChange(5.5, 4.0, 1)),
        synth.VehicleSpec(4.9, 2.0, 1.7, lane=2, s0=20.0, speed=13.4, lane_change=synth.LaneChange(10.5, 4.0, 1)),
        synth.VehicleSpec(4.8, 2.0, 1.6, lane=1, s0=120.0, speed=13.0),
        synth.VehicleSpec(5.0, 2.1, 1.8, lane=2, s0=70.0, speed=12.5),
    ]
    proto, _ = synth.build_scenario(road, vehicles, T=185, sdc=0, objects_of_interest=(1, 0), pos_noise=0.02)
    seg = parse_scenario(proto.SerializeToString(), "synthetic", 0, 0)
    size = (seg.size + np.random.default_rng(0).normal(0.0, 0.01, seg.size.shape)).astype(np.float32)
    return dataclasses.replace(seg, size=size, fp_dims=fp_dims_series(size, seg.valid, seg.is_vehicle))


# ---- s23 end to end -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stitched(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A validation store of windows in parts 0-2 (shards 3, 13, 23, ...), stitched by s23 with one worker. Groups: a
    triple with lane changes, a first and middle window, a middle and third window, a middle window alone, a first
    window alone (no objects_of_interest: dropped), the middle windows of two segments of one drive, 50 steps apart
    (linked by fp_sdc into the layout (0, 50), never merged), and a triple whose third window names another vehicle as
    its SDC (kept by the grouping, left out by the stitching with StitchError 'sdc')."""
    tmp = tmp_path_factory.mktemp("s23")
    recs = iter(range(0, 1000, 3))
    path = drive(45, 260)
    cases = {
        "lane_changes": (lane_change_segment(), *TRIPLE),
        "first_middle": (make_segment(41, drive(41, 185)), [0, 50], [1, 2]),
        "middle_third": (make_segment(42, drive(42, 185)), [50, 94], [2, 3]),
        "middle": (make_segment(43, drive(43, 185)), [50], [2]),
        "no_ooi": (make_segment(44, drive(44, 185)), [0], [1]),
        "drive_a": (make_segment(46, path[0:185]), [50], [2]),                     # drive steps 50-140
        "drive_b": (make_segment(47, path[30:215], first_id=300), [70], [2]),      # drive steps 100-190
        "bad_sdc": (make_segment(48, drive(48, 185)), *TRIPLE),
    }
    windows = {name: emulate(seg, starts, roles, window_uids(len(starts), next(recs)), seed=k)
               for k, (name, (seg, starts, roles)) in enumerate(cases.items())}
    w3 = windows["bad_sdc"][2]
    other = next(i for i in range(w3.n_tracks) if i != w3.sdc_track_index and w3.object_type[i] == TYPE_VEHICLE)
    windows["bad_sdc"][2] = dataclasses.replace(w3, sdc_track_index=other)
    write_windows([w for ws in windows.values() for w in ws], tmp / "store")
    run = runner(tmp)
    report = tmp / "report.json"
    done = run("s23_stitch_validation.py", "--workers", "1", "--report", str(report))
    assert done.returncode == 0, done.stdout + done.stderr
    return {"root": tmp / "store", "derived": tmp / "fast" / "derived" / "v1", "report": report, "windows": windows,
            "run": run}


def test_s23_link_table_store_and_report(stitched: dict) -> None:
    root, windows = stitched["root"], stitched["windows"]
    table, groups_report = stitch.groups(stitch.read_windows(root=root), root=root)
    links = pq.read_table(stitched["derived"] / "links" / "validation.parquet").to_pandas()
    pd.testing.assert_frame_equal(links, table)
    rows = table.set_index("window_uid")
    assert not rows.loc[windows["no_ooi"][0].uid, "kept"]
    a, b = (rows.loc[windows[name][0].uid] for name in ("drive_a", "drive_b"))
    assert a["kept"] and b["kept"] and a["seg_uid"] != b["seg_uid"] and a["how"] == b["how"] == "single"
    assert groups_report["rescue_checks"] == groups_report["rescue_checks_failed"] == 1

    # every kept group but bad_sdc is one pseudo-segment, in the part of its anchor, equal to stitching its windows
    kept = table[table["kept"]].sort_values(["seg_uid", "offset"])
    index = store.read_index("validation", root)
    seg_index = store.read_index("validation_seg", root)
    assert kept["seg_uid"].nunique() == 7 and seg_index.num_rows == 6
    where = {}
    for part in store.list_parts("validation_seg", root):
        for p in store.read_part("validation_seg", part, root):
            assert p.uid not in where and split_uid(p.uid)[0] == "validation_seg"
            where[p.uid] = part
    qa: Counter = Counter()
    for seg_uid, g in kept.groupby("seg_uid"):
        ws = [store.load_scenario(int(u), root, index=index) for u in g["window_uid"]]
        if seg_uid == rows.loc[windows["bad_sdc"][1].uid, "seg_uid"]:
            with pytest.raises(stitch.StitchError, match="sdc"):
                stitch.stitch_windows(ws, g["offset"].tolist(), g["role"].tolist())
            assert seg_uid not in where
            continue
        anchor = int(g.loc[g["role"] == 2, "window_uid"].iloc[0])
        assert where[seg_uid] == g["part"].iloc[0] == split_uid(anchor)[1] // 10
        p, counts = stitch.stitch_windows(ws, g["offset"].tolist(), g["role"].tolist())
        assert_same(store.load_scenario(int(seg_uid), root, index=seg_index), p)
        qa.update({k: int(v) for k, v in counts.items()})
    assert sorted(where.values()) == [0, 0, 0, 0, 1, 1]

    report = json.loads(stitched["report"].read_text())
    code = report.pop("provenance")
    assert report == {
        "parts": [0, 1], "groups": groups_report, "stitch_errors": {"sdc": 1}, "qa": dict(sorted(qa.items())),
        "pseudo_segments": {"by_part": {"000": 4, "001": 2}, "total": 6},
        "steps": {"91": 3, "135": 1, "141": 1, "185": 1},
        "drives": {"segments": 6, "sharing_instants": 2, "sharing_with_other_subset": 0, "independent": 5, "drives": 5},
    }
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert code["git_head"] == head.stdout.strip() and code["software"] == manifest.software()
    assert set(code["sha256"]) == {f"womdcut/{p.name}" for p in (REPO / "womdcut").glob("*.py")} | {
        f"scripts/{name}" for name in s23.CODE}


def test_s23_refuses_to_overwrite(stitched: dict) -> None:
    links = stitched["derived"] / "links" / "validation.parquet"
    before = links.stat().st_mtime_ns
    done = stitched["run"]("s23_stitch_validation.py", "--parts", "1", "--report", str(stitched["report"]))
    assert done.returncode == 2 and "refusing to overwrite without --force" in done.stdout
    assert str(links) in done.stdout and links.stat().st_mtime_ns == before


def test_s23_force_leaves_nothing_of_earlier_pseudo_segments(tmp_path: Path) -> None:
    """Derived parts of the run's parts stop a run without --force; a run with --force deletes them (s20 and s22 must
    rebuild them) and the report, and drops the stored part of a part that no longer holds a kept anchor. The report
    is written only by a run over every part without a failure, and counts the pseudo-segments of the store, a part
    that the run did not write included."""
    triple = emulate(make_segment(51, drive(51, 185)), *TRIPLE, window_uids(3, 0), seed=1)     # anchor in part 1
    middle = emulate(make_segment(52, drive(52, 185)), [50], [2], window_uids(1, 3), seed=2)    # part 0
    root, report, run = tmp_path / "store", tmp_path / "report.json", runner(tmp_path)
    write_windows([*triple, *middle], root)
    done = run("s23_stitch_validation.py", "--workers", "1", "--report", str(report))
    assert done.returncode == 0 and store.list_parts("validation_seg", root) == [0, 1], done.stdout + done.stderr
    derived = [tmp_path / "fast" / "derived" / "v1" / table / "validation_seg" / f"part-{p:03d}.parquet"
               for table in ("events", "scenes", "opportunity", "opportunity_dev") for p in (0, 1)]
    for f in derived:                                               # as left by s20 and s22
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"rows of the first pseudo-segments")

    done = run("s23_stitch_validation.py", "--parts", "1", "--report", str(report))
    listed = {line.strip() for line in done.stdout.splitlines()}
    assert done.returncode == 2 and "refusing to overwrite without --force" in done.stdout
    assert {str(f) for f in derived if f.name == "part-001.parquet"} <= listed
    assert not {str(f) for f in derived if f.name == "part-000.parquet"} & listed

    # the middle window now lists no objects_of_interest: part 0 holds no kept anchor any more; part 9 of
    # validation_seg (a copy of part 0) has no part of validation, so no run writes it
    write_windows([*triple, dataclasses.replace(middle[0], objects_of_interest=np.zeros(0, np.int32))], root)
    for kind in ("tracks", "maps"):
        store.part_path("validation_seg", 9, kind, root).write_bytes(
            store.part_path("validation_seg", 0, kind, root).read_bytes())
    done = run("s23_stitch_validation.py", "--workers", "1", "--force", "--report", str(report))
    assert done.returncode == 0, done.stdout + done.stderr
    assert not any(f.exists() for f in derived) and store.list_parts("validation_seg", root) == [1, 9]
    res = json.loads(report.read_text())
    assert res["pseudo_segments"] == {"by_part": {"001": 1, "009": 1}, "total": 2}
    assert res["steps"] == {"91": 1, "185": 1} and res["parts"] == [1]

    done = run("s23_stitch_validation.py", "--workers", "1", "--force", "--parts", "1", "--report", str(report))
    assert done.returncode == 0 and "no report" in done.stdout and not report.exists(), done.stdout + done.stderr

    assert run("s23_stitch_validation.py", "--workers", "1", "--force", "--report", str(report)).returncode == 0
    assert report.exists()
    store.part_path("validation", 1, "maps", root).write_bytes(b"not parquet")     # the anchor's map: part 1 fails
    done = run("s23_stitch_validation.py", "--workers", "1", "--force", "--report", str(report))
    assert done.returncode == 1 and "FAILED" in done.stdout and not report.exists(), done.stdout + done.stderr


def test_s23_checks_the_report_path_before_force_deletes_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A --report inside the repository is refused before anything is read or deleted (provenance, which runs before
    the deletions, stops the run if the check is missing)."""
    repo = tmp_path / "repo"
    (repo / "womdcut").mkdir(parents=True)
    source = repo / "womdcut" / "code.py"
    source.write_text("x = 1\n")
    monkeypatch.setattr(s23.paths, "CODE", repo)
    monkeypatch.setattr(s23.ingest, "lower_priority", lambda: None)
    monkeypatch.setattr(s23, "provenance", lambda: pytest.fail("the report path was not checked first"))
    with pytest.raises(RuntimeError, match="inside the repository"):
        s23.main(["--report", str(source), "--force"])
    assert source.read_text() == "x = 1\n"


def test_s23_writes_the_report_atomically(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    s23.write_report({"total": 1}, report)
    with pytest.raises(TypeError):
        s23.write_report({"total": 2, "bad": object()}, report)    # fails in the middle of the JSON
    assert json.loads(report.read_text()) == {"total": 1} and [p.name for p in tmp_path.iterdir()] == ["report.json"]


def test_s23_provenance_names_the_code(tmp_path: Path) -> None:
    """git HEAD, the changed and untracked files under scripts/ and womdcut/ and at the top level (*.py), and the
    sha256 of every womdcut/*.py file and of the scripts that build the tables, on a repository made here."""
    repo = tmp_path / "repo"
    files = {"womdcut/a.py": "a = 1\n", "top.py": "t = 1\n", "docs/notes.md": "n\n", "scripts/s99_other.py": "o\n",
             **{f"scripts/{name}": f"# {name}\n" for name in s23.CODE}}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                               "-c", "commit.gpgsign=false", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "code")
    code = s23.provenance(repo)
    assert code["git_head"] == git("rev-parse", "HEAD") and code["changed"] == []
    assert code["software"] == manifest.software()

    for rel, text in {"womdcut/a.py": "a = 2\n", "womdcut/b.py": "b = 1\n", "top.py": "t = 2\n",
                      "scripts/s99_other.py": "o = 2\n", "docs/more.md": "m\n", "sub/deep.py": "d\n"}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    code = s23.provenance(repo)
    assert code["changed"] == ["scripts/s99_other.py", "top.py", "womdcut/a.py", "womdcut/b.py"]
    hashed = ["womdcut/a.py", "womdcut/b.py", *(f"scripts/{name}" for name in s23.CODE)]
    assert code["sha256"] == {rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest() for rel in hashed}


def test_s20_and_s22_run_on_validation_seg(stitched: dict) -> None:
    root, derived = stitched["root"], stitched["derived"]
    for script, args in (("s20_events.py", ()), ("s22_opportunity.py", ("--keep-other", "1.0"))):
        done = stitched["run"](script, "--split", "validation_seg", "--workers", "1", *args)
        assert done.returncode == 0 and "FAILED" not in done.stdout, done.stdout + done.stderr
    scenes = pd.concat([pq.read_table(f).to_pandas() for f in (derived / "scenes" / "validation_seg").glob("*")])
    assert sorted(scenes["uid"]) == sorted(store.read_index("validation_seg", root).column("uid").to_pylist())
    assert not scenes["dev"].any()
    anchor = stitched["windows"]["lane_changes"][1]
    uid = make_uid("validation_seg", anchor.shard, anchor.rec)
    p = store.load_scenario(uid, root)
    ev = pq.read_table(derived / "events" / "validation_seg" / "part-001.parquet").to_pandas()
    opp = pq.read_table(derived / "opportunity" / "validation_seg" / "part-001.parquet").to_pandas()
    assert (ev["uid"] == uid).sum() == len(events.scenario_events(p)[0]) >= 2
    assert (opp["uid"] == uid).sum() == len(s22().scenario_rows(p, keep_other=1.0)) > 0


# ---- s24 ----------------------------------------------------------------------------------------
def test_s24_emulated_windows_stitch_back_to_the_segment() -> None:
    seg = lane_change_segment()
    windows = s24.emulate(seg, s24.EMULATED, np.random.default_rng(1))
    for w, start, role in zip(windows, s24.EMULATED, s24.ROLES, strict=True):
        ref = window_from_segment(seg, start, 91, uid=w.uid, scenario_id=w.scenario_id)
        row = {o: i for i, o in enumerate(ref.object_id.tolist())}
        idx = [row[o] for o in w.object_id.tolist()]
        assert sorted(idx) == list(range(ref.n_tracks)) and idx != sorted(idx)           # same tracks, own order
        assert not np.array_equal(w.origin, seg.origin) and (w.origin == np.floor(w.origin)).all()
        np.testing.assert_allclose(w.xyz + w.origin, ref.xyz[idx] + ref.origin, rtol=0, atol=1e-4)
        assert w.object_id[w.sdc_track_index] == ref.object_id[ref.sdc_track_index]
        sel = (seg.map.sig_t >= start) & (seg.map.sig_t < start + 91)
        np.testing.assert_array_equal(w.map.sig_t, seg.map.sig_t[sel] - start)
        assert w.objects_of_interest.size == (seg.objects_of_interest.size if role == 2 else 0)
    res = s24.check(windows, s24.EMULATED, seg)
    tracks = res["tracks"]
    assert tracks["tracks_p"] == seg.n_tracks
    assert tracks["paired_by_state"] == tracks["only_p"] == tracks["only_ref"] == 0
    assert tracks["valid_differs"] == tracks["sdc_not_paired_with_sdc"] == tracks["moved_over_1mm"] == 0
    assert tracks["max"]["position_m"] < 1e-4 and tracks["max"]["size_m"] == tracks["max"]["velocity_mps"] == 0.0
    assert {k: v for k, v in res["scenario"].items() if k != "timestamps_max_s"} == dict.fromkeys(
        ("flags_differ", "fingerprints_differ", "ooi_differ", "map_differs", "signals_differ"), 0)
    for table in ("events", "scenes", "opportunity"):
        assert res[table]["only_p"] == res[table]["only_ref"] == res[table]["duplicate_keys"] == 0, table
        assert all(col.get("max_abs", 1.0) < 1e-3 for col in res[table]["by_column"].values()), table
    assert res["events"]["paired"] == 2 and res["opportunity"]["paired"] > 0


def test_s24_emulation_says_it_cannot_compare_mining_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """The output of (a) names mining status as not compared: the emulated middle window carries the segment's list."""
    seg = lane_change_segment()
    monkeypatch.setattr(s24, "development_segments", lambda n_min: {0: {seg.uid}})
    monkeypatch.setattr(s24, "store", types.SimpleNamespace(read_part=lambda split, part: iter([seg])))
    out = s24.emulation(1)
    assert out["scope"] == s24.EMULATION_SCOPE and out["scope"]["not_compared"].startswith("mining status")
    assert out["exact"]["segments"] == out["perturbed"]["segments"] == 1
    assert out["exact"]["scenario"]["ooi_differ"] == out["perturbed"]["scenario"]["ooi_differ"] == 0


def test_s24_perturbed_tracks_are_paired_by_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every track of an overlap changed (new id in one window, positions moved by 1-10 cm there), the stitcher
    links them by position and the check pairs the tracks by state; the input windows stay as they were."""
    monkeypatch.setattr(s24, "PERTURB_SHARE", 1.0)
    seg = make_segment(5, drive(5, 185))
    rng = np.random.default_rng(2)
    windows = s24.emulate(seg, s24.EMULATED, rng)
    ids, xyz = [w.object_id.copy() for w in windows], [w.xyz.copy() for w in windows]
    perturbed, n_changed = s24.perturb(windows, s24.EMULATED, rng)
    assert all(np.array_equal(w.object_id, i) and np.array_equal(w.xyz, x, equal_nan=True)
               for w, i, x in zip(windows, ids, xyz, strict=True))
    w1, w2 = windows[:2]                                            # the first overlap: steps 50-90 of window 1
    first = np.intersect1d(w1.object_id[w1.valid[:, 50:].any(axis=1)], w2.object_id[w2.valid[:, :41].any(axis=1)])
    new = [np.setdiff1d(v.object_id, w.object_id) for w, v in zip(windows, perturbed, strict=True)]
    assert first.size - 1 <= n_changed == sum(x.size for x in new) and SDC_ID in perturbed[1].object_id
    res = s24.check(perturbed, s24.EMULATED, seg)
    assert res["qa"]["links_position"] > 0 and res["tracks"]["paired_by_state"] > 0
    assert 0.007 < res["tracks"]["max"]["position_m"] <= 0.1 + 1e-4 and res["tracks"]["moved_over_1mm"] > 0


def test_s24_compare_rows() -> None:
    """Rows paired by key, duplicates in the order of their repr; numbers within FLOAT_TOL and NaN = NaN are equal."""
    nan = float("nan")
    rows_p = [{"k": 1, "x": 1.0, "s": "a", "n": nan}, {"k": 2, "x": 2.0, "s": "b", "n": 1.0},
              {"k": 3, "x": 0.0, "s": "c", "n": 0.0}, {"k": 5, "x": 7.0, "s": "d", "n": 0.0},
              {"k": 5, "x": 6.0, "s": "d", "n": 0.0}]
    rows_r = [{"k": 1, "x": 1.0 + 5e-7, "s": "a", "n": nan}, {"k": 2, "x": 2.5, "s": "z", "n": nan},
              {"k": 4, "x": 0.0, "s": "c", "n": 0.0}, {"k": 5, "x": 6.0, "s": "d", "n": 0.0}]
    assert s24.compare_rows(rows_p, rows_r, ("k",)) == {
        "rows_p": 5, "rows_ref": 4, "duplicate_keys": 1, "only_p": 2, "only_ref": 1, "paired": 3, "differ": 1,
        "by_column": {"n": {"rows": 1}, "s": {"rows": 1}, "x": {"rows": 1, "max_abs": 0.5}}}
    assert s24.merge({"a": 1, "m": 0.5, "d": {"b": 2}}, {"a": 2, "m": 0.25, "d": {"b": 1, "c": 3}}) == {
        "a": 3, "m": 0.5, "d": {"b": 3, "c": 3}}
