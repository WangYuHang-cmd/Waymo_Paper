"""qc/review_packet.py and qc/review_score.py: the blinded sample of the manual review and its score."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from womdcut import attempt_rows as ar

QC = Path(__file__).resolve().parents[1] / "qc"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, QC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


packet, scoring = _load("review_packet"), _load("review_score")


def _items(cells: dict[tuple[str, bool], int], segments: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat([pd.DataFrame({"cls": cls, "follower_is_sdc": sdc, "uid": rng.integers(0, segments, n)}) for (cls, sdc), n in cells.items()],
                     ignore_index=True)


def test_the_draw_fills_every_cell_and_takes_a_segment_once() -> None:
    cells = {(cls, sdc): 40 if (cls, sdc) == ("returned", True) else 2000 for cls in packet.QUOTA for sdc in (True, False)}
    items = _items(cells, 900, 1)
    x = packet.draw(items, np.random.default_rng(7))
    assert not x["uid"].duplicated().any() and x["item"].tolist() == [f"{i + 1:03d}" for i in range(len(x))]
    n = x.groupby(["cls", "follower_is_sdc"]).size()
    assert all(n[cls, sdc] == quota for cls, quota in packet.QUOTA.items() for sdc in (True, False))     # also the cell with few candidates
    again = packet.draw(items, np.random.default_rng(7))
    pd.testing.assert_frame_equal(x, again)
    assert x["cls"].ne(x["cls"].shift()).sum() > len(x) / 3                                             # classes mixed, not in blocks


def test_the_classes_and_marks_of_the_items() -> None:
    """One cutter that completes a lane change, one that returns, one that never tries, and one that tries 3 s after its row."""
    keep = {"side": 1, "follower_track": 5, "follower_id": 50, "follower_is_sdc": False, "sdc_dist": 20.0, "lag_gap": 9.0}
    rows = pd.DataFrame([{**keep, "uid": 1, "t": t, "cutter_track": k, "cutter_id": 10 * k, "y": y}
                         for t, k, y in ((4.0, 1, 1), (4.0, 2, 0), (4.0, 3, 0), (4.0, 4, 0))])
    att = pd.DataFrame({"uid": 1, "cutter_id": [10, 20, 40], "t_on": [4.2, 4.1, 7.0], "t_end": [6.0, 5.0, 9.0], "outcome": ["completed", "returned", "returned"]})
    changes = pd.DataFrame({"uid": [1], "object_id": [10], "t_on": [4.2], "valid": [True]})
    credit = pd.DataFrame({**{c: rows.loc[[0, 1], c].to_numpy() for c in ar.OPPORTUNITY}, "attempt": [0, 1]})
    original = packet.ar
    packet.ar = SimpleNamespace(credit=lambda raw, a: credit, OPPORTUNITY=ar.OPPORTUNITY)
    try:
        x = packet.items_of(rows, rows, att, changes, np.random.default_rng(0)).set_index("cutter_id")
    finally:
        packet.ar = original
    assert x["cls"].to_dict() == {10: "completed", 20: "returned", 30: "none"}      # 40 tries within NONE_CLEAR of its row
    assert x["t0"].to_dict() == pytest.approx({10: 4.2, 20: 4.1, 30: 4.0})
    with pytest.raises(ValueError, match="without their lane change"):
        packet.onset_after(rows[rows["y"] == 1], changes.assign(t_on=9.0))


def test_the_score_counts_what_the_labels_say() -> None:
    d = pd.DataFrame({"cls": "completed", "follower_is_sdc": [True] * 4 + [False] * 4,
                      "q1": ["changed", "changed", "returned", "unsure", "changed", "none", None, "changed"],
                      "q2": ["yes", "no", "yes", None, "yes", "yes", None, "unsure"], "q3": ["yes", "late", "yes", None, "early", "yes", None, "unsure"]})
    r = scoring.score(d)["completed"]
    assert [r["sdc"][k]["k"] for k in ("confirmed", "follower_right", "onset_right")] == [2, 1, 1]
    assert [r["sdc"][k]["n"] for k in ("confirmed", "follower_right", "onset_right")] == [3, 2, 2]
    assert (r["human"]["items"], r["human"]["labelled"], r["human"]["confirmed"]["k"], r["human"]["confirmed"]["n"]) == (4, 3, 2, 3)
    assert r["confirmed_sdc_minus_human"]["difference"] == 0.0


def test_intervals_and_agreement() -> None:
    assert scoring.wilson(81, 263) == pytest.approx([0.2553, 0.3662], abs=1e-4)             # Newcombe 1998, Table I
    d = scoring.difference(scoring.share(56, 70), scoring.share(48, 80))                    # Newcombe 1998, method 10: 0.0524 to 0.3339
    assert d["difference"] == 0.2 and d["ci"] == pytest.approx([0.0524, 0.3339], abs=1e-4)
    a, b = pd.Series(list("aabbab")), pd.Series(list("aababb"))
    assert scoring.kappa(a, b) == pytest.approx((4 / 6 - 0.5) / 0.5, abs=1e-4)
    assert scoring.wilson(0, 0) is None and scoring.kappa(pd.Series([None]), pd.Series(["a"])) is None


def test_the_page_carries_neither_class_nor_kind_of_follower() -> None:
    source = (QC / "review_packet.py").read_text()
    built = source[source.index("def page_item"):source.index("def write(")]
    assert "cls" not in built and "is_sdc" not in built
    template = (QC / "review_template.html").read_text()
    assert template.count("__DATA__") == 1 and "SDC" not in template


def test_the_junction_flag_is_that_of_the_items_own_row(tmp_path: Path) -> None:
    row = {"uid": 7, "cutter_id": 3, "side": "left", "follower_id": 4}
    stored = pd.DataFrame([{**row, "t": 1.5, "lag_gap": 8.25, "junction": 0}, {**row, "t": 1.5, "lag_gap": 9.5, "junction": 1},      # two target lanes
                           {**row, "t": 2.0, "lag_gap": 8.0, "junction": 1}, {**row, "uid": 8, "t": 1.5, "lag_gap": 8.25, "junction": 1}])
    files = [tmp_path / "part-0.parquet", tmp_path / "part-1.parquet"]
    stored.iloc[:2].to_parquet(files[0])
    stored.iloc[2:].to_parquet(files[1])
    files.append(tmp_path / "part-2.parquet")
    stored.iloc[:0][["uid"]].to_parquet(files[2], index=False)                       # a stored part without rows
    key = pd.DataFrame([{**row, "t": 1.4999, "lag_gap": 9.5}, {**row, "t": 1.5, "lag_gap": 8.25}, {**row, "t": 2.0, "lag_gap": 8.0}])
    assert scoring.junction_of(key, files).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="without their row"):
        scoring.junction_of(key.assign(lag_gap=5.0), files)
