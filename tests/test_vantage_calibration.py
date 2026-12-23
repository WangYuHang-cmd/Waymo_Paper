"""qc/vantage_calibration.py: gaps, ends, returns and late beginnings of tracks counted by hand on small scenes, the rates that
womdcut.vantage reads, and the rule for the mean length of an absence against absences drawn with a known one."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
from test_vantage import INPUTS, MODEL, T, scene_of  # noqa: E402

from womdcut import vantage  # noqa: E402

_spec = importlib.util.spec_from_file_location("vantage_calibration", _here.parent / "qc" / "vantage_calibration.py")
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)


def test_gaps_ends_and_late_beginnings_by_distance() -> None:
    valid = np.ones((7, T), bool)
    valid[0, [30, 50, 51, 52]] = False               # 10 m: gaps of 1 and of 3 steps
    valid[1, :60] = valid[1, 140:] = False           # 40 m: seen from step 60 to 139
    valid[2, 160:] = False                           # 50 m: ends in the last 5 s: not judged
    valid[3, :20] = valid[3, 100:] = False           # 70 m: begins in the first 5 s, not judged; ends
    valid[4, 60:70] = False                          # 20 m, standing: not a moving vehicle
    valid[5, 60:70] = False                          # 25 m, in the other direction
    valid[6, 100:] = False                           # 77 m, 3 m/s slower: it is not expected within the range
    s = scene_of([[10, 0], [40, 0], [-50, 0], [70, 0], [0, 20], [0, 25], [-77, 0]], heading=[0, 0, 0, 0, 0, np.pi, 0], valid=valid)
    s.vel[4] = np.where(valid[4][:, None], 0.0, np.nan)
    s.vel[6, :, 0] -= 3.0
    c = qc.tally(s)
    assert c["scenes"] == [1] and c["gaps"][0, [1, 3]].tolist() == [1, 1] and c["gaps"].sum() == 2
    assert c["ends"].tolist() == [0, 0, 1, 0, 1] and c["back"].sum() == 0 and c["late"].tolist() == [0, 0, 1, 0, 0]
    assert c["seen"][:4].tolist() == [T - 1 - 4, 0, 79, 159] and c["at_risk"][:4].tolist() == [T - 50 - 4, 0, 80, T - 50]
    assert c["at_risk_back"][:4].tolist() == [T - 50 - 3, 0, 80, 160 - 50] and c["far"][2] == pytest.approx(79 * 40)
    qc.add(total := qc.empty(), c)
    qc.add(total, c)
    assert total["scenes"] == [2] and (total["seen"] == 2 * c["seen"]).all()


def test_a_vehicle_that_comes_back_under_a_new_number_is_recognised_and_its_neighbour_is_not() -> None:
    valid = np.zeros((4, T), bool)
    valid[0, :80] = valid[1, 100:] = True            # the same place 20 steps later: the same vehicle
    valid[2, :80] = valid[3, 90:] = True             # begins 3.7 m to the side: another one
    places = [[20.0, 0.0], [21.0, 0.3], [20.0, 20.0], [20.0, 23.7]]
    c = qc.tally(scene_of(places, valid=valid))
    assert c["ends"].sum() == 2 and c["back"].sum() == 1 and c["back"][1, 20] == 1 and c["late"].sum() == 1
    late = valid.copy()
    late[1] = False
    late[1, 80 + round(qc.BACK_S * 10) + 1:] = True  # too late to be the same
    c = qc.tally(scene_of(places, valid=late))
    assert c["ends"].sum() == 2 and c["back"].sum() == 0 and c["late"].sum() == 2


def test_the_rates_are_numbers_per_second_at_risk_and_can_be_read_by_vantage() -> None:
    t = qc.empty()
    t["seen"] += 1000.0
    t["far"] += 1000.0 * np.array([10, 20, 40, 50, 70])
    t["at_risk"] += 500.0
    t["at_risk_back"] += 250.0
    t["gaps"][:, 1], t["gaps"][:, 3], t["gaps"][:, 7] = 30, 10, 1
    t["back"][:, 12], t["ends"], t["late"] = 4, t["ends"] + 9, t["late"] + 2
    r, h = qc.losses(t), INPUTS.heights
    q, _ = vantage.read_calibration({"womd_losses": r, "heights": {"length_limits_m": h.upper, "heights_m": h.height}})
    assert [q.per_second[c][2] for c in ("gap", "back", "gone", "late")] == pytest.approx([0.41, 0.08, 0.10, 0.08])
    assert q.distance.tolist() == [10, 20, 40, 50, 70] and set(q.back_steps[0]) == {12}
    assert q.gap_share[0].tolist() == [0.75, 0.0, 0.25, 0.0]
    assert qc.longest_gap(t) == 7 and r["numbers"]["gone"] == [5] * 5


def test_heights_by_length() -> None:
    others = [[x, 2.0] for x in (3, 4.2, 5.2, 5.7, 6.5, 8, 10, 20)]
    size = np.array([[4.8, 1.0 + 0.01 * k] for k in range(100)] + [[13.0, 3.5]] * 5 + others)
    h = qc.heights(size)
    assert h["vehicles"] == [1, 1, 100, 1, 1, 1, 1, 1, 5, 1] and set(h["heights_m"][8]) == {3.5}
    assert h["heights_m"][2] == pytest.approx(1.0 + 0.99 * qc.RANKS, abs=1e-3)


@pytest.mark.parametrize("mean", [0.3, 0.5, 1.0])
def test_the_rule_returns_the_mean_length_of_the_absences(mean, monkeypatch) -> None:
    """In scenes where vehicles vanish for no other reason, the rates of ends and gaps give the mean length back."""
    monkeypatch.setattr(vantage, "ABSENT_MEAN_S", mean)
    rng = np.random.default_rng(1)
    total = qc.empty()
    for _ in range(4):
        absent = vantage.absences(np.full((400, T), 50.0), MODEL, rng)
        n = vantage.pieces(~absent, vantage.ID_GAP_S)
        for k in range(int(n.max()) + 1):
            piece = ~absent & (n == k)
            keep = piece.any(axis=1)
            qc.add(total, qc.tally(scene_of(np.full((int(keep.sum()), 2), [50.0, 0.0]), valid=piece[keep])))
    assert qc.mean_absence(total, vantage.GAP_STEPS) == pytest.approx(mean, rel=0.12)
