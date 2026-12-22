"""qc/vantage_calibration.py: gaps, ends and returns of tracks counted by hand on small scenes, and the rule for the mean length of an
absence against absences drawn with a known one."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
from test_vantage import MODELS, T, scene_of  # noqa: E402

from womdcut import vantage  # noqa: E402

_spec = importlib.util.spec_from_file_location("vantage_calibration", _here.parent / "qc" / "vantage_calibration.py")
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)


def test_gaps_ends_and_missing_steps_by_distance() -> None:
    valid = np.ones((5, T), bool)
    valid[0, [30, 50, 51, 52]] = False               # 10 m: gaps of 1 and of 3 steps
    valid[1, :20] = valid[1, 150:] = False           # 40 m: seen from step 20 to 149, a real end
    valid[2, 195:] = False                           # 50 m: ends 0.5 s before the scene does: not counted
    valid[3, 100:] = False                           # 70 m: an end beyond 60 m
    valid[4, 60:70] = False                          # 20 m, standing: not a moving vehicle
    s = scene_of([[10.0, 0.0], [40.0, 0.0], [-50.0, 0.0], [70.0, 0.0], [0.0, 20.0]], valid=valid)
    s.vel[4] = np.where(valid[4][:, None], 0.0, np.nan)
    c = qc.tally(s)
    assert c["span"].tolist() == [T, 0, 130, 195, 100] and c["missing"].tolist() == [4, 0, 0, 0, 0]
    assert c["gaps"][0, [1, 3]].tolist() == [1, 1] and c["gaps"].sum() == 2
    assert c["ends"].tolist() == [0, 0, 1, 0, 1]
    assert c["at_risk"].tolist() == [T - 10 - 4, 0, 130, 190, 100]
    r = qc.summary(c)
    assert r["missing_share"] == [round(4 / T, 5), 0.0, 0.0, 0.0, 0.0, round(4 / (T + 325), 5)]
    assert r["ends_per_100_s"][2] == pytest.approx(100 / 13.0, abs=1e-4) and r["ends_within_60_m"] == 1
    assert r["gaps_within_60_m"]["by_missing_steps"]["3"] == 1 and r["gaps_within_60_m"]["q100_s"] == 0.3


def test_a_vehicle_that_comes_back_under_a_new_number_is_recognised_and_its_neighbour_is_not() -> None:
    valid = np.zeros((4, T), bool)
    valid[0, :80] = valid[1, 100:] = True            # the same place 20 steps later: the same vehicle
    valid[2, :80] = valid[3, 90:] = True             # begins 3.7 m to the side: another one
    s = scene_of([[20.0, 0.0], [21.0, 0.3], [20.0, 20.0], [20.0, 23.7]], valid=valid)
    c = qc.tally(s, np.array([1, 1, 2, 3, 0]))
    assert c["ends"][:4].sum() == 2 and c["back"].sum() == 1 and c["back"][1, 20] == 1 and c["back_same"].sum() == 1
    late = valid.copy()
    late[1] = False
    late[1, 80 + round(qc.BACK_S * 10) + 1:] = True
    assert qc.tally(scene_of([[20.0, 0.0], [21.0, 0.3], [20.0, 20.0], [20.0, 23.7]], valid=late))["back"].sum() == 0


@pytest.mark.parametrize("mean", [0.3, 0.5, 1.0])
def test_the_rule_returns_the_mean_length_of_the_absences(mean) -> None:
    """In scenes where vehicles vanish for no other reason, ends / (ends + gaps) gives the mean length back."""
    rng = np.random.default_rng(1)
    total = qc.empty()
    for _ in range(4):
        absent = vantage.absences(np.full((400, T), 50.0), MODELS["published"], 1.0, mean, rng)
        n = vantage.pieces(~absent, 0.4)
        for k in range(int(n.max()) + 1):
            piece = ~absent & (n == k)
            keep = piece.any(axis=1)
            qc.add(total, qc.tally(scene_of(np.full((int(keep.sum()), 2), [50.0, 0.0]), valid=piece[keep])))
    assert qc.mean_absence(total, 4) == pytest.approx(mean, rel=0.12)


def test_the_constants_are_those_of_the_settings() -> None:
    assert all(q.id_gap_s == vantage.ID_GAP_S and q.absent_mean_s == vantage.ABSENT_MEAN_S for q in vantage.SETTINGS.values())
