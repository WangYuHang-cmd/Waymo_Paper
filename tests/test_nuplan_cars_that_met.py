"""qc/nuplan_cars_that_met.py: segments of two cars at the same time, and how near they came."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("met", Path(__file__).resolve().parents[1] / "qc" / "nuplan_cars_that_met.py")
met = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(met)


def test_only_segments_of_two_cars_in_one_city_at_the_same_time():
    start = np.array([0, 5, 12, 21, 41]) * 1_000_000
    vehicle, city = np.array(["a", "b", "a", "b", "c"]), np.array(["x", "x", "y", "x", "x"])
    assert met.overlapping(start, vehicle, city) == [(0, 1)]              # 1-2: two cities; 1-3: one car; 0-3 and 3-4: 20 s apart or more
    assert met.overlapping(start, vehicle, np.full(5, "x")) == [(0, 1), (1, 2), (2, 3)]


def test_closest_distance_at_common_instants():
    t = np.arange(0, 20, 0.1)
    a = t, np.column_stack([10 * t, 0 * t])
    b = t + 10.02, np.column_stack([10 * (t + 10.02) + 30.0, 0 * t + 40.0])           # 50 m away at every common instant
    assert abs(met.closest(a, b) - 50.0) < 0.4 and abs(met.closest(b, a) - 50.0) < 0.4
    assert met.closest(a, (t + 100.0, a[1])) == np.inf
    x = a[1].copy()
    x[50:150] = np.nan
    assert np.isfinite(met.closest((t, x), b))
