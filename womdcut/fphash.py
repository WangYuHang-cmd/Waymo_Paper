"""Per-time-step fingerprints used to recognise the same physical moment in different scenarios.

WOMD's 9.1 s scenarios are overlapping windows cut from 20 s segments, and no identifier links a window
to its segment. Two fingerprints are computed at parse time from the RAW values (before any float32
conversion):

fp_sdc[t]   hash of the SDC's raw float64 (x, y). Identical in two scenarios iff they share the global
            frame and show the same instant. 0 when the SDC state is invalid.
fp_dims[t]  hash of the multiset of raw float32 (length, width, height) triples of all valid vehicles.
            Invariant to translation and rotation, so it still works if windows do not share a frame.
            0 when no vehicle is valid.
"""
from __future__ import annotations

import numpy as np
import xxhash


def fp_sdc_series(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """x, y: float64 [T] raw SDC centre; valid: bool [T]. Returns uint64 [T]."""
    xy = np.ascontiguousarray(np.stack([np.asarray(x, "<f8"), np.asarray(y, "<f8")], axis=1))
    out = np.zeros(xy.shape[0], dtype=np.uint64)
    for t in np.flatnonzero(valid):
        h = xxhash.xxh3_64_intdigest(xy[t].tobytes())
        out[t] = h if h != 0 else 1  # 0 is reserved for "invalid"
    return out


def fp_dims_series(size: np.ndarray, valid: np.ndarray, is_vehicle: np.ndarray) -> np.ndarray:
    """size: float32 [N, T, 3] raw box dimensions; valid: bool [N, T]; is_vehicle: bool [N].

    Returns uint64 [T]: hash of the lexicographically sorted triples of valid vehicles at each step.
    """
    size = np.asarray(size, "<f4")
    n, t_len = valid.shape
    out = np.zeros(t_len, dtype=np.uint64)
    veh = np.asarray(is_vehicle, bool)
    for t in range(t_len):
        m = valid[:, t] & veh
        if not m.any():
            continue
        tri = size[m, t, :]
        order = np.lexsort((tri[:, 2], tri[:, 1], tri[:, 0]))
        h = xxhash.xxh3_64_intdigest(np.ascontiguousarray(tri[order]).tobytes())
        out[t] = h if h != 0 else 1
    return out
