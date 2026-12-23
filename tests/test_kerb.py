"""womdcut.kerb: the lanes between a follower and the edge of the road."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from womdcut import attempts, kerb, store, synth
from womdcut import lanegraph as lg
from womdcut.proto_io import parse_scenario

ROADS = {"straight": lambda: synth.straight_road(n_lanes=4, length=300.0), "joints": lambda: synth.straight_road(n_lanes=4, length=300.0, n_segments=8),
         "left": lambda: synth.curved_road(turn="left", n_lanes=4, n_segments=5), "right": lambda: synth.curved_road(turn="right", n_lanes=4, n_segments=5)}


def scene(road: synth.Road) -> tuple:
    """A car in each of the four lanes, and its row with that lane as the target lane; the lanes in the order of the cars from right to left."""
    cars = [synth.VehicleSpec(4.6, 1.9, 1.5, lane=k, s0=60.0, speed=10.0, object_id=200 + k) for k in range(4)]
    s = parse_scenario(synth.build_scenario(road, cars, T=60)[0].SerializeToString(), "synthetic", 0, 0)
    g, track = lg.build(s.map), {int(o): i for i, o in enumerate(s.object_id)}
    lane = []
    for k in range(4):
        xy = s.xyz[track[200 + k], 20, :2]
        lane.append(int(g.lane_id[int(g.lane_of_pt[np.argmin(((g.xy - xy) ** 2).sum(1))])]))
    rows = pd.DataFrame({"uid": 7, "t": float(s.timestamps[20]), "follower_id": 200 + np.arange(4), "lane_b": lane})
    return s, rows


@pytest.mark.parametrize("road", ROADS)
def test_lanes_are_counted_from_either_edge(road: str) -> None:
    s, rows = scene(ROADS[road]())
    right, left = kerb.of_rows(s, rows, kerb.RIGHT), kerb.of_rows(s, rows, kerb.LEFT)
    assert sorted(right.tolist()) == [0, 1, 2, 3] and (right + left == 3).all()
    # the car with the most lanes to its right is the leftmost one: across its heading the others are on the right
    i, track = int(np.argmax(right)), {int(o): k for k, o in enumerate(s.object_id)}
    here, others = track[200 + i], [track[200 + k] for k in range(4) if k != i]
    h = s.heading[here, 20]
    assert all(np.dot(s.xyz[o, 20, :2] - s.xyz[here, 20, :2], [-np.sin(h), np.cos(h)]) < -2.0 for o in others)


def test_a_lane_that_is_not_on_the_map_is_told_apart() -> None:
    s, rows = scene(ROADS["straight"]())
    assert kerb.of_rows(s, rows.assign(lane_b=[999_999, *rows["lane_b"][1:]]), kerb.RIGHT)[0] == kerb.UNKNOWN


def test_a_ring_of_neighbours_ends() -> None:
    s, _ = scene(ROADS["straight"]())
    g = lg.build(s.map)
    round_ = np.full((g.xy.shape[0], 2), -1)
    for lane in range(4):
        a = int(g.pt_start[lane])
        round_[a:a + int(g.n_pts[lane]), kerb.RIGHT] = (lane + 1) % 4
    assert kerb.lanes_outside(g, round_, 0, g.xy[int(g.pt_start[0])], kerb.RIGHT) == 3


def test_rows_of_several_scenarios_and_the_side_of_the_traffic(monkeypatch) -> None:
    s, rows = scene(ROADS["straight"]())
    monkeypatch.setattr(store, "load_scenario", lambda uid, index: s)
    both = pd.concat([rows, rows.assign(uid=8)]).sample(frac=1.0, random_state=1)
    n = kerb.from_store(None, keeps_left={8})(both)
    right = dict(zip(rows["follower_id"], kerb.of_rows(s, rows, kerb.RIGHT), strict=True))
    want = [right[f] if u == 7 else 3 - right[f] for u, f in zip(both["uid"], both["follower_id"], strict=True)]
    assert n.tolist() == want and attempts.SIDES == (0, 1)
