"""Do drivers cut in ahead of the SDC, or into the lanes that it takes on every trip? And what is left at equal speeds? (post hoc, deviations D6 and V4)

The comparisons of followers that are recorded alike (womdcut.like_for_like) set the SDC against human followers at the same instant. These drive in
other lanes, and drivers may like the lane that the SDC keeps to, whoever drives in it. WOMD's vehicles pass the same streets on many trips, and
womdcut.streets brings the segments into common coordinates. So it is known where the SDC drives at the place of a follower on OTHER trips.

ROWS      those of womdcut.beside: near rows outside junctions of the SDC and of the human followers that drive with it, at the instants with a cut-in or
          an attempt ahead of one of them. `added`: the SDC and those beside it. `by_place`: all, with their place along the road.
HELD      what is held constant beside the bands of H1 (and the place):
            habit     how often the SDC is in the lane of the follower when it passes there on other trips, log((S + 1) / (T + LANES)): T counts the segments of
                      other drives (womdcut.drives) whose path passes the follower's place in the direction of the SDC, at most ROAD m aside of it, S those
                      whose path is at most HALF m aside. Of two lanes at one place the difference of the two is the log odds that the SDC takes the one rather
                      than the other, a propensity score: whatever drivers like about the lanes themselves, at equal habit the SDC is in one of them rather
                      than in the other for reasons of the trip. Only the SDC's own path is read for it, no other vehicle and no cut-in. It is known
                      with an error, and nothing is known where no other trip passes, so a part of such a liking stays (remains()).
            own_ahead, own_behind   in `by_place`: a human follower more than 15 m ahead of the SDC, or behind it, in the lane in which the SDC is now (by the distance
                      across its heading, as in D4's control). If the SDC draws drivers into its lane there too, this is not taken for a habit. And if drivers
                      enter this lane more often ahead of human followers (D5), the change with the habit tells whether they do so on every trip.
            speeds    the follower's less the cutter's, with one slope above 0 and one below, and the cutter's (womdcut.beside, SPEEDS HELD)
MODELS    `nothing`, `own_lane` (own_ahead and own_behind), and with these `habit`, `speeds`, `habit_and_speeds`, and `habit_in_classes`, odds of its own for each
          of four classes of the habit (AT) in place of one slope
Each gives the odds ratio of the SDC against the human followers beside it and, for `by_place`, of a human follower in the SDC's lane against one in another
lane at the same place. The difference of the log of two models, fitted to the same rows, has the standard error of the one-step jackknife (clogit.moves).

    c = Trips(near, path, table, drive)      near: of womdcut.beside.collect; path, table: of womdcut.streets, for all segments of the split; drive: uid -> its drive
        .models(rows, outcome, cluster)      MODELS, and the change that the habit and the speeds make; cluster: uid -> unit of the standard errors
        .habits(), .tells()                  how the SDC and those beside it are spread over the habit, and on how many other trips their places were passed
        .remains(draws)                      how much of a liking for the SDC's lanes the habit leaves in the odds ratio: simulated cut-ins on the rows
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from womdcut import beside, clogit
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ONE, LANES = 1.0, 3.0                       # trips, added to S and to T: without other trips a lane is one of three
HALF, ROAD = 1.75, 15.0                     # m aside of a follower: in its lane; on its road
APART, TURNED = 4.0, math.pi / 3            # m along a path between its points; how far the direction of a trip may be from that of the SDC now
CHUNK = 400                                 # rows looked up at once
MORE = 0.5                                  # of a fall that the habit makes: added to it before case a is read, for what the habit leaves (remains(): about a third)
AT = (-2.2, -1.1, -0.4)                     # of the habit, between its classes: about a tenth, a third and two thirds of the other trips in the lane
OWN = ("own_ahead", "own_behind")
CLASSES = tuple(f"class_{j}" for j in range(1, len(AT) + 1))
MODELS = {"nothing": (), "own_lane": OWN, "habit": (*OWN, "habit"), "speeds": (*OWN, *beside.PACE), "habit_and_speeds": (*OWN, "habit", *beside.PACE), "habit_in_classes": (*OWN, *CLASSES)}
CHANGES = {"by_habit": ("habit", "own_lane"), "by_speeds": ("speeds", "own_lane"), "by_both": ("habit_and_speeds", "own_lane"), "by_classes": ("habit_in_classes", "own_lane")}
OF = {"habit": "by_habit", "speeds": "by_speeds", "habit_and_speeds": "by_both"}         # the models that are read, with their change
ROWS = {"added": "beside", "by_place": "along_the_road"}                              # of womdcut.beside


def along(path: pd.DataFrame) -> pd.DataFrame:
    """uid, x, y (m), heading: a point every APART m along each path, and its first."""
    p = path.sort_values(["uid", "step"], kind="stable")
    uid, xy, heading = p["uid"].to_numpy(), p[["x_cm", "y_cm"]].to_numpy(float) / 100, p["heading"].to_numpy(float)
    new = np.append(True, uid[1:] != uid[:-1])
    way = np.where(new, 0.0, np.hypot(*np.diff(xy, axis=0, prepend=xy[:1]).T)).cumsum()
    way -= way[new][np.cumsum(new) - 1]                                                         # m since the first point of its segment
    a = np.flatnonzero(~new) - 1                                                                 # from each point to the next one of its segment
    low, high = np.floor(way[a] / APART).astype(np.int64), np.floor(way[a + 1] / APART).astype(np.int64)
    n = high - low
    i = np.repeat(a, n)
    mark = (np.repeat(low, n) + 1 + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) * APART
    part = ((mark - way[i]) / np.maximum(way[i + 1] - way[i], 1e-9)).clip(0, 1)
    points = np.concatenate([xy[new], xy[i] + part[:, None] * (xy[i + 1] - xy[i])])
    return pd.DataFrame({"uid": np.concatenate([uid[new], uid[i]]), "x": points[:, 0], "y": points[:, 1],
                         "heading": np.concatenate([heading[new], np.where(part < 0.5, heading[i], heading[i + 1])])})


def places(rows: pd.DataFrame, path: pd.DataFrame) -> pd.DataFrame:
    """x, y (m) of the follower of each row (uid, step, lon, lat) and the heading of the SDC at its instant, in common coordinates."""
    d = rows[["uid", "step", "lon", "lat"]].merge(path, on=["uid", "step"], how="left", validate="many_to_one")
    if d["heading"].isna().any():
        raise ValueError(f"{int(d['heading'].isna().sum())} rows without a point of the SDC's path")
    h, lon, lat = (d[k].to_numpy(float) for k in ("heading", "lon", "lat"))
    return pd.DataFrame({"x": d["x_cm"].to_numpy() / 100 + lon * np.cos(h) - lat * np.sin(h), "y": d["y_cm"].to_numpy() / 100 + lon * np.sin(h) + lat * np.cos(h), "heading": h})


def on_other_trips(at: pd.DataFrame, points: pd.DataFrame, half: pd.Series) -> np.ndarray:
    """[rows, 2, 2]: by the half of the drives, S and T (see HELD) of the followers `at` (x, y, heading, frame, drive). points: along(), with frame and drive;
    half: drive -> 0 or 1."""
    def xyz(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([d["x"], d["y"], d["frame"].to_numpy(float) * 1e6])           # frames are 1,000 km apart

    out = np.zeros((len(at), 2, 2))
    if not len(points) or not len(at):
        return out
    tree, where = cKDTree(xyz(points)), xyz(at)
    px, py, ph = (points[k].to_numpy(float) for k in ("x", "y", "heading"))
    pu, pd_ = (points[k].to_numpy(np.int64) for k in ("uid", "drive"))
    ax, ay, ah, ad = *(at[k].to_numpy(float) for k in ("x", "y", "heading")), at["drive"].to_numpy(np.int64)
    of_drive = half.reindex(pd_).to_numpy(np.int64)
    for start in range(0, len(at), CHUNK):
        found = tree.query_ball_point(where[start:start + CHUNK], math.hypot(ROAD, APART), return_sorted=False)
        r, p = np.repeat(np.arange(start, start + len(found)), [len(f) for f in found]), np.concatenate([np.asarray(f, dtype=np.int64) for f in found])
        keep = (pd_[p] != ad[r]) & (np.abs((ph[p] - ah[r] + math.pi) % (2 * math.pi) - math.pi) < TURNED)
        r, p = r[keep], p[keep]
        dx, dy, c, s = ax[r] - px[p], ay[r] - py[p], np.cos(ph[p]), np.sin(ph[p])
        on, aside = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
        order = np.lexsort((on, pu[p], r))                                                    # the point of each trip that is nearest along its path
        first = order[np.append(True, (np.diff(r[order]) != 0) | (np.diff(pu[p][order]) != 0))] if len(order) else order
        first = first[(on[first] <= 0.75 * APART) & (aside[first] <= ROAD)]
        for v, m in ((0, aside[first] <= HALF), (1, np.ones(len(first), dtype=bool))):
            np.add.at(out, (r[first][m], of_drive[p[first]][m], v), 1.0)
    return out


def habit(trips: np.ndarray) -> np.ndarray:
    """From S and T in the last axis."""
    return np.log((trips[..., 0] + ONE) / (trips[..., 1] + LANES))


class Trips:
    def __init__(self, near: dict, path: pd.DataFrame, table: pd.DataFrame, drive: pd.Series, seed: int = 1) -> None:
        x, frame = pd.concat(near["rows"], ignore_index=True), table.set_index("uid")["frame"]
        points = along(path)
        points, at = (d.assign(frame=frame.reindex(u).to_numpy(), drive=drive.reindex(u).to_numpy()) for d, u in ((points, points["uid"]), (places(x, path), x["uid"])))
        drives = np.unique(np.concatenate([points["drive"], at["drive"]]))
        self.half = pd.Series(np.random.default_rng(seed).integers(0, 2, len(drives)), index=drives)
        self.trips = on_other_trips(at, points, self.half)                                     # [rows, half of the drives, S and T]
        faster = np.rint((x["speed"] - x["v_c"]).to_numpy(float).clip(-beside.FASTER, beside.FASTER) / beside.FINE) * beside.FINE
        place, trips, lon = lfl.places(x), self.trips.sum(1), x["lon"].to_numpy(float)
        own = (place > 2) & (np.abs(x["lat"].to_numpy(float)) < rl.BESIDE_LAT)
        self.comparison = beside.Comparison({**near, "rows": [x]})
        self.rows = self.comparison.rows.assign(
            drive=at["drive"].to_numpy(), place=place, in_lane=trips[:, 0], on_road=trips[:, 1], habit=habit(trips),
            own_ahead=(own & (lon > 0)).astype(float), own_behind=(own & (lon < 0)).astype(float),
            **{k: (np.searchsorted(AT, habit(trips), side="right") == j).astype(float) for j, k in enumerate(CLASSES, 1)},
            **dict(zip(beside.PACE, (faster.clip(min=0.0), faster.clip(max=0.0), np.rint(x["v_c"].to_numpy(float)).clip(0, beside.OWN - 1)), strict=True)))

    def among(self, rows: str, outcome: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """The rows of the instants that tell of the outcome, as womdcut.beside takes them, and the events with and without their weights."""
        event, w, risk = self.comparison.outcomes[outcome]
        i = np.flatnonzero(risk & self.comparison.beside if ROWS[rows] == "beside" else risk)
        i = i[lfl.useful(self.rows["now"].to_numpy(np.int64)[i], self.rows["place"].to_numpy()[i], event[i])]
        return self.rows.iloc[i], event[i].astype(float), (event * w)[i]

    def models(self, rows: str, outcome: str, cluster: pd.Series | None = None) -> dict:
        x, events, weighted = self.among(rows, outcome)
        if cluster is not None:
            x = x.assign(unit=pd.factorize(cluster.reindex(x["uid"]))[0])
            if (x["unit"] < 0).any():
                raise ValueError("a segment of the rows has no unit")
        fits = {name: fit(x, weighted, held) for name, held in MODELS.items()}
        out = {"events": {k: int(events[m].sum()) for k, m in (("sdc", x["place"] == 0), ("human_beside_sdc", x["place"] == 1), ("human_elsewhere", x["place"] > 1))}}
        for name, (r, names) in fits.items():
            out[name] = {"sdc": lfl.coefficient(r), **{k: slope(r, j) for j, k in enumerate(names[1:], 1) if k in MODELS[name]}}
        for name, (a, b) in CHANGES.items():
            out[name] = {"sdc": change(fits[a][0], fits[b][0], 0, 0)}
            out[name] |= {k: change(fits[a][0], fits[b][0], fits[a][1].index(k), fits[b][1].index(k)) for k in OWN if k in fits[b][1]}
        return out

    def habits(self) -> dict:
        """By kind of follower, over the rows: the habit, the share of the other trips past the place that were in the lane, and how many passed there."""
        x, out = self.rows, {}
        for name, i in (("sdc", x["place"] == 0), ("human_beside_sdc", x["place"] == 1), ("human_elsewhere", x["place"] > 1)):
            q = x[i.to_numpy()]
            passed = q[q["on_road"] > 0]
            out[name] = {"rows": len(q), "habit_mean": round(float(q["habit"].mean()), 3), "habit_sd": round(float(q["habit"].std()), 3),
                         "share_in_the_lane": round(float((passed["in_lane"] / passed["on_road"]).mean()), 3), "other_trips_median": float(q["on_road"].median()),
                         "without_another_trip": round(float((q["on_road"] == 0).mean()), 4)}
        return {**out, "tells_the_lane_of_the_sdc": self.tells()}

    def tells(self) -> dict:
        """Does the habit tell in which lane the SDC is? At the instants with the SDC and a human follower beside it: the share of the rows that are the SDC's by class
        of the habit, and the slope of the log odds of being the SDC's on it, 1 for a propensity that is known without error."""
        x = self.rows[(self.rows["place"] <= 1).to_numpy()].drop_duplicates(["now", "follower"])
        x = beside.at_both(x)
        r = clogit.fit(x[["habit"]].to_numpy(float), np.ones(len(x)), x["sdc"].to_numpy(float), x["now"].to_numpy(np.int64), x["unit"].to_numpy(np.int64), each=True)
        there = np.searchsorted(AT, x["habit"].to_numpy(), side="right")
        return {"instants": int(x["now"].nunique()), "slope": slope(r, 0),
                "share_of_the_sdc_by_class": [round(float(x["sdc"][there == j].mean()), 3) if (there == j).any() else None for j in range(len(AT) + 1)]}

    def remains(self, rows: str = "by_place", outcome: str = "attempts", draws: int = 60, seed: int = 1) -> dict:
        """The odds ratio of the SDC with simulated cut-ins on which it has no effect, but drivers like the lanes in which it drives on trips of one half of
        the drives: their log odds rise with the habit there, one for one. The rows and the habit that is held constant are those of the other half, so
        nothing of a trip is both in the liking and in the habit. For either half in turn, the mean of the logs over the draws with and without the
        habit held. With all drives the habit is known better than from half of them, so `share_that_stays` is, if anything, too large."""
        i = pd.Series(np.arange(len(self.rows)), index=self.rows.index)
        x, _, w = self.among(rows, outcome)
        trips, of = self.trips[i.loc[x.index].to_numpy()], self.half.reindex(x["drive"]).to_numpy()
        rng, found = np.random.default_rng(seed), {k: [] for k in ("own_lane", "habit")}
        plain, names = fit(x, w, MODELS["own_lane"])
        for h in (0, 1):
            here = x[of == h].assign(habit=habit(trips[of == h, h]))
            base = design(here, MODELS["own_lane"], names)[:, 1:] @ np.nan_to_num(plain["beta"][1:])                # the SDC as one beside it
            now = np.unique(here["now"], return_inverse=True)[1]
            order = np.argsort(now, kind="stable")
            first = np.flatnonzero(np.diff(now[order], prepend=-1))
            odds = np.exp(base + habit(trips[of == h, 1 - h]))[order]
            total = np.cumsum(odds)
            for _ in range(draws // 2):
                at = np.searchsorted(total, np.append(0.0, total[first[1:] - 1]) + rng.random(len(first)) * np.add.reduceat(odds, first))
                drawn = np.bincount(order[np.minimum(at, len(order) - 1)], minlength=len(here)).astype(float)
                for name in found:
                    found[name].append(fit(here, drawn, MODELS[name])[0]["beta"][0])
        mean = {k: float(np.mean(v)) for k, v in found.items()}
        se = {k: float(np.std(v, ddof=1) / math.sqrt(len(v))) for k, v in found.items()}
        return {"draws": len(found["habit"]), "log_without_the_habit": round(mean["own_lane"], 3), "log_with_it": round(mean["habit"], 3), "se": {k: round(v, 3) for k, v in se.items()},
                "share_that_stays": round(mean["habit"] / mean["own_lane"], 3)}


def design(x: pd.DataFrame, held: tuple[str, ...], names: list[str] | None = None) -> np.ndarray:
    """The columns of a model: the SDC, what is held, the places farther along the road, the bands of H1. names: those of fit(), to keep to its columns."""
    names = columns(x, held) if names is None else names
    of = {"sdc": lambda: x["place"] == 0, **{f"place_{p}": lambda p=p: x["place"] == p for p in range(2, beside.PLACED)}}
    return np.column_stack([*(of[k]() if k in of else x[k] for k in names), *lfl.band_columns(x["band"].to_numpy(np.int64))]).astype(float)


def columns(x: pd.DataFrame, held: tuple[str, ...]) -> list[str]:
    there = x["place"].to_numpy()
    return ["sdc", *(k for k in held if k not in (*OWN, *CLASSES) or (x[k] != 0).any()), *(f"place_{p}" for p in range(2, beside.PLACED) if (there == p).any())]


def fit(x: pd.DataFrame, events: np.ndarray, held: tuple[str, ...]) -> tuple[dict, list[str]]:
    """Conditional logit within the instant, every row by itself, and the names of its first columns."""
    names = columns(x, held)
    return clogit.fit(design(x, held, names), np.ones(len(x)), events, x["now"].to_numpy(np.int64), x["unit"].to_numpy(np.int64), each=True), names


def slope(r: dict, j: int) -> dict:
    """The coefficient of a column that is not an odds ratio of two kinds of follower but may be read as one per unit."""
    return lfl.coefficient(r, j)


def change(a: dict, b: dict, i: int, j: int) -> dict | None:
    """By how much the log of coefficient i of the fit a is above that of coefficient j of the fit b, of the same rows and units."""
    if not (a["converged"] and b["converged"]):
        return None
    off = np.subtract(*(clogit.moves(r["score"], r["information"], np.arange(len(r["score"])))[0][:, k] for r, k in ((a, i), (b, j))))
    return {"log": float(a["beta"][i] - b["beta"][j]), "se": float(np.sqrt((len(off) - 1) / len(off) * np.square(off).sum()))}


def case(over: list[dict], model: str, of: str = "sdc") -> str:
    """The reading of a model, from the results of models() with either standard error: a, more cut-ins ahead of the SDC than what is held explains; b, what is
    held accounts for a part of the excess, and none is shown beyond it; c, undecided. of: `own_ahead`, the same for the human followers ahead in its lane.
    If the odds ratio falls with the habit, case a must hold with this fall MORE times larger as well."""
    rows = [(r[model].get(of), r[OF[model]].get(of)) for r in over]
    if any(r is None or r["log_odds_ratio"] is None or c is None for r, c in rows):
        return "c"
    low = rows[0][0]["log_odds_ratio"] - 1.96 * max(r["se"] for r, _ in rows)
    if "habit" in MODELS[model]:
        low += MORE * min(0.0, over[0]["by_habit"][of]["log"])
    high = rows[0][1]["log"] + 1.96 * max(c["se"] for _, c in rows)
    return "a" if low > 0 else "b" if high < 0 else "c"
