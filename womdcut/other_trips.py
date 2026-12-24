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
                      across its heading, as in D4's control). If the SDC draws drivers into its lane there too, this is not taken for a habit.
            speeds    the follower's less the cutter's, with one slope above 0 and one below, and the cutter's (womdcut.beside, SPEEDS HELD)
MODELS    `nothing`, `own_lane` (own_ahead and own_behind), and with these `habit`, `speeds`, `habit_and_speeds`, and `habit_in_classes`, odds of its own for each
          of four classes of the habit (AT) in place of one slope. `apart`, `habit_and_speeds_apart`: in `by_place` the SDC counts also at instants at which nobody
          is beside it, set against followers elsewhere, as if their place along the road made the same difference at every instant; here the SDC has odds of
          its own at those instants (sdc_alone, against those at the others).
LANE_MODELS  the same for D5's model of the lane (womdcut.lane_match, `together`: the followers 15 to 60 m ahead of the SDC as well, lanes told by the map) and its
          three ratios: do drivers enter the lane in which the SDC is now more often than one that it takes as often on its other trips?
Each gives the odds ratio of the SDC against the human followers beside it. The difference of the log of two models, fitted to the same rows, has the standard
error of the one-step jackknife (clogit.moves).

    c = Trips(near, path, table, drive)      near: of womdcut.beside.collect; path, table: of womdcut.streets, for all segments of the split; drive: uid -> its drive
        .models(rows, outcome, cluster)      MODELS, and the change that the habit and the speeds make; cluster: uid -> unit of the standard errors
        .habits(), .tells()                  how the SDC and those beside it are spread over the habit, and on how many other trips their places were passed
        .remains(rows, outcome)              how much of a liking for the SDC's lanes the habit leaves in the odds ratio: simulated cut-ins on the rows
        .held(rows), .remains_in_the_lane(rows, weigh, outcome)     the rows of lane_match.frames() with the habit and the speeds, and the same for D5's ratios
    lane_models(rows, weigh, outcome)        LANE_MODELS and the changes
    case(results, model, of)                 the reading
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from womdcut import beside, clogit, lane_match
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ONE, LANES = 1.0, 3.0                       # trips, added to S and to T: without other trips a lane is one of three
HALF, ROAD = 1.75, 15.0                     # m aside of a follower: in its lane; on its road
APART, TURNED = 4.0, math.pi / 3            # m along a path between its points; how far the direction of a trip may be from that of the SDC now
CHUNK = 400                                 # rows looked up at once
DRAWS = 600                                 # of simulated cut-ins, in stays()
MORE = 0.5                                  # of a fall that the habit makes: added to it before case a is read, for what the habit leaves (stays(): up to a third)
AT = (-2.2, -1.1, -0.4)                     # of the habit, between its classes: about a tenth, a third and two thirds of the other trips in the lane
OWN, ALONE = ("own_ahead", "own_behind"), "sdc_alone"
CLASSES = tuple(f"class_{j}" for j in range(1, len(AT) + 1))
MODELS = {"nothing": (), "own_lane": OWN, "habit": (*OWN, "habit"), "speeds": (*OWN, *beside.PACE), "habit_and_speeds": (*OWN, "habit", *beside.PACE), "habit_in_classes": (*OWN, *CLASSES),
          "apart": (*OWN, ALONE), "habit_and_speeds_apart": (*OWN, "habit", *beside.PACE, ALONE)}
CHANGES = {"by_habit": ("habit", "own_lane"), "by_speeds": ("speeds", "own_lane"), "by_both": ("habit_and_speeds", "own_lane"), "by_classes": ("habit_in_classes", "own_lane")}
OF = {"habit": "by_habit", "speeds": "by_speeds", "habit_and_speeds": "by_both"}         # the models that are read, with their change
ROWS = {"added": "beside", "by_place": "along_the_road"}                              # of womdcut.beside
LANE_MODELS = {"nothing": (), "habit": ("habit",), "speeds": beside.PACE, "habit_and_speeds": ("habit", *beside.PACE)}          # of D5's model
RATIOS = ("lane", "beyond_the_lane", "sdc_vs_beside")                                 # its three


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


def pace(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """The columns beside.PACE of rows with the `speed` of the follower and that of the cutter, v_c."""
    faster = np.rint((x["speed"] - x["v_c"]).to_numpy(float).clip(-beside.FASTER, beside.FASTER) / beside.FINE) * beside.FINE
    return dict(zip(beside.PACE, (faster.clip(min=0.0), faster.clip(max=0.0), np.rint(x["v_c"].to_numpy(float)).clip(0, beside.OWN - 1)), strict=True))


class Trips:
    def __init__(self, near: dict, path: pd.DataFrame, table: pd.DataFrame, drive: pd.Series, seed: int = 1) -> None:
        x, points = pd.concat(near["rows"], ignore_index=True), along(path)
        self.path, self.known = path, pd.DataFrame({"frame": table.set_index("uid")["frame"], "drive": drive})       # by uid
        self.points = points.assign(**self.known.reindex(points["uid"]).reset_index(drop=True))
        drives = np.unique(self.points["drive"])
        self.half = pd.Series(np.random.default_rng(seed).integers(0, 2, len(drives)), index=drives)
        self.trips = self.passed(x)
        place, trips, lon = lfl.places(x), self.trips.sum(1), x["lon"].to_numpy(float)
        own = (place > 2) & (np.abs(x["lat"].to_numpy(float)) < rl.BESIDE_LAT)
        self.comparison = beside.Comparison({**near, "rows": [x]})
        now = self.comparison.rows["now"].to_numpy(np.int64)
        self.rows = self.comparison.rows.assign(
            drive=self.known["drive"].reindex(x["uid"]).to_numpy(), place=place, in_lane=trips[:, 0], on_road=trips[:, 1], habit=habit(trips),
            own_ahead=(own & (lon > 0)).astype(float), own_behind=(own & (lon < 0)).astype(float), sdc_alone=((place == 0) & ~np.isin(now, now[place == 1])).astype(float),
            **{k: (np.searchsorted(AT, habit(trips), side="right") == j).astype(float) for j, k in enumerate(CLASSES, 1)}, **pace(x))

    def passed(self, rows: pd.DataFrame) -> np.ndarray:
        """[rows, half of the drives, S and T] for the follower of each row (uid, step, lon, lat)."""
        at = places(rows, self.path)
        return on_other_trips(at.assign(**self.known.reindex(rows["uid"]).reset_index(drop=True)), self.points, self.half)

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
            if ALONE in names and out[name][ALONE]["log_odds_ratio"] is not None:           # the SDC where nobody is beside it, against followers elsewhere
                j = [0, names.index(ALONE)]
                out[name]["sdc_where_nobody_is_beside_it"] = lfl.ratio(float(r["beta"][j].sum()), math.sqrt(r["cov"][np.ix_(j, j)].sum()))
        for name, (a, b) in CHANGES.items():
            out[name] = {"sdc": change(fits[a][0], fits[b][0], 0, 0)}
            out[name] |= {k: change(fits[a][0], fits[b][0], fits[a][1].index(k), fits[b][1].index(k)) for k in OWN if k in fits[b][1]}
        return out

    def held(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The rows of D5's model (lane_match.frames, `together`, with the `speed` of the follower) with the habit and the speeds."""
        trips = self.passed(rows)
        return rows.assign(habit=habit(trips.sum(1)), **{f"trips_{h}{v}": trips[:, h, v] for h in (0, 1) for v in (0, 1)}, drive=self.known["drive"].reindex(rows["uid"]).to_numpy(), **pace(rows))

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

    def remains(self, rows: str = "by_place", outcome: str = "attempts", draws: int = DRAWS, seed: int = 1) -> dict:
        """stays() for the SDC in `added` or `by_place`."""
        i = pd.Series(np.arange(len(self.rows)), index=self.rows.index)
        x, _, w = self.among(rows, outcome)
        plain, names = fit(x, w, MODELS["own_lane"])
        return stays(design(x, MODELS["own_lane"], names), plain["beta"], (0,), {"sdc": (0,)}, self.trips[i.loc[x.index].to_numpy()], self.half.reindex(x["drive"]).to_numpy(),
                     x["now"].to_numpy(np.int64), draws, seed)["sdc"]

    def remains_in_the_lane(self, rows: pd.DataFrame, weigh: dict, outcome: str = "attempts", draws: int = DRAWS, seed: int = 1) -> dict:
        """The same for the three ratios of D5's model. rows: of held()."""
        r = lane_match.together(rows, weigh, lane_match.ALONG["ahead"], "map", outcome, models={"nothing": ()})["fits"]["nothing"]
        x = rows.loc[r["rows"]]
        trips = np.stack([np.stack([x[f"trips_{h}{v}"] for v in (0, 1)], axis=1) for h in (0, 1)], axis=1)
        return stays(r["x"], r["beta"], (0, 1), {k: lane_match.OF_RATIO[k] for k in RATIOS}, trips, self.half.reindex(x["drive"]).to_numpy(), r["stratum"], draws, seed)


def stays(x: np.ndarray, beta: np.ndarray, none: tuple[int, ...], read: dict[str, tuple[int, ...]], trips: np.ndarray, of: np.ndarray, now: np.ndarray, draws: int, seed: int) -> dict:
    """How much of a liking for the lanes of the SDC the habit leaves in the ratios `read` (names -> the coefficients whose sum is the log): cut-ins simulated on
    the rows of a fit, x [rows, p] and its beta, by which the coefficients `none` are 0 but drivers like the lanes in which the SDC drives on trips of one half
    of the drives: their log odds rise with the habit there, one for one. The rows and the habit that is held constant are those of the other half, so
    nothing of a trip is both in the liking and in the habit. For either half in turn, the mean of the logs over the draws with and without the habit held.
    With all drives the habit is known better than from half of them, so `share_that_stays` is, if anything, too large. trips [rows, 2, 2]: S and T by half;
    of [rows]: the half of the row itself. The errors are those of the draws, not of the choice of the rows."""
    rng, found = np.random.default_rng(seed), {held: [] for held in ("without_the_habit", "with_it")}
    base = x @ np.where(np.isin(np.arange(x.shape[1]), none), 0.0, np.nan_to_num(beta))
    for h in (0, 1):
        i = np.flatnonzero(of == h)
        i = i[np.argsort(now[i], kind="stable")]
        first = np.flatnonzero(np.diff(now[i], prepend=now[i][:1] - 1))
        odds, models = np.exp(base[i] + habit(trips[i, 1 - h])), {"without_the_habit": x[i], "with_it": np.column_stack([x[i], habit(trips[i, h])])}
        total = np.cumsum(odds)
        for _ in range(draws // 2):
            at = np.searchsorted(total, np.append(0.0, total[first[1:] - 1]) + rng.random(len(first)) * np.add.reduceat(odds, first))
            drawn = np.bincount(np.minimum(at, len(i) - 1), minlength=len(i)).astype(float)
            for name, z in models.items():
                found[name].append(clogit.fit(z, np.ones(len(i)), drawn, now[i], now[i])["beta"][:x.shape[1]])
    out = {}
    for k, of_k in read.items():
        v = {name: np.array(b)[:, list(of_k)].sum(1) for name, b in found.items()}
        mean, se = ({name: float(f(b)) for name, b in v.items()} for f in (np.mean, lambda b: np.std(b, ddof=1) / math.sqrt(len(b))))
        out[k] = {"draws": len(v["with_it"]), **{f"log_{name}": round(m, 3) for name, m in mean.items()}, "se": {name: round(e, 3) for name, e in se.items()},
                  "share_that_stays": round(mean["with_it"] / mean["without_the_habit"], 3) if abs(mean["without_the_habit"]) > 4 * se["without_the_habit"] else None}
    return out


def lane_models(rows: pd.DataFrame, weigh: dict, outcome: str) -> dict:
    """D5's model of the lane (lane_match.together: the followers ahead of the SDC as well, lanes told by the map) with the habit, the speeds and both held: its
    RATIOS and by how much the log of each changes. rows: of Trips.held(), with the unit of the standard errors; weigh: lane_match.curves by source."""
    r = lane_match.together(rows, weigh, lane_match.ALONG["ahead"], "map", outcome, models=LANE_MODELS)
    fits = r.pop("fits")
    return r | {name: {k: change(fits[model], fits["nothing"], lane_match.OF_RATIO[k], lane_match.OF_RATIO[k]) for k in RATIOS} for model, name in OF.items()}


def design(x: pd.DataFrame, held: tuple[str, ...], names: list[str] | None = None) -> np.ndarray:
    """The columns of a model: the SDC, what is held, the places farther along the road, the bands of H1. names: those of fit(), to keep to its columns."""
    names = columns(x, held) if names is None else names
    of = {"sdc": lambda: x["place"] == 0, **{f"place_{p}": lambda p=p: x["place"] == p for p in range(2, beside.PLACED)}}
    return np.column_stack([*(of[k]() if k in of else x[k] for k in names), *lfl.band_columns(x["band"].to_numpy(np.int64))]).astype(float)


def columns(x: pd.DataFrame, held: tuple[str, ...]) -> list[str]:
    there = x["place"].to_numpy()
    return ["sdc", *(k for k in held if k not in (*OWN, *CLASSES, ALONE) or (x[k] != 0).any()), *(f"place_{p}" for p in range(2, beside.PLACED) if (there == p).any())]


def fit(x: pd.DataFrame, events: np.ndarray, held: tuple[str, ...]) -> tuple[dict, list[str]]:
    """Conditional logit within the instant, every row by itself, and the names of its first columns."""
    names = columns(x, held)
    return clogit.fit(design(x, held, names), np.ones(len(x)), events, x["now"].to_numpy(np.int64), x["unit"].to_numpy(np.int64), each=True), names


def slope(r: dict, j: int) -> dict:
    """The coefficient of a column that is not an odds ratio of two kinds of follower but may be read as one per unit."""
    return lfl.coefficient(r, j)


def change(a: dict | None, b: dict | None, i: int | tuple[int, ...], j: int | tuple[int, ...]) -> dict | None:
    """By how much coefficient i of the fit a, or the sum of several, is above coefficient j of the fit b, of the same rows and units."""
    logs, off = [], []
    for r, k in ((a, i), (b, j)):
        k = np.atleast_1d(k)
        free = np.isfinite(np.diag(r["cov"])) if r is not None and r["converged"] else np.zeros(1 + k.max(), dtype=bool)
        if not free[k].all():
            return None
        logs.append(float(r["beta"][k].sum()))
        off.append(clogit.moves(r["score"], r["information"], np.arange(len(r["score"])))[0][:, (np.cumsum(free) - 1)[k]].sum(1))          # its columns are the free ones
    off = off[0] - off[1]
    return {"log": logs[0] - logs[1], "se": float(np.sqrt((len(off) - 1) / len(off) * np.square(off).sum()))}


def case(over: list[dict], model: str, of: str = "sdc") -> dict:
    """The reading of a model, from the results of models() or lane_models() with either standard error. `case`: a, the odds ratio is above 1 with what is held;
    b, otherwise, what is held lowers it; c, neither is shown. If it falls with the habit, case a must hold with this fall MORE times larger as well;
    `above_1_as_it_is`: whether it is above 1 without that. of: the ratio that is read."""
    rows = [(r[model].get(of), r[OF[model]].get(of)) for r in over]
    if any(r is None or r["log_odds_ratio"] is None or c is None for r, c in rows):
        return {"case": "c", "above_1_as_it_is": None}
    low = rows[0][0]["log_odds_ratio"] - 1.96 * max(r["se"] for r, _ in rows)
    fall = MORE * min(0.0, over[0]["by_habit"][of]["log"]) if "habit" in MODELS[model] else 0.0
    high = rows[0][1]["log"] + 1.96 * max(c["se"] for _, c in rows)
    return {"case": "a" if low + fall > 0 else "b" if high < 0 else "c", "above_1_as_it_is": bool(low > 0)}
