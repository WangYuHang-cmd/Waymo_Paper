"""Do drivers cut in ahead of the SDC, or into the lanes that it takes on every trip? And what is left if it is no slower than others and has no more room ahead of
it? (post hoc, deviations D6 and V4)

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
            room      from the follower to the vehicle ahead of it: the distance, its log, and whether none is on record within beside.FAR m. A vehicle that wants to
                      drive slower has more room ahead of it, and drivers move into room. In simulated traffic in which nobody knows the SDC its excess is gone
                      only with the speeds and the room held (scripts/s66_slower_simulation.py).
MODELS    `nothing`, `own_lane` (own_ahead and own_behind), and with these `habit`, `speeds`, `room`, `speeds_and_room`, and `all`, which is READ. Its companions:
          `habit_in_classes`, odds of its own for each of four classes of the habit (AT) in place of one slope; `all_in_curves`, the speeds and the room as curves
          (restricted cubic splines with KNOTS); and in `by_place`, where the SDC counts also at instants at which nobody is beside it, set against followers
          elsewhere, as if their place along the road made the same difference at every instant, `apart` and `all_apart`: the SDC has odds of its own at those
          instants (sdc_alone, against those at the others).
LANE_MODELS  the same for D5's model of the lane (womdcut.lane_match, `together`: the followers 15 to 60 m ahead of the SDC as well, lanes told by the map) and its
          three ratios: do drivers enter the lane in which the SDC is now more often than one that it takes as often on its other trips, and in which the
          vehicles are as fast and have as much room?
Each gives the odds ratio of the SDC against the human followers beside it. The difference of the log of two models, fitted to the same rows, has the standard
error of the one-step jackknife (clogit.moves).

    c = Trips(near, path, table, drive)      near: of womdcut.beside.collect; path, table: of womdcut.streets, for all segments of the split; drive: uid -> its drive
        .models(rows, outcome, cluster)      MODELS, and the change that makes what is held; cluster: uid -> unit of the standard errors
        .habits(), .tells()                  how the SDC and those beside it are spread over the habit, and on how many other trips their places were passed
        .remains(rows, outcome)              how much of a liking for the SDC's lanes the habit leaves in the odds ratio: simulated cut-ins on the rows
        .held(rows), .remains_in_the_lane(rows, weigh, outcome)     the rows of lane_match.frames() (with `speed` and `gap`) with what is held, and the same for D5's ratios
    room_ahead(rows, records)                `gap` of opportunity rows, as womdcut.beside has it for its own
    lane_models(rows, weigh, outcome)        LANE_MODELS and the changes
    case(results, of, model)                 the reading
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from womdcut import attempt_rows as ar
from womdcut import beside, clogit, lane_match
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ONE, LANES = 1.0, 3.0                       # trips, added to S and to T: without other trips a lane is one of three
HALF, ROAD = 1.75, 15.0                     # m aside of a follower: in its lane; on its road
APART, TURNED = 4.0, math.pi / 3            # m along a path between its points; how far the direction of a trip may be from that of the SDC now
CHUNK = 400                                 # rows looked up at once
DIVISIONS, DRAWS = 50, 20                   # of stays(): how often the drives are divided anew, and the simulated sets of cut-ins for each
PARTS = {0.9: "habit_from_nine_tenths_of_the_trips", 0.5: "habit_from_half_of_them", 0.2: "habit_from_a_fifth"}       # the last: about as few trips as in validation
MORE = 0.5                                  # of a fall that the habit makes: added to it before case a is read, for what the habit leaves (more than stays() finds, a quarter at most)
AT = (-2.2, -1.1, -0.4)                     # of the habit, between its classes: about a tenth, a third and two thirds of the other trips in the lane
KNOTS = (0.05, 0.275, 0.5, 0.725, 0.95)     # of the curves: quantiles of the rows
OWN, ALONE = ("own_ahead", "own_behind"), "sdc_alone"
ROOM = ("room", "room_log", "room_free")
BENT = ("difference", "cutter_speed", "room_ahead")                                      # what the curves are of: the follower's speed less the cutter's, the cutter's, the room
CURVES = (*(f"{k}_{j}" for k in BENT for j in range(1, len(KNOTS))), "room_free")
CLASSES = tuple(f"class_{j}" for j in range(1, len(AT) + 1))
LANE_MODELS = {"nothing": (), "habit": ("habit",), "speeds": beside.PACE, "room": ROOM, "speeds_and_room": (*beside.PACE, *ROOM), "all": ("habit", *beside.PACE, *ROOM),
               "all_in_curves": ("habit", *CURVES)}                                      # of D5's model
MODELS = {"nothing": (), **{"own_lane" if k == "nothing" else k: (*OWN, *held) for k, held in LANE_MODELS.items()}, "habit_in_classes": (*OWN, *CLASSES),
          "apart": (*OWN, ALONE), "all_apart": (*OWN, *LANE_MODELS["all"], ALONE)}
READ = "all"
OF = {k: f"by_{k}" for k in LANE_MODELS if k != "nothing"}                               # the change that each of them makes
CHANGES = {name: (k, "own_lane") for k, name in {**OF, "habit_in_classes": "by_classes"}.items()}
ROWS = {"added": "beside", "by_place": "along_the_road"}                              # of womdcut.beside
RATIOS = ("lane", "beyond_the_lane", "sdc_vs_beside")                                 # of D5's model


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


def passes(at: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """row, drive, lane: every segment of another drive that passes the follower of a row of `at` (x, y, heading, frame, drive) as T of HELD wants it, its drive,
    and whether it does so in the lane of the follower (S). points: along(), with frame and drive."""
    def xyz(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([d["x"], d["y"], d["frame"].to_numpy(float) * 1e6])           # frames are 1,000 km apart

    out = [pd.DataFrame({"row": np.zeros(0, np.int64), "drive": np.zeros(0, np.int64), "lane": np.zeros(0, bool)})]
    if not len(points) or not len(at):
        return out[0]
    tree, where = cKDTree(xyz(points)), xyz(at)
    px, py, ph = (points[k].to_numpy(float) for k in ("x", "y", "heading"))
    pu, pd_ = (points[k].to_numpy(np.int64) for k in ("uid", "drive"))
    ax, ay, ah, ad = *(at[k].to_numpy(float) for k in ("x", "y", "heading")), at["drive"].to_numpy(np.int64)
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
        out.append(pd.DataFrame({"row": r[first], "drive": pd_[p[first]], "lane": aside[first] <= HALF}))
    return pd.concat(out, ignore_index=True)


def trips_of(p: pd.DataFrame, n: int, among: np.ndarray | None = None) -> np.ndarray:
    """[n, 2]: S and T of n rows from their passes(), or from those `among` them."""
    row, lane = (p[k].to_numpy() if among is None else p[k].to_numpy()[among] for k in ("row", "lane"))
    return np.column_stack([np.bincount(row, lane, n), np.bincount(row, minlength=n)]).astype(float)


def habit(trips: np.ndarray) -> np.ndarray:
    """From S and T in the last axis."""
    return np.log((trips[..., 0] + ONE) / (trips[..., 1] + LANES))


def pace(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """The columns beside.PACE of rows with the `speed` of the follower and that of the cutter, v_c."""
    faster = np.rint((x["speed"] - x["v_c"]).to_numpy(float).clip(-beside.FASTER, beside.FASTER) / beside.FINE) * beside.FINE
    return dict(zip(beside.PACE, (faster.clip(min=0.0), faster.clip(max=0.0), np.rint(x["v_c"].to_numpy(float)).clip(0, beside.OWN - 1)), strict=True))


def room_ahead(rows: pd.DataFrame, records: pd.DataFrame) -> np.ndarray:
    """m from the follower of each opportunity row to the vehicle ahead of it in its lane, at most beside.FAR: the cutter's gaps to both and its own length."""
    length = ar.tracked(rows, records, "cutter")["length"].to_numpy(float)
    return np.where(rows["has_lead"].to_numpy() == 1, (rows["lag_gap"] + rows["lead_gap"]).to_numpy(float) + length, beside.FAR).clip(max=beside.FAR)


def room(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """The columns ROOM of rows with the `gap` ahead of the follower (m)."""
    gap = x["gap"].to_numpy(float).clip(max=beside.FAR)
    return dict(zip(ROOM, (gap / 10, np.log(np.maximum(gap, 1.0)), (gap >= beside.FAR).astype(float)), strict=True))


def bent(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """BENT of rows with the `speed` and the `gap` of the follower and the speed of the cutter, v_c."""
    return dict(zip(BENT, ((x["speed"] - x["v_c"]).to_numpy(float).clip(-beside.FASTER, beside.FASTER), x["v_c"].to_numpy(float), x["gap"].to_numpy(float).clip(max=beside.FAR) / 10), strict=True))


def knots(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """The KNOTS of BENT, those of the room from the followers with a vehicle ahead."""
    of = bent(x)
    of["room_ahead"] = of["room_ahead"][of["room_ahead"] < beside.FAR / 10]
    return {k: np.unique(np.quantile(v, KNOTS)) if len(v) else np.zeros(0) for k, v in of.items()}


def curve(v: np.ndarray, at: np.ndarray) -> np.ndarray:
    """[n, len(KNOTS) - 1]: v and the bends of a cubic spline with the knots `at` that is straight beyond the first and the last of them. Fewer than three: v alone."""
    out = np.zeros((len(v), len(KNOTS) - 1))
    out[:, 0] = v
    if len(at) > 2:
        cube = np.clip(v[:, None] - at, 0.0, None) ** 3
        far = (at[-1] - at[:-2]) / (at[-1] - at[-2])
        out[:, 1:len(at) - 1] = (cube[:, :-2] - cube[:, [-2]] * far + cube[:, [-1]] * (far - 1.0)) / (at[-1] - at[0]) ** 2
    return out


def driven(x: pd.DataFrame, at: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The columns of how the follower drives at that instant: PACE, ROOM and CURVES (with the knots `at`)."""
    curves = {f"{k}_{j}": c for k, v in bent(x).items() for j, c in enumerate(curve(v, at[k]).T, 1)}
    return {**pace(x), **room(x), **curves}


class Trips:
    def __init__(self, near: dict, path: pd.DataFrame, table: pd.DataFrame, drive: pd.Series) -> None:
        x, points = pd.concat(near["rows"], ignore_index=True), along(path)
        self.path, self.known = path, pd.DataFrame({"frame": table.set_index("uid")["frame"], "drive": drive})       # by uid
        self.points = points.assign(**self.known.reindex(points["uid"]).reset_index(drop=True))
        place, trips, lon = lfl.places(x), trips_of(self.passed(x), len(x)), x["lon"].to_numpy(float)
        own = (place > 2) & (np.abs(x["lat"].to_numpy(float)) < rl.BESIDE_LAT)
        self.comparison = beside.Comparison({**near, "rows": [x]})
        now, self.knots = self.comparison.rows["now"].to_numpy(np.int64), knots(x)
        self.rows = self.comparison.rows.assign(
            drive=self.known["drive"].reindex(x["uid"]).to_numpy(), place=place, in_lane=trips[:, 0], on_road=trips[:, 1], habit=habit(trips),
            own_ahead=(own & (lon > 0)).astype(float), own_behind=(own & (lon < 0)).astype(float), sdc_alone=((place == 0) & ~np.isin(now, now[place == 1])).astype(float),
            **{k: (np.searchsorted(AT, habit(trips), side="right") == j).astype(float) for j, k in enumerate(CLASSES, 1)}, **driven(x, self.knots))

    def passed(self, rows: pd.DataFrame) -> pd.DataFrame:
        """passes() of the follower of each row (uid, step, lon, lat)."""
        return passes(places(rows, self.path).assign(**self.known.reindex(rows["uid"]).reset_index(drop=True)), self.points)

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
            out[name] = {k: level(r, j) for j, k in enumerate(names) if k == "sdc" or k in MODELS[name]}
            if ALONE in names:                                                             # the SDC where nobody is beside it, against followers elsewhere
                out[name]["sdc_where_nobody_is_beside_it"] = level(r, (0, names.index(ALONE)))
        for name, (a, b) in CHANGES.items():
            out[name] = {"sdc": change(fits[a][0], fits[b][0], 0, 0)}
            out[name] |= {k: change(fits[a][0], fits[b][0], fits[a][1].index(k), fits[b][1].index(k)) for k in OWN if k in fits[b][1]}
        return out

    def held(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The rows of D5's model (lane_match.frames, `together`, with the `speed` and the `gap` of the follower) with what is held."""
        return rows.assign(habit=habit(trips_of(self.passed(rows), len(rows))), **driven(rows, self.knots))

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
        return {"instants": int(x["now"].nunique()), "slope": level(r, 0),
                "share_of_the_sdc_by_class": [round(float(x["sdc"][there == j].mean()), 3) if (there == j).any() else None for j in range(len(AT) + 1)]}

    def remains(self, rows: str = "by_place", outcome: str = "attempts", draws: int = DRAWS, seed: int = 1) -> dict:
        """stays() for the SDC in `added` or `by_place`."""
        x, _, w = self.among(rows, outcome)
        plain, names = fit(x, w, MODELS["own_lane"])
        return stays(design(x, MODELS["own_lane"], names), plain["beta"], (0,), {"sdc": (0,)}, self.passed(x), x["now"].to_numpy(np.int64), draws, seed)["sdc"]

    def remains_in_the_lane(self, rows: pd.DataFrame, weigh: dict, outcome: str = "attempts", draws: int = DRAWS, seed: int = 1) -> dict:
        """The same for the three ratios of D5's model. rows: of held()."""
        r = lane_match.together(rows, weigh, lane_match.ALONG["ahead"], "map", outcome, models={"nothing": ()})["fits"]["nothing"]
        return stays(r["x"], r["beta"], (0, 1), {k: lane_match.OF_RATIO[k] for k in RATIOS}, self.passed(rows.loc[r["rows"]]), r["stratum"], draws, seed)


def stays(x: np.ndarray, beta: np.ndarray, none: tuple[int, ...], read: dict[str, tuple[int, ...]], p: pd.DataFrame, now: np.ndarray, draws: int, seed: int) -> dict:
    """How much of a liking for the lanes of the SDC the habit leaves in the ratios `read` (names -> the coefficients whose sum is the log): cut-ins simulated on
    the rows of a fit, x [rows, q] and its beta, by which the coefficients `none` are 0 but drivers like the lanes in which the SDC drives on some of the other
    trips: their log odds rise with the habit there, one for one. The habit that is held constant comes from the rest of them, and the trip of a row is in neither,
    so nothing of a trip is both in the liking and in the habit. The drives are divided anew DIVISIONS times, by PARTS: the share of them that gives the habit. For
    each part the mean of the logs over the draws with and without the habit held, and `share_that_stays`, with its standard error over the divisions.
    p: passes() of the rows; now [rows]: their instant; draws: sets of cut-ins for each division."""
    rng, n, out = np.random.default_rng(seed), len(x), {k: {} for k in read}
    base, (drives, of) = x @ np.where(np.isin(np.arange(x.shape[1]), none), 0.0, np.nan_to_num(beta)), np.unique(p["drive"].to_numpy(), return_inverse=True)
    i = np.argsort(now, kind="stable")
    first = np.flatnonzero(np.diff(now[i], prepend=now[i][:1] - 1))
    for part, name in PARTS.items():
        logs = np.zeros((DIVISIONS, 2, len(read)))
        for k in range(DIVISIONS):
            gives = (rng.random(len(drives)) < part)[of]
            known, liked = habit(trips_of(p, n, gives))[i], habit(trips_of(p, n, ~gives))[i]
            odds, held = np.exp(base[i] + liked), (x[i], np.column_stack([x[i], known]))
            total = np.cumsum(odds)
            for _ in range(draws):
                at = np.searchsorted(total, np.append(0.0, total[first[1:] - 1]) + rng.random(len(first)) * np.add.reduceat(odds, first))
                drawn = np.bincount(np.minimum(at, n - 1), minlength=n).astype(float)
                for m, z in enumerate(held):
                    b = clogit.fit(z, np.ones(n), drawn, now[i], now[i])["beta"]
                    logs[k, m] += [b[list(c)].sum() / draws for c in read.values()]
        for q, k in enumerate(read):
            without, with_it = logs[:, :, q].T
            rest = [(with_it.sum() - b) / (without.sum() - a) for a, b in zip(without, with_it, strict=True)]
            out[k][name] = {"draws": draws * DIVISIONS, "log_without_the_habit": round(float(without.mean()), 3), "log_with_it": round(float(with_it.mean()), 3),
                            "share_that_stays": round(float(with_it.sum() / without.sum()), 3), "se": round(math.sqrt((DIVISIONS - 1) * np.var(rest)), 3)}
    return out


def lane_models(rows: pd.DataFrame, weigh: dict, outcome: str) -> dict:
    """LANE_MODELS: D5's model of the lane (lane_match.together: the followers ahead of the SDC as well, lanes told by the map), its RATIOS and by how much the log
    of each changes with what is held. rows: of Trips.held(), with the unit of the standard errors; weigh: lane_match.curves by source."""
    r = lane_match.together(rows, weigh, lane_match.ALONG["ahead"], "map", outcome, models=LANE_MODELS)
    fits = r.pop("fits")
    r |= {name: {k: level(f, lane_match.OF_RATIO[k]) for k in RATIOS} for name, f in fits.items() if f is not None}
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


def moved(r: dict | None, k: int | tuple[int, ...]) -> np.ndarray | None:
    """How far coefficient k of a fit, or the sum of several, moves when each unit is left out (one Newton step). None where the fit has no such number."""
    k = np.atleast_1d(k)
    free = np.isfinite(np.diag(r["cov"])) if r is not None and r["converged"] else np.zeros(1 + k.max(), dtype=bool)
    if not free[k].all():
        return None
    return clogit.moves(r["score"], r["information"], np.arange(len(r["score"])))[0][:, (np.cumsum(free) - 1)[k]].sum(1)               # its columns are the free ones


def jackknife(off: np.ndarray) -> float:
    return float(np.sqrt((len(off) - 1) / len(off) * np.square(off).sum()))


def level(r: dict | None, k: int | tuple[int, ...]) -> dict:
    """Coefficient k of a fit, or the sum of several, as like_for_like has it, with the sandwich `se` of the results on file, and `se_jackknife`, the error that the
    changes have. With few cut-ins either is off by some percent; the reading takes the larger one."""
    off, k = moved(r, k), np.atleast_1d(k)
    if off is None:
        return {"log_odds_ratio": None}
    return {**lfl.ratio(float(r["beta"][k].sum()), math.sqrt(r["cov"][np.ix_(k, k)].sum())), "se_jackknife": jackknife(off)}


def change(a: dict | None, b: dict | None, i: int | tuple[int, ...], j: int | tuple[int, ...]) -> dict | None:
    """By how much coefficient i of the fit a, or the sum of several, is above coefficient j of the fit b, of the same rows and units."""
    off = moved(a, i), moved(b, j)
    if off[0] is None or off[1] is None:
        return None
    return {"log": float(a["beta"][np.atleast_1d(i)].sum() - b["beta"][np.atleast_1d(j)].sum()), "se": jackknife(off[0] - off[1])}


def case(over: list[dict], of: str = "sdc", model: str = READ) -> dict:
    """The reading of a model, from the results of models() or lane_models() with either standard error. `case`: a, the odds ratio is above 1 with what is held;
    b, otherwise, what is held lowers it; c, neither is shown. If it falls with the habit, case a must hold with this fall MORE times larger as well;
    `above_1_as_it_is`: whether it is above 1 without that. of: the ratio that is read."""
    rows = [(r[model].get(of), r[OF[model]].get(of), r["by_habit"].get(of)) for r in over]
    if any(r is None or r["log_odds_ratio"] is None or c is None or h is None for r, c, h in rows):
        return {"case": "c", "above_1_as_it_is": None}
    low = rows[0][0]["log_odds_ratio"] - 1.96 * max(r[k] for r, *_ in rows for k in ("se", "se_jackknife"))
    fall = MORE * min(0.0, rows[0][2]["log"]) if "habit" in LANE_MODELS[model] else 0.0
    high = rows[0][1]["log"] + 1.96 * max(c["se"] for _, c, _ in rows)
    return {"case": "a" if low + fall > 0 else "b" if high < 0 else "c", "above_1_as_it_is": bool(low > 0)}
