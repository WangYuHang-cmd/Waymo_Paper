"""Do drivers cut in ahead of the SDC, or into the lanes that it takes on every trip? And what is left at equal speeds? (post hoc, deviations D6 and V4)

The comparisons of followers that are recorded alike (womdcut.like_for_like) set the SDC against human followers at the same instant. These drive in
other lanes, and drivers may like the lane that the SDC keeps to, whoever drives in it. WOMD's vehicles pass the same streets on many trips, and
womdcut.streets gives a lane of the map one number in all segments that show it. So the lanes that the SDC takes on OTHER trips are known.

ROWS      those of womdcut.beside: near rows outside junctions of the SDC and of the human followers that drive with it, at the instants with a cut-in or
          an attempt ahead of one of them. `added`: the SDC and those beside it. `by_place`: all, with their place along the road.
HELD      what is held constant beside the bands of H1 (and the place):
            habit     how often the SDC is in the lane of the follower on other trips, log((S + 1) / (H + 1)): S counts the segments of other drives
                      (womdcut.drives) in which the SDC is in this lane while a human follower is beside it, H those in which a human follower is in this
                      lane beside the SDC. Places alone are counted, no cut-in. Whatever drivers like about the lanes themselves, whether they are
                      liked more where the SDC drives is told by this number alone, as with a propensity score: at equal habit the SDC is in one
                      lane rather than in its neighbour for reasons of the trip. The number is known with an error, so a part of such a liking stays
                      (remains()).
            own_lane  in `by_place` with the habit: a human follower farther along the road in the lane in which the SDC is now (by the distance across its
                      heading, as in D4's control). If the SDC draws drivers into its lane ahead of these followers too, this is not taken for the lane.
            speeds    the follower's less the cutter's, with one slope above 0 and one below, and the cutter's (womdcut.beside, SPEEDS HELD)
MODELS    `nothing`, `own_lane`, `habit` (with own_lane), `speeds` (with own_lane), `habit_and_speeds`
Each gives the odds ratio of the SDC against the human followers beside it and, for `by_place`, of a human follower in the SDC's lane against one in another
lane at the same place. The difference of the log of two models, fitted to the same rows, has the standard error of the one-step jackknife (clogit.moves).

    acc = {}
    for each part of whole scenarios:   collect(acc, rows, x)               beside womdcut.beside.collect(near, rows, x, ...)
    c = Trips(near, acc, lanes, drive, cluster)      lanes: streets.lane_table; drive: uid -> its drive; cluster: uid -> unit of the standard errors
        .models(rows, outcome)      MODELS, and the change that the habit and the speeds make
        .habits()                   how the SDC and those beside it are spread over the habit, and on how many other trips their lanes were seen
        .remains(draws)             how much of a liking for the SDC's lanes the habit leaves in the odds ratio: simulated cut-ins on the rows
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from womdcut import beside, clogit
from womdcut import like_for_like as lfl
from womdcut import record_loss as rl

ONE = 1.0                                                                            # segment, added to both numbers of the habit
MODELS = {"nothing": (), "own_lane": ("own_lane",), "habit": ("own_lane", "habit"), "speeds": ("own_lane", *beside.PACE),
          "habit_and_speeds": ("own_lane", "habit", *beside.PACE)}
CHANGES = {"by_habit": ("habit", "own_lane"), "by_speeds": ("speeds", "own_lane"), "by_both": ("habit_and_speeds", "own_lane")}
ROWS = {"added": "beside", "by_place": "along_the_road"}                              # of womdcut.beside


def collect(acc: dict, rows: pd.DataFrame, x: pd.DataFrame) -> None:
    """Add one part (whole scenarios): in which lanes the SDC and the human followers beside it are, at the instants with both. rows: opportunity rows; x: the
    same rows as like_for_like.collect takes them."""
    i = ((x["junction"] == 0) & (x["near"] == 1) & lfl.followers(x, "beside_sdc")).to_numpy()
    d = pd.DataFrame({"uid": x["uid"].to_numpy(np.int64)[i], "step": np.rint(x["t"].to_numpy(float)[i] * 10).astype(np.int64), "sdc": x["sdc"].to_numpy(np.int64)[i],
                      "lane": rows["lane_b"].to_numpy(np.int64)[i]})
    kinds = d.groupby(["uid", "step"])["sdc"]
    acc.setdefault("places", []).append(d.loc[(kinds.transform("max") == 1) & (kinds.transform("min") == 0), ["uid", "lane", "sdc"]].drop_duplicates())


def numbers(lanes: pd.DataFrame, uid: np.ndarray, lane: np.ndarray) -> np.ndarray:
    """The road_lane of each lane of a segment, -1 for one that has none: nothing is known of it from other trips."""
    known = lanes.drop_duplicates(["uid", "lane"]).set_index(["uid", "lane"])["road_lane"]
    return known.reindex(pd.MultiIndex.from_arrays([uid, lane]), fill_value=-1).to_numpy(np.int64)


def on_other_trips(places: pd.DataFrame, road: np.ndarray, drive: np.ndarray | None) -> np.ndarray:
    """[rows, 2]: in how many segments of other drives the SDC was in the lane `road`, and in how many a human follower beside it (drive None: of all drives).
    places: uid, road, drive, sdc."""
    def tally(keys: pd.Series, of: np.ndarray) -> np.ndarray:
        return keys.value_counts().reindex(of, fill_value=0).to_numpy(float)

    out, many = [], 1 + int(np.concatenate([places["drive"].to_numpy(np.int64), [0] if drive is None else drive]).max(initial=0))
    for v in (1, 0):
        q = places[(places["sdc"] == v) & (places["road"] >= 0)].drop_duplicates(["uid", "road"])
        own = 0.0 if drive is None else tally(q["road"] * many + q["drive"], road * many + drive)
        out.append((tally(q["road"], road) - own) * (road >= 0))
    return np.stack(out, axis=1)


def habit(trips: np.ndarray) -> np.ndarray:
    return np.log((trips[:, 0] + ONE) / (trips[:, 1] + ONE))


class Trips:
    def __init__(self, near: dict, acc: dict, lanes: pd.DataFrame, drive: pd.Series, cluster: pd.Series | None = None) -> None:
        places = pd.concat(acc["places"], ignore_index=True)
        self.places = places.assign(road=numbers(lanes, places["uid"].to_numpy(), places["lane"].to_numpy()), drive=drive.reindex(places["uid"]).to_numpy())
        x = pd.concat(near["rows"], ignore_index=True)
        road, of = numbers(lanes, x["uid"].to_numpy(), x["lane"].to_numpy()), drive.reindex(x["uid"]).to_numpy()
        trips = on_other_trips(self.places, road, of)
        faster = np.rint((x["speed"] - x["v_c"]).to_numpy(float).clip(-beside.FASTER, beside.FASTER) / beside.FINE) * beside.FINE
        place = lfl.places(x)
        self.comparison = beside.Comparison({**near, "rows": [x]}, cluster)
        self.rows = self.comparison.rows.assign(
            road=road, drive=of, place=place, sdc_there=trips[:, 0], human_there=trips[:, 1], habit=habit(trips),
            own_lane=((place > 2) & (np.abs(x["lat"].to_numpy(float)) < rl.BESIDE_LAT)).astype(float),
            **dict(zip(beside.PACE, (faster.clip(min=0.0), faster.clip(max=0.0), np.rint(x["v_c"].to_numpy(float)).clip(0, beside.OWN - 1)), strict=True)))

    def among(self, rows: str, outcome: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """The rows of the instants that tell of the outcome, as womdcut.beside takes them, and the events with and without their weights."""
        event, w, risk = self.comparison.outcomes[outcome]
        i = np.flatnonzero(risk & self.comparison.beside if ROWS[rows] == "beside" else risk)
        i = i[lfl.useful(self.rows["now"].to_numpy(np.int64)[i], self.rows["place"].to_numpy()[i], event[i])]
        return self.rows.iloc[i], event[i].astype(float), (event * w)[i]

    def models(self, rows: str, outcome: str) -> dict:
        x, events, weighted = self.among(rows, outcome)
        fits = {name: fit(x, weighted, held) for name, held in MODELS.items()}
        out = {"events": {k: int(events[m].sum()) for k, m in (("sdc", x["place"] == 0), ("human_beside_sdc", x["place"] == 1), ("human_elsewhere", x["place"] > 1))}}
        for name, (r, names) in fits.items():
            out[name] = {"sdc": lfl.coefficient(r), **{k: slope(r, j) for j, k in enumerate(names[1:], 1) if k in MODELS[name]}}
        for name, (a, b) in CHANGES.items():
            out[name] = {"sdc": change(fits[a][0], fits[b][0], 0, 0)}
        if "own_lane" in fits["habit"][1]:
            out["by_habit"]["own_lane"] = change(fits["habit"][0], fits["own_lane"][0], fits["habit"][1].index("own_lane"), fits["own_lane"][1].index("own_lane"))
        return out

    def habits(self) -> dict:
        x, out = self.rows, {"places": {"segments": int(self.places["uid"].nunique()), "lanes": int(self.places["road"].nunique())},
                             "rows_whose_lane_has_no_number": round(float((self.rows["road"] < 0).mean()), 4)}
        for name, i in (("sdc", x["place"] == 0), ("human_beside_sdc", x["place"] == 1), ("human_elsewhere", x["place"] > 1)):
            q = x[i.to_numpy()]
            seen = q["sdc_there"] + q["human_there"]
            out[name] = {"rows": len(q), "habit_mean": round(float(q["habit"].mean()), 3), "habit_sd": round(float(q["habit"].std()), 3),
                         "other_segments_median": float(seen.median()), "without_any": round(float((seen == 0).mean()), 4)}
        return out

    def remains(self, rows: str = "by_place", outcome: str = "attempts", draws: int = 60, single: float = 0.9, seed: int = 1) -> dict:
        """The odds ratio of the SDC with simulated cut-ins on which it has no effect, but drivers like the lanes in which it drives on trips of one half of
        the drives, and single lanes besides (a normal draw for each, standard deviation `single`). The rows and their habit are those of the other half,
        so nothing of a trip is both in the liking and in the habit. For either half in turn, the mean of the logs over the draws, with and without
        the habit."""
        x = self.among(rows, outcome)[0]
        half = pd.Series(np.random.default_rng(seed).integers(0, 2, self.places["drive"].max() + 1))
        rng, found = np.random.default_rng(seed + 1), {k: [] for k in ("own_lane", "habit")}
        plain = fit(x, self.among(rows, outcome)[2], MODELS["own_lane"])
        for h in (0, 1):
            here = x[(half.reindex(x["drive"]) == h).to_numpy()]
            there, others = (self.places[(half.reindex(self.places["drive"]) == v).to_numpy()] for v in (1 - h, h))
            z = habit(on_other_trips(there, here["road"].to_numpy(), None))
            here = here.assign(habit=habit(on_other_trips(others, here["road"].to_numpy(), here["drive"].to_numpy())))
            base = design(here, MODELS["own_lane"], plain[1])[:, 1:] @ np.nan_to_num(plain[0]["beta"][1:])          # the SDC as one beside it
            lane, now = np.unique(here["road"], return_inverse=True)[1], np.unique(here["now"], return_inverse=True)[1]
            order = np.argsort(now, kind="stable")
            first = np.flatnonzero(np.diff(now[order], prepend=-1))
            for _ in range(draws // 2):
                odds = np.exp(base + z + rng.normal(0.0, single, lane.max() + 1)[lane])[order]
                total = np.cumsum(odds)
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
    return ["sdc", *(k for k in held if k != "own_lane" or (there > 2).any()), *(f"place_{p}" for p in range(2, beside.PLACED) if (there == p).any())]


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


def case(over: list[dict], model: str) -> str:
    """The reading of a model, from the results of models() with either standard error: a, more cut-ins ahead of the SDC than what is held explains; b, what is
    held accounts for a part of the excess, and none is shown beyond it; c, undecided."""
    rows = [(r[model]["sdc"], r[f"by_{'both' if model == 'habit_and_speeds' else model}"]["sdc"]) for r in over]
    if any(r["log_odds_ratio"] is None or c is None for r, c in rows):
        return "c"
    low = rows[0][0]["log_odds_ratio"] - 1.96 * max(r["se"] for r, _ in rows)
    high = rows[0][1]["log"] + 1.96 * max(c["se"] for _, c in rows)
    return "a" if low > 0 else "b" if high < 0 else "c"
