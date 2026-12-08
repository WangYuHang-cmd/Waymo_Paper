"""Windows, segments and physical events.

WOMD's 9.1 s scenarios (91 steps) are overlapping windows cut from 20 s segments (~199 steps); Waymo gives
no identifier that links a window to its segment or to its sibling windows. An event detected on windows
is therefore detected several times. This module provides

window_from_segment   cut a window out of a longer ScenarioArrays (used to build test data and to compare
                      detectors on windows with detectors on segments);
link_by_fingerprint   recover, from per-step fingerprints (womdcut.fphash), which scenarios show the same
                      timeline and at which time offset;
dedup_events          collapse the repeated detections of one physical event.

Conventions
- Time is always a STEP INDEX at 10 Hz, never seconds. An `offset` is the step index, on the timeline of a
  reference scenario, of step 0 of another scenario: `t_ref = t + offset`.
- `uid` is the scenario key of womdcut.scenario.make_uid. Track references are INDICES into the track
  arrays (`sdc_track_index`, `ttp_index`) or object IDS (`objects_of_interest`, `cutter_id`, `lag_id`).

How link_by_fingerprint treats fingerprint values
- 0 means "no fingerprint at this step" (SDC invalid / no valid vehicle) and is ignored.
- UNIQUE values. A value that occurs at most once in every scenario that contains it pins the offset of
  each pair of scenarios that share it: one vote for `t_a - t_b`. Only these values vote.
- REPEATED values. A value that occurs two or more times inside at least one scenario (a stationary SDC
  gives the same position hash for many consecutive steps; a constant set of vehicles gives the same size
  hash) is compatible with several offsets. It is excluded from voting everywhere, also in the scenarios
  where it occurs once, because it is known not to identify a single instant. Pairs of scenarios that
  share at least `min_match` steps of such values and are not linked by other evidence are reported in
  `LinkResult.ambiguous`; they are never linked on that evidence.
- COMMON values. A value found in more than `max_scenarios_per_hash` distinct scenarios cannot be one
  instant of one segment (an instant is shown by its segment and by the few windows that cover it). It is
  dropped altogether and only counted in `LinkResult.stats["n_hash_common"]`. This bounds the number of
  scenario pairs generated per value, hence the total work.

Cost: one sort of all non-zero steps, then at most `max_scenarios_per_hash - 1` vectorised passes over the
sorted steps; memory is a small multiple of the concatenated fingerprint arrays.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import polars as pl

from womdcut.scenario import (
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    TYPE_VEHICLE,
    ScenarioArrays,
    split_uid,
    timestamp_flags,
)

__all__ = [
    "AmbiguousPair",
    "LinkContradiction",
    "LinkResult",
    "OffsetConflict",
    "RejectedPair",
    "dedup_events",
    "link_by_fingerprint",
    "window_from_segment",
]


# ---- windows ------------------------------------------------------------------------------------
def window_from_segment(
    seg: ScenarioArrays,
    start: int,
    length: int = 91,
    *,
    uid: int,
    scenario_id: str,
    current_time_index: int = 10,
) -> ScenarioArrays:
    """Time-slice `seg` to the steps `start .. start + length - 1` (step indices of `seg`, 10 Hz).

    - Tracks with no valid state inside the window are dropped; the remaining tracks keep their order.
      `sdc_track_index` and `ttp_index` (INDICES) are remapped; `sdc_track_index` becomes -1 if the SDC
      track is dropped, and tracks-to-predict entries whose track is dropped are removed together with
      their difficulty. `objects_of_interest` holds object IDS and is copied unchanged, so it may name
      objects that are no longer present.
    - `fp_sdc` and `fp_dims` are sliced, which equals recomputing them: a dropped track has no valid state
      in the window and so contributes to no fingerprint there.
    - `timestamps` are sliced and shifted to start at 0 s. `origin` is unchanged, so relative coordinates
      of the window and of the segment are directly comparable.
    - `map` is the SAME object as `seg.map` (not copied). Its traffic-signal rows therefore stay on the
      segment timeline: window step t corresponds to `map.sig_t == t + start`.
    - `flags`: FLAG_SDC_INVALID, FLAG_SDC_GAPS, FLAG_TS_IRREGULAR and FLAG_TS_DROPPED are recomputed for the
      window (FLAG_TS_IRREGULAR stays set when the segment had it without irregular timestamps, i.e. when its
      timestamps were synthesised); the other bits describe the source record and are inherited.
    - `split`, `shard`, `rec` are decoded from `uid` when it is a valid scenario key, otherwise inherited
      from `seg`.
    - `extra` is `{"segment_uid": seg.uid, "segment_start": start}`.

    Raises ValueError if the window does not lie inside `seg` or `current_time_index` is not a step of the
    window (pass it explicitly for windows of 10 steps or fewer).
    """
    n_steps, n_tracks = seg.n_steps, seg.n_tracks
    if length < 1 or start < 0 or start + length > n_steps:
        raise ValueError(f"window [{start}, {start + length}) does not fit in a scenario of {n_steps} steps")
    if not 0 <= current_time_index < length:
        raise ValueError(f"current_time_index {current_time_index} outside a window of {length} steps")
    stop = start + length

    keep = seg.valid[:, start:stop].any(axis=1)
    new_index = np.full(n_tracks, -1, dtype=np.int64)
    new_index[keep] = np.arange(int(keep.sum()))

    sdc = int(new_index[seg.sdc_track_index]) if 0 <= seg.sdc_track_index < n_tracks else -1

    ttp_old = np.asarray(seg.ttp_index, dtype=np.int64)
    ttp_dif = np.asarray(seg.ttp_difficulty)
    if ttp_old.shape != ttp_dif.shape:
        raise ValueError("ttp_index and ttp_difficulty differ in length")
    in_range = (ttp_old >= 0) & (ttp_old < n_tracks)
    ttp_new = np.full(ttp_old.shape, -1, dtype=np.int64)
    ttp_new[in_range] = new_index[ttp_old[in_range]]
    ttp_keep = ttp_new >= 0

    valid = seg.valid[keep, start:stop]
    object_type = seg.object_type[keep]

    ts_bits = FLAG_TS_IRREGULAR | FLAG_TS_DROPPED
    synthesised = int(seg.flags) & FLAG_TS_IRREGULAR & ~timestamp_flags(seg.timestamps)
    flags = int(seg.flags) & ~(FLAG_SDC_INVALID | FLAG_SDC_GAPS | ts_bits)
    flags |= timestamp_flags(seg.timestamps[start:stop]) | synthesised
    if sdc < 0 or object_type[sdc] != TYPE_VEHICLE:
        flags |= FLAG_SDC_INVALID
    if sdc >= 0 and not valid[sdc].all():
        flags |= FLAG_SDC_GAPS

    try:
        split, shard, rec = split_uid(uid)
    except KeyError:  # not a womdcut scenario key (e.g. a small integer in a test)
        split, shard, rec = seg.split, seg.shard, seg.rec

    return ScenarioArrays(
        uid=int(uid),
        scenario_id=scenario_id,
        split=split,
        shard=shard,
        rec=rec,
        timestamps=seg.timestamps[start:stop] - seg.timestamps[start],
        current_time_index=int(current_time_index),
        sdc_track_index=sdc,
        objects_of_interest=seg.objects_of_interest.copy(),
        ttp_index=ttp_new[ttp_keep].astype(np.int32),
        ttp_difficulty=ttp_dif[ttp_keep],
        origin=seg.origin.copy(),
        object_id=seg.object_id[keep],
        object_type=object_type,
        valid=valid,
        xyz=seg.xyz[keep, start:stop],
        size=seg.size[keep, start:stop],
        heading=seg.heading[keep, start:stop],
        vel=seg.vel[keep, start:stop],
        fp_sdc=seg.fp_sdc[start:stop].copy(),
        fp_dims=seg.fp_dims[start:stop].copy(),
        flags=flags,
        map=seg.map,
        extra={"segment_uid": seg.uid, "segment_start": int(start)},
    )


# ---- linking ------------------------------------------------------------------------------------
class OffsetConflict(NamedTuple):
    """A pair of scenarios whose shared unique fingerprints vote for more than one time offset."""

    uid_a: int       # smaller uid
    uid_b: int       # larger uid
    offset: int      # majority offset: step index on uid_a's timeline of uid_b's step 0
    n_match: int     # votes (steps) for `offset`
    offset_alt: int  # runner-up offset
    n_alt: int       # votes for `offset_alt`
    n_offsets: int   # number of distinct offsets with at least one vote
    n_total: int     # votes over all offsets
    linked: bool     # True if the pair was accepted as a link all the same (n_match >= min_match > n_alt)


class LinkContradiction(NamedTuple):
    """An accepted pairwise link that disagrees with the offsets propagated through stronger links."""

    uid_a: int        # smaller uid
    uid_b: int        # larger uid
    offset_link: int  # step index on uid_a's timeline of uid_b's step 0 according to this link
    offset_tree: int  # the same quantity according to the propagated offsets (the one that was kept)
    n_match: int      # votes of this link


class RejectedPair(NamedTuple):
    """Two scenarios of DIFFERENT groups that share unique fingerprints, but not enough to be linked."""

    uid_a: int    # smaller uid
    uid_b: int    # larger uid
    offset: int   # majority offset: step index on uid_a's timeline of uid_b's step 0
    n_match: int  # votes for `offset`
    n_total: int  # votes over all offsets


class AmbiguousPair(NamedTuple):
    """Two scenarios of DIFFERENT groups that share repeated fingerprint values (offset not identifiable)."""

    uid_a: int     # smaller uid
    uid_b: int     # larger uid
    n_shared: int  # sum over the shared repeated values of min(occurrences in a, occurrences in b); >= min_match


@dataclass
class LinkResult:
    """Outcome of link_by_fingerprint. Every dict has one entry per input uid.

    A group is a set of scenarios that show one timeline. Its representative is an anchor uid if the group
    contains one (the smallest, if several), otherwise the smallest uid. Event times are moved to the
    representative's timeline with `t_seg = t + offset[uid]`; offsets can be negative or exceed the
    representative's length when the group has no anchor or was linked through a chain of windows.

    `stats` counts: n_scenarios; n_steps (non-zero fingerprints); n_hash_values (distinct values);
    n_hash_shared (values found in >= 2 scenarios); n_hash_repeated (values excluded from voting because
    they repeat inside a scenario); n_hash_common (values dropped for being in too many scenarios); n_votes
    (pair votes cast, the measure of work); n_pairs (scenario pairs with at least one vote); n_links
    (accepted pairs); n_pairs_off_tree (unaccepted pairs inside one group whose majority offset differs
    from the propagated one: stray matches, harmless but worth a look if numerous); n_groups (singletons
    included); n_linked (scenarios that are not their own representative).
    """

    segment_uid: dict[int, int]  # uid -> uid of the representative of its group (itself if unlinked)
    offset: dict[int, int]       # uid -> step index, on the representative's timeline, of this scenario's step 0
    n_match: dict[int, int]      # uid -> weakest link (in agreeing steps) on the strongest chain of accepted
    #                              links to the representative; >= min_match; 0 for a representative
    n_direct: dict[int, int]     # uid -> steps whose unique fingerprint equals the representative's at `offset`;
    #                              0 for a representative and for a scenario linked only through other scenarios
    conflicts: list[OffsetConflict] = field(default_factory=list)
    contradictions: list[LinkContradiction] = field(default_factory=list)
    rejected: list[RejectedPair] = field(default_factory=list)
    ambiguous: list[AmbiguousPair] = field(default_factory=list)
    anchor_merges: list[tuple[int, ...]] = field(default_factory=list)  # anchor uids of each group holding > 1 anchor
    stats: dict[str, int] = field(default_factory=dict)

    def groups(self) -> dict[int, list[int]]:
        """Representative uid -> sorted uids of its group (singletons included)."""
        out: dict[int, list[int]] = {}
        for uid in sorted(self.segment_uid):
            out.setdefault(self.segment_uid[uid], []).append(uid)
        return out

    def to_polars(self) -> pl.DataFrame:
        """One row per uid (ascending): uid, segment_uid, offset, n_match, n_direct."""
        uids = sorted(self.segment_uid)
        return pl.DataFrame(
            {
                "uid": pl.Series(uids, dtype=pl.Int64),
                "segment_uid": pl.Series([self.segment_uid[u] for u in uids], dtype=pl.Int64),
                "offset": pl.Series([self.offset[u] for u in uids], dtype=pl.Int32),
                "n_match": pl.Series([self.n_match[u] for u in uids], dtype=pl.Int32),
                "n_direct": pl.Series([self.n_direct[u] for u in uids], dtype=pl.Int32),
            }
        )


_STAT_KEYS = (
    "n_scenarios", "n_steps", "n_hash_values", "n_hash_shared", "n_hash_repeated", "n_hash_common",
    "n_votes", "n_pairs", "n_links", "n_pairs_off_tree", "n_groups", "n_linked",
)


def _sum_by_key(keys: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct keys (ascending) and the summed weight of each."""
    if keys.size == 0:
        return keys, weights
    order = np.argsort(keys, kind="stable")
    k, w = keys[order], weights[order]
    first = np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))
    return k[first], np.add.reduceat(w, first)


class _KeyCounter:
    """Sums int64 weights per int64 key over many batches, in memory proportional to the distinct keys."""

    def __init__(self, limit: int = 1 << 22) -> None:
        self._keys: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []
        self._pending = 0
        self._limit = limit

    def add(self, keys: np.ndarray, weights: np.ndarray | None = None) -> None:
        if weights is None:
            k, w = np.unique(keys, return_counts=True)
        else:
            k, w = _sum_by_key(keys, weights)
        self._keys.append(k)
        self._weights.append(w.astype(np.int64, copy=False))
        self._pending += k.size
        if self._pending > self._limit:
            self._compact()
            self._limit = max(self._limit, 2 * self._pending)  # keeps the total compaction work linear

    def _compact(self) -> None:
        k, w = _sum_by_key(np.concatenate(self._keys), np.concatenate(self._weights))
        self._keys, self._weights, self._pending = [k], [w], k.size

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._keys:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self._compact()
        return self._keys[0], self._weights[0]


def _equal_pairs(g: np.ndarray, chunk: int = 1 << 20) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield index arrays (i, j), i < j, covering every pair of positions with g[i] == g[j] exactly once.

    `g` must be sorted. Position i is paired with i + 1, i + 2, ... in successive passes, so the number of
    passes over a chunk is the size of its largest run of equal values minus one.
    """
    n = g.size
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        r = 1
        while lo + r < n:
            m = min(hi, n - r)
            i = lo + np.flatnonzero(g[lo:m] == g[lo + r:m + r])
            if i.size == 0:
                break
            yield i, i + r
            r += 1


def _records(kind: type, *columns: np.ndarray) -> list:
    """One `kind` named tuple per row of the parallel arrays `columns`, holding Python scalars."""
    return [kind(*row) for row in zip(*(c.tolist() for c in columns), strict=True)]


def _spanning_forest(n_scen: int, la: np.ndarray, lb: np.ndarray, lw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Union-find over the links (la[k], lb[k]) taken in order of decreasing weight lw[k].

    Returns (tree, root): tree[k] is True for the links that joined two components (they form a
    maximum-weight spanning forest); root[i] is a component label for scenario index i.
    """
    parent = list(range(n_scen))
    size = [1] * n_scen

    def find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    tree = np.zeros(la.size, dtype=bool)
    order = np.lexsort((lb, la, -lw))
    a_l, b_l = la.tolist(), lb.tolist()
    for k in order.tolist():
        ra, rb = find(a_l[k]), find(b_l[k])
        if ra == rb:
            continue
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]
        tree[k] = True

    root = np.arange(n_scen, dtype=np.int64)
    for x in np.unique(np.concatenate((la, lb))).tolist():
        root[x] = find(x)
    return tree, root


def _propagate(
    n_scen: int, ta: np.ndarray, tb: np.ndarray, td: np.ndarray, tw: np.ndarray, reps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Walk the spanning forest from each representative.

    Tree edge k says: step 0 of scenario tb[k] is step td[k] of scenario ta[k] (weight tw[k]).
    Returns (pos, weakest): pos[i] is the step index of scenario i's step 0 on its representative's
    timeline; weakest[i] is the smallest edge weight on the tree path to the representative (0 for a
    representative).
    """
    pos = np.zeros(n_scen, dtype=np.int64)
    weakest = np.zeros(n_scen, dtype=np.int64)
    if ta.size == 0:
        return pos, weakest
    src = np.concatenate((ta, tb))
    order = np.argsort(src, kind="stable")
    dst = np.concatenate((tb, ta))[order].tolist()
    off = np.concatenate((td, -td))[order].tolist()
    wgt = np.concatenate((tw, tw))[order].tolist()
    ptr = np.concatenate(([0], np.cumsum(np.bincount(src, minlength=n_scen)))).tolist()

    seen = bytearray(n_scen)
    no_limit = int(tw.max()) + 1
    for r in reps.tolist():
        if ptr[r] == ptr[r + 1]:
            continue
        seen[r] = 1
        stack = [(r, 0, no_limit)]
        while stack:
            x, px, wx = stack.pop()
            for e in range(ptr[x], ptr[x + 1]):
                y = dst[e]
                if seen[y]:
                    continue
                seen[y] = 1
                py, wy = px + off[e], min(wx, wgt[e])
                pos[y], weakest[y] = py, wy
                stack.append((y, py, wy))
    return pos, weakest


def link_by_fingerprint(
    fps: Mapping[int, np.ndarray],
    *,
    anchors: set[int] | None = None,
    min_match: int = 20,
    max_scenarios_per_hash: int = 32,
) -> LinkResult:
    """Group scenarios that share runs of identical non-zero fingerprints at a constant time offset.

    fps       uid -> uint64 [T_uid] fingerprint per step (`ScenarioArrays.fp_sdc` or `.fp_dims`); 0 = none.
              Lengths may differ between scenarios. The result does not depend on the dict order.
    anchors   uids that must be chosen as representatives when present in a group (the 20 s segments).
              Uids not in `fps` are ignored.
    min_match a pair of scenarios is linked only if at least this many steps carry a unique fingerprint
              value (see the module docstring) common to both AND agree on one single offset. Steps with
              repeated values never count, so a window that is stationary except for fewer than min_match
              steps stays unlinked; it then appears in `rejected` (with the offset its few unique steps
              vote for) and in `ambiguous`.
    max_scenarios_per_hash
              values present in more distinct scenarios than this are discarded as uninformative.
              An instant belongs to one segment and to the windows covering it (at most 1 + 7 in the
              training split), so the default leaves a wide margin; raise it only if many copies of the
              same data are linked at once.

    Method
    1. Inverted index: all non-zero (value, scenario, step) triples are sorted by value. Values are
       classified as unique / repeated / common as described in the module docstring.
    2. Every pair of scenarios sharing a unique value casts one vote for the offset `t_a - t_b`.
    3. Per pair, the majority offset is accepted as a link if it has >= min_match votes and no other
       offset reaches min_match. Pairs with votes on several offsets go to `conflicts` (linked or not).
    4. Union-find over the accepted links, strongest first; offsets are propagated from the representative
       along the resulting spanning forest. An accepted link that closes a cycle with an inconsistent
       offset goes to `contradictions`; the offsets of the stronger links are kept.
    5. Pairs that end in different groups although they share unique values go to `rejected`; pairs in
       different groups sharing >= min_match steps of repeated values go to `ambiguous`.

    fp_sdc versus fp_dims. fp_sdc hashes the raw SDC position, so a match means same instant AND same global
    frame; unrelated scenarios should share no value at all, and a few matching unique steps are already
    strong evidence (a smaller min_match is defensible for a second pass over `rejected` pairs). fp_dims
    hashes the multiset of vehicle box sizes, which survives translation and rotation of the frame but is
    weaker: the same multiset recurs whenever box sizes are constant in time and the set of valid vehicles
    does not change (such steps are "repeated" and cannot vote), a multiset that comes back after a vehicle
    flickers out and in can be seen once each by two windows and then votes for a wrong offset, scenes with
    a single vehicle give the same value in many unrelated scenarios ("common"), and a window whose track
    list differs from its segment's does not match at all. Use fp_dims as a second pass for scenarios that
    fp_sdc leaves unlinked, keep min_match high, and inspect `conflicts`, `rejected` and `ambiguous`.
    """
    if min_match < 1:
        raise ValueError("min_match must be >= 1")
    if max_scenarios_per_hash < 2:
        raise ValueError("max_scenarios_per_hash must be >= 2")

    items = sorted(((int(u), np.asarray(a)) for u, a in fps.items()), key=lambda kv: kv[0])
    n_scen = len(items)
    for u, a in items:
        if a.ndim != 1 or a.dtype.kind not in "ui":
            raise TypeError(f"fingerprints of uid {u} must be a 1-D integer array, got {a.dtype} with shape {a.shape}")
    stats = dict.fromkeys(_STAT_KEYS, 0)
    if n_scen == 0:
        return LinkResult(segment_uid={}, offset={}, n_match={}, n_direct={}, stats=stats)
    uids = np.fromiter((u for u, _ in items), dtype=np.int64, count=n_scen)
    if n_scen > 1 and bool((np.diff(uids) == 0).any()):
        raise ValueError("duplicate uid in fps")
    lens = np.fromiter((a.size for _, a in items), dtype=np.int64, count=n_scen)
    d_max = max(int(lens.max()) - 1, 0)                     # largest possible |t_a - t_b|
    width = 2 * d_max + 1
    if n_scen * n_scen * width >= 1 << 63:
        raise ValueError("too many scenarios for the 64-bit (pair, offset) key")

    # -- 1. inverted index: steps sorted by fingerprint value; ties keep (scenario index, step) order
    h = np.concatenate([a.astype(np.uint64, copy=False) for _, a in items])
    sid = np.repeat(np.arange(n_scen, dtype=np.int32), lens)
    t = (np.arange(h.size, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)).astype(np.int32)
    nonzero = h != 0
    h, sid, t = h[nonzero], sid[nonzero], t[nonzero]
    order = np.argsort(h, kind="stable")
    h, sid, t = h[order], sid[order], t[order]
    del nonzero, order
    n = h.size

    votes = _KeyCounter()      # key (a * n_scen + b) * width + (t_a - t_b + d_max), a < b scenario indices
    repeats = _KeyCounter()    # key a * n_scen + b
    stats.update(n_scenarios=n_scen, n_steps=int(n))
    if n:
        new_value = np.concatenate(([True], h[1:] != h[:-1]))
        gid = np.cumsum(new_value, dtype=np.int32 if n < 1 << 31 else np.int64) - 1  # value group of each step
        del h
        n_grp = int(gid[-1]) + 1
        again = np.concatenate(([False], ~new_value[1:] & (sid[1:] == sid[:-1])))  # same value, same scenario
        grp_repeated = np.zeros(n_grp, dtype=bool)
        grp_repeated[gid[again]] = True
        grp_nscen = np.bincount(gid[~again], minlength=n_grp)  # distinct scenarios holding the value
        grp_common = grp_nscen > max_scenarios_per_hash
        grp_usable = (grp_nscen >= 2) & ~grp_common
        stats.update(
            n_hash_values=n_grp,
            n_hash_shared=int((grp_nscen >= 2).sum()),
            n_hash_repeated=int((grp_repeated & ~grp_common).sum()),
            n_hash_common=int(grp_common.sum()),
        )

        # -- 2. votes from unique values: inside a group every scenario occurs once, in ascending index
        sel = (grp_usable & ~grp_repeated)[gid]
        gv, sv, tv = gid[sel], sid[sel].astype(np.int64), t[sel].astype(np.int64)
        for i, j in _equal_pairs(gv):
            votes.add((sv[i] * n_scen + sv[j]) * width + (tv[i] - tv[j] + d_max))

        # repeated values: one entry per (value, scenario) with its number of occurrences
        sel = (grp_usable & grp_repeated)[gid]
        gr, sr = gid[sel], sid[sel].astype(np.int64)
        if gr.size:
            first = np.flatnonzero(np.concatenate(([True], (gr[1:] != gr[:-1]) | (sr[1:] != sr[:-1]))))
            occ = np.diff(np.append(first, gr.size))
            gr, sr = gr[first], sr[first]
            for i, j in _equal_pairs(gr):
                repeats.add(sr[i] * n_scen + sr[j], np.minimum(occ[i], occ[j]))

    # -- 3. per pair: majority offset, runner-up, acceptance
    keys, counts = votes.result()
    pair, d = keys // width, keys % width - d_max
    order = np.lexsort((d, -counts, pair))                    # pair, then most votes first
    pair_s, d_s, c_s = pair[order], d[order], counts[order]
    if pair_s.size:
        first = np.flatnonzero(np.concatenate(([True], pair_s[1:] != pair_s[:-1])))
        n_off = np.diff(np.append(first, pair_s.size))
        second = np.minimum(first + 1, pair_s.size - 1)
        p_a, p_b = pair_s[first] // n_scen, pair_s[first] % n_scen
        p_d, p_n = d_s[first], c_s[first]
        p_d2, p_n2 = np.where(n_off > 1, d_s[second], 0), np.where(n_off > 1, c_s[second], 0)
        p_total = np.add.reduceat(c_s, first)
    else:
        n_off = p_a = p_b = p_d = p_n = p_d2 = p_n2 = p_total = np.zeros(0, dtype=np.int64)
    accepted = (p_n >= min_match) & (p_n2 < min_match)
    la, lb, ld, lw = p_a[accepted], p_b[accepted], p_d[accepted], p_n[accepted]

    # -- 4. groups, representatives, offsets
    tree, root = _spanning_forest(n_scen, la, lb, lw)
    idx = np.arange(n_scen, dtype=np.int64)
    rep_of_root = np.full(n_scen, n_scen, dtype=np.int64)
    np.minimum.at(rep_of_root, root, idx)                     # smallest uid of the group
    is_anchor = np.isin(uids, np.fromiter(anchors, dtype=np.int64)) if anchors else np.zeros(n_scen, dtype=bool)
    anchor_merges: list[tuple[int, ...]] = []
    if is_anchor.any():
        anchor_rep = np.full(n_scen, n_scen, dtype=np.int64)
        np.minimum.at(anchor_rep, root[is_anchor], idx[is_anchor])
        rep_of_root = np.where(anchor_rep < n_scen, anchor_rep, rep_of_root)
        ai = idx[is_anchor]
        ai = ai[np.argsort(root[ai], kind="stable")]          # anchors grouped by component, ascending uid inside
        cut = np.flatnonzero(np.concatenate(([True], root[ai][1:] != root[ai][:-1], [True])))
        anchor_merges = [
            tuple(uids[ai[s:e]].tolist()) for s, e in zip(cut[:-1].tolist(), cut[1:].tolist(), strict=True) if e - s > 1
        ]
    rep = rep_of_root[root]
    pos, weakest = _propagate(n_scen, la[tree], lb[tree], ld[tree], lw[tree], np.unique(rep))

    implied = pos[p_b] - pos[p_a]                             # offset of b on a's timeline according to the forest
    same_group = root[p_a] == root[p_b]
    bad = np.flatnonzero(accepted & (implied != p_d))
    contradictions = _records(LinkContradiction, uids[p_a[bad]], uids[p_b[bad]], p_d[bad], implied[bad], p_n[bad])

    # steps on which a scenario and its representative directly agree at the final offset
    n_direct = np.zeros(n_scen, dtype=np.int64)
    member = np.flatnonzero(rep != idx)
    if member.size:
        r = rep[member]
        a, b = np.minimum(member, r), np.maximum(member, r)
        dd = np.where(member > r, pos[member], -pos[member])  # step of b's step 0 on a's timeline
        ok = np.abs(dd) <= d_max
        want = (a[ok] * n_scen + b[ok]) * width + (dd[ok] + d_max)
        at = np.minimum(np.searchsorted(keys, want), keys.size - 1)
        n_direct[member[ok]] = np.where(keys[at] == want, counts[at], 0)

    # -- 5. reports
    multi = np.flatnonzero(n_off > 1)
    conflicts = _records(
        OffsetConflict, uids[p_a[multi]], uids[p_b[multi]], p_d[multi], p_n[multi], p_d2[multi], p_n2[multi],
        n_off[multi], p_total[multi], accepted[multi],
    )
    rej = np.flatnonzero(~accepted & ~same_group)
    rejected = _records(RejectedPair, uids[p_a[rej]], uids[p_b[rej]], p_d[rej], p_n[rej], p_total[rej])
    r_key, r_n = repeats.result()
    r_a, r_b = r_key // n_scen, r_key % n_scen
    amb = np.flatnonzero((r_n >= min_match) & (root[r_a] != root[r_b]))
    ambiguous = _records(AmbiguousPair, uids[r_a[amb]], uids[r_b[amb]], r_n[amb])

    stats.update(
        n_votes=int(counts.sum()),
        n_pairs=int(p_a.size),
        n_links=int(la.size),
        n_pairs_off_tree=int((~accepted & same_group & (implied != p_d)).sum()),
        n_groups=int(np.unique(rep).size),
        n_linked=int(member.size),
    )
    uid_l = uids.tolist()
    return LinkResult(
        segment_uid=dict(zip(uid_l, uids[rep].tolist(), strict=True)),
        offset=dict(zip(uid_l, pos.tolist(), strict=True)),
        n_match=dict(zip(uid_l, weakest.tolist(), strict=True)),
        n_direct=dict(zip(uid_l, n_direct.tolist(), strict=True)),
        conflicts=conflicts,
        contradictions=contradictions,
        rejected=rejected,
        ambiguous=ambiguous,
        anchor_merges=anchor_merges,
        stats=stats,
    )


# ---- events -------------------------------------------------------------------------------------
_PAIR_COLS = ("segment_uid", "cutter_id", "lag_id")
_EVENT_COLS = (*_PAIR_COLS, "t_seg", "centrality")
_OUT_COLS = ("phys_event_key", "dup_count", "is_canonical")


def dedup_events(df: pl.DataFrame, *, time_tol: int = 5, max_span: int | None = None) -> pl.DataFrame:
    """Mark the repeated detections of one physical event.

    Input columns (others are passed through; row order is preserved)
      segment_uid  representative scenario uid (LinkResult.segment_uid)
      t_seg        event time as a step index on the segment timeline (window step + LinkResult.offset)
      cutter_id    object ID of the vehicle changing lane
      lag_id       object ID of the vehicle it cuts in front of (nulls form one group)
      centrality   smaller = event closer to the middle of the window that produced the row

    Added columns (existing columns of these names are replaced)
      phys_event_key  str "segment_uid:cutter_id:lag_id:t" with t the t_seg of the canonical row; equal for
                      all rows of one physical event, independent of the row order of `df`
      dup_count       UInt32, number of rows of the physical event (1 = detected once)
      is_canonical    True on exactly one row per physical event: smallest centrality (null/NaN last), then
                      smallest t_seg, then first in `df`

    Grouping rule. Rows are compared only within the same (segment_uid, cutter_id, lag_id), in order of
    t_seg. Two rows whose t_seg differ by at most `time_tol` steps are the same physical event, and this is
    applied transitively (100, 104, 108 with time_tol 5 is one event). To keep a long chain of detections
    from merging clearly distinct events, one physical event may span at most `max_span` steps (default
    2 * time_tol: all its rows lie within time_tol of a common instant). A chain longer than that is cut
    greedily from its earliest row, which yields the smallest number of events compatible with the span
    limit. So a new event starts at a row when it is more than `time_tol` after the previous row, or more
    than `max_span` after the first row of the current event. A cut chain can be recognised afterwards: two
    events of one pair have rows no more than `time_tol` apart.
    """
    missing = [c for c in _EVENT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"dedup_events: missing columns {missing}")
    if time_tol < 0:
        raise ValueError("time_tol must be >= 0")
    span = 2 * time_tol if max_span is None else max_span
    if span < time_tol:
        raise ValueError("max_span must be >= time_tol")
    df = df.drop([c for c in _OUT_COLS if c in df.columns])
    n = df.height
    if n == 0:
        return df.with_columns(
            pl.Series("phys_event_key", [], dtype=pl.String),
            pl.Series("dup_count", [], dtype=pl.UInt32),
            pl.Series("is_canonical", [], dtype=pl.Boolean),
        )
    if df["t_seg"].null_count():
        raise ValueError("dedup_events: t_seg contains nulls")
    if not df["t_seg"].dtype.is_numeric():
        raise TypeError("dedup_events: t_seg must be numeric")

    work = df.select(_EVENT_COLS).with_row_index("_row").sort([*_PAIR_COLS, "t_seg", "_row"])
    row = work["_row"].to_numpy().astype(np.int64)
    t = work["t_seg"].to_numpy()
    t = t.astype(np.int64) if t.dtype.kind in "iu" else t.astype(np.float64)

    # a row starts a new event if the pair changes or the gap to the previous row exceeds time_tol
    new_pair = work.select(
        pl.any_horizontal([pl.col(c).ne_missing(pl.col(c).shift(1)) for c in _PAIR_COLS]).alias("x")
    )["x"].to_numpy()
    start = np.array(new_pair, dtype=bool)
    start[0] = True
    start[1:] |= (t[1:] - t[:-1]) > time_tol

    # chains longer than the span limit are cut greedily from their first row (rare; plain loop)
    first = np.flatnonzero(start)
    last = np.append(first[1:], n) - 1
    too_long = np.flatnonzero(t[last] - t[first] > span)
    for s, e in zip(first[too_long].tolist(), last[too_long].tolist(), strict=True):
        t0 = t[s]
        for j, tj in enumerate(t[s + 1:e + 1].tolist(), start=s + 1):
            if tj - t0 > span:
                start[j] = True
                t0 = tj
    ev = np.cumsum(start) - 1                                  # event index of each sorted row

    cen = work["centrality"].cast(pl.Float64).fill_nan(None).fill_null(float("inf")).to_numpy()
    order = np.lexsort((row, t, cen, ev))                      # event, then best candidate first
    ev_o = ev[order]
    canon = order[np.concatenate(([True], ev_o[1:] != ev_o[:-1]))]  # sorted-row index of each event's canonical row
    is_canon = np.zeros(n, dtype=bool)
    is_canon[canon] = True
    key_of_row = work.select(
        pl.concat_str([pl.col(c).cast(pl.String).fill_null("") for c in (*_PAIR_COLS, "t_seg")], separator=":")
    ).to_series()

    back = np.empty(n, dtype=np.int64)                         # sorted-row index of each input row
    back[row] = np.arange(n)
    ev_in = ev[back]
    return df.with_columns(
        key_of_row.gather(canon[ev_in]).alias("phys_event_key"),
        pl.Series("dup_count", np.bincount(ev)[ev_in], dtype=pl.UInt32),
        pl.Series("is_canonical", is_canon[back]),
    )
