"""Stitch the 9.1 s windows of WOMD's validation split back into pseudo-segments (analysis plan, section 9).

The validation split holds windows of 91 steps at 10 Hz cut from 20 s segments, three per segment, starting at steps
0, 50 and 94 of the segment (windows 1, 2 and 3); Waymo gives no key that links them. A lane change in the time two
windows share would be detected twice, and the mined pair (`objects_of_interest`) is listed only by the middle window.
This module finds the sibling windows from the per-step fingerprints of womdcut.fphash and stitches each group into
ONE pseudo-segment of the store split `validation_seg` (womdcut.paths.DERIVED_SPLITS), on which the event and
opportunity builders run unchanged.

    links_path()                        the link table: womdcut.events.default_root() / "links" / "validation.parquet"
    read_windows(split, root)           per window: uid, part, scenario_id, lists_ooi, fp_sdc, fp_dims
    groups(windows, root)               sibling groups, roles and anchors -> (table, report)           rules G1-G5
    stitch_windows(windows, offsets, roles)   one group -> (pseudo-segment, QA counts)               rules S1-S12

Conventions of womdcut.segments: time is a STEP index at 10 Hz; an `offset` is the step, on a group's timeline, of a
window's step 0 (earliest member at 0); `uid` is womdcut.scenario.make_uid; `sdc_track_index` is an INDEX, object ids
are IDS. The rules rest on the structure of the validation split (2026-12-17): true siblings are exact copies at the
steps they share (object ids, validity, positions within 1e-5 m, sizes, headings, velocities, the SDC's object id)
except that each window has its own integer `origin`, timestamps rebased to 0, track order, sdc_track_index,
tracks_to_predict and window-relative traffic-signal steps, and that only the middle window lists objects_of_interest
(about 3% of middle windows list none, G5). The rules also cover what a copy may lack: a track whose object id
changes between siblings (linked by position, S4) and a track present in one sibling only (kept where its window owns
the steps, S5). Different segments of one drive can cover the same instants: their SDC pose is bit-identical there,
so fp_sdc links them, while boxes and maps differ and object ids mostly differ (in 8 of the 3,453 cross-segment
window pairs, i.e. pairs of windows of different groups with direct fp_sdc votes (G3), 53-77% of the tracks keep id
and position; in 8 others the SDC keeps its object id; 2,722 of the 3,453 are fp_sdc links). They must never be
stitched together: the rescue (G3) requires RESCUE_SHARE (90%) copied tracks AND the same SDC object id, so none is
merged.

Grouping (groups)
G1  Candidate groups: womdcut.segments.link_by_fingerprint on fp_dims, min_match MIN_MATCH (20). The windows are
    linked on fp_sdc as well (same min_match), but only the groups of that linking, the fp_sdc components, are used.
    Two windows agree on fp_sdc at relative offset d (the step 0 of the second d steps after the step 0 of the first)
    when at least MIN_MATCH of the steps they share at d carry equal non-zero fp_sdc values and no shared step carries
    two different non-zero values. Only the pair's own values count: the offsets that link_by_fingerprint propagates
    along its spanning forest can run through windows of another segment of the drive whose steps are shifted
    against theirs by a step or two at some instants, and then misplace true siblings.
G2  A candidate group is accepted when its layout (offsets minus the smallest, ascending) is one of LAYOUTS:
    (0, 50, 94), (0, 50), (0, 44) or (0,), and every two members that overlap in time agree on fp_sdc at the relative
    offset fp_dims gives them. A group that fails is dropped whole, with drop_reason 'pattern' or 'fp_sdc
    disagrees'; splitting it into singletons would count its overlaps twice.
G3  Rescue. An fp_sdc link is a pair of windows u, v of different candidate groups in one fp_sdc component whose
    direct votes (every non-zero fp_sdc value found exactly once in each of the two votes for its step in u minus its
    step in v) have a single most frequent offset d, at which u and v agree on fp_sdc (G1). Two accepted groups
    (singletons included) are merged when an fp_sdc link between a window u of one and a window v of the other makes
    their union one of LAYOUTS, and u and v are copies of each other on the steps they share: the same SDC object id,
    and at least RESCUE_SHARE (90%) of the tracks valid at those steps in each of the two windows have a track of the
    same object id in the other whose planar positions agree within ID_TOL (0.05 m) at every shared step where both
    are valid (at least one). The windows are loaded with store.load_scenario(uid, with_map=False). Merging repeats
    until no link qualifies. Every other fp_sdc link between windows of different final groups is a cross-segment
    overlap: counted, never merged.
G4  Roles by layout: (0, 50, 94) -> 1, 2, 3; (0, 50) -> 1, 2; (0, 44) -> 2, 3; a singleton -> 2 if it lists
    objects_of_interest, else 0 (unknown). Members of a group dropped by G2 get role 0.
G5  A group is kept for stitching when its role-2 member, its anchor, lists objects_of_interest. Otherwise (no
    role-2 member, or one that lists none) it is dropped with drop_reason 'mining unknown': its mined pair, listed
    only by a middle window, cannot be known, and an empty list does not show that nothing was mined (in
    training_20s, 70,534 of the 70,541 segments list a pair). The pseudo-segment of a kept group has the uid
    make_uid('validation_seg', shard, rec) of the anchor and is written to the anchor's part of the store, so a
    pseudo-segment lies wholly in one part.

Stitching (stitch_windows); windows sorted by offset, the anchor is the role-2 window
S1  Timeline: T = max(offset + n_steps) steps. Offsets start at 0 and increase; consecutive windows must overlap
    (StitchError 'gap').
S2  Ownership: every step belongs to exactly one window. The boundary between consecutive windows a and b is the
    middle of their overlap, (o_b + o_a + n_a) // 2; a window owns the steps from its boundary with the previous
    window up to its boundary with the next. For (0, 50, 94) and 91 steps: steps 0-69 window 1, 70-116 window 2,
    117-184 window 3.
S3  Frame: the anchor's origin. The positions and signal stop points of another window are moved by its origin minus
    the anchor's (in float64, stored as float32); the map is the anchor's, so its points need no change.
S4  Track chains, between consecutive windows a and b, over the shared steps where both tracks are valid: (1) the
    same object id and a largest planar distance <= ID_TOL (0.05 m) -> link; (2) among the tracks still unlinked:
    the same object type, at least POS_MIN_STEPS (3) such steps, a largest planar distance <= POS_TOL (0.5 m), and
    each the other's nearest candidate by mean distance, without a tie -> link; anything else stays unlinked. A track
    links at most once forward and once backward; a chain of linked tracks is one stitched track.
S5  The state of a stitched track at step t is that of its member in the window owning t, if it has one and that
    member is valid at t; otherwise it is invalid (valid False, NaN as in the store). So no physical vehicle appears
    twice at a step. A chain without any valid state is left out. Tracks are ordered by their earliest member (window
    order, then track index in that window).
S6  object_id: the anchor member's id if the chain has one, else its earliest member's. Ids are given to the chains
    with an anchor member first, then to the others in track order; a chain whose id is already taken gets a new id
    above every object id of the windows (an id collision, counted). object_type: that of the same member (chains
    whose members disagree are counted).
S7  SDC: the members named by every window's sdc_track_index must form one chain, else StitchError 'sdc'; its
    stitched index is sdc_track_index (-1 if the chain has no valid state).
S8  objects_of_interest: the ids listed by the windows, in window order without repeats, mapped through (window,
    object id) -> chain -> stitched object id; an id absent from its window's tracks, or whose chain has no valid
    state, is left out (counted).
S9  timestamps: those of the owner window, every window shifted to a common base: the earliest window unshifted,
    each later one by the median, over the steps it shares with the previous window, of the previous window's
    shifted timestamps minus its own. A shared step that then differs by more than TS_TOL (0.005 s) raises
    StitchError 'timestamps'.
S10 current_time_index: anchor offset + anchor.current_time_index (-1 if the anchor has none); ttp_index and
    ttp_difficulty are empty int32.
S11 map: the anchor's, with the traffic-signal rows rebuilt by ownership: the owner window's rows at its owned local
    steps, sig_t = local step + offset, stop points moved to the anchor's frame (S3); None if the anchor has no map.
    fp_sdc and fp_dims: per step from the owner window.
S12 flags: OR of the windows' flags, with FLAG_TS_IRREGULAR, FLAG_TS_DROPPED, FLAG_SDC_INVALID and FLAG_SDC_GAPS
    recomputed as womdcut.segments.window_from_segment does. uid = make_uid('validation_seg', shard, rec) of the
    anchor; scenario_id, shard and rec of the anchor; split 'validation_seg'; extra = {"windows": uids, "offsets":
    offsets} in timeline order.
"""
from __future__ import annotations

import dataclasses
import functools
from collections import Counter
from collections.abc import Callable, Iterable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from womdcut import events, paths, store
from womdcut.scenario import (
    FLAG_SDC_GAPS,
    FLAG_SDC_INVALID,
    FLAG_TS_DROPPED,
    FLAG_TS_IRREGULAR,
    TYPE_VEHICLE,
    MapArrays,
    ScenarioArrays,
    make_uid,
    split_uid,
    timestamp_flags,
)
from womdcut.segments import LinkResult, link_by_fingerprint

SPLIT = "validation_seg"                # store split of the pseudo-segments
SOURCE = paths.DERIVED_SPLITS[SPLIT]    # store split of the windows
MIN_MATCH = 20          # steps, min_match of both linkings (G1)
LAYOUTS = {(0, 50, 94): (1, 2, 3), (0, 50): (1, 2), (0, 44): (2, 3), (0,): (2,)}   # layout -> roles (G2, G4)
RESCUE_SHARE = 0.9      # share of the tracks that must be copies for a rescue (G3)
ID_TOL = 0.05           # m, largest planar distance of a link by object id (G3, S4)
POS_TOL = 0.5           # m, largest planar distance of a link by position (S4)
POS_MIN_STEPS = 3       # shared valid steps of a link by position (S4)
TS_TOL = 0.005          # s, largest timestamp difference on a shared step after the shift (S9)

_COLUMNS = ("window_uid", "seg_uid", "offset", "role", "lists_ooi", "how", "kept", "drop_reason", "scenario_id",
            "part")


class StitchError(ValueError):
    """A group of windows that cannot be stitched. `reason`: 'input', 'anchor', 'offsets', 'gap', 'ids', 'sdc' or
    'timestamps' (see stitch_windows)."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def links_path() -> Path:
    """File of the link table (the table of groups() for the validation windows)."""
    return events.default_root() / "links" / f"{SOURCE}.parquet"


# ---- grouping -----------------------------------------------------------------------------------
def read_windows(split: str = SOURCE, root: Path | None = None) -> pd.DataFrame:
    """One row per scenario of `split` in the store, in (part, row) order, read by column projection from the tracks
    files: uid (int64), part (int64), scenario_id, lists_ooi (objects_of_interest is not empty), fp_sdc and fp_dims
    (uint64 arrays, one value per step)."""
    out: dict[str, list] = {name: [] for name in ("uid", "part", "scenario_id", "lists_ooi", "fp_sdc", "fp_dims")}
    for part in store.list_parts(split, root):
        tab = pq.read_table(store.part_path(split, part, "tracks", root),
                            columns=["uid", "scenario_id", "objects_of_interest", "fp_sdc", "fp_dims"])
        out["uid"] += tab.column("uid").to_pylist()
        out["part"] += [part] * tab.num_rows
        out["scenario_id"] += tab.column("scenario_id").to_pylist()
        out["lists_ooi"] += (np.diff(tab.column("objects_of_interest").combine_chunks().offsets.to_numpy()) > 0).tolist()
        for name in ("fp_sdc", "fp_dims"):
            col = tab.column(name).combine_chunks()
            values, offsets = col.values.to_numpy(), col.offsets.to_numpy()
            out[name] += [values[offsets[r]:offsets[r + 1]].copy() for r in range(tab.num_rows)]
    frame = pd.DataFrame(out)
    return frame.astype({"uid": np.int64, "part": np.int64, "lists_ooi": bool})


def groups(windows: pd.DataFrame, root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Sibling groups of the windows, their roles and anchors (rules G1-G5 of the module docstring).

    windows: the table of read_windows (uid, part, scenario_id, lists_ooi, fp_sdc, fp_dims). root: the store from
        which the windows of rescue checks are loaded (womdcut.paths.STORE when None).
    Returns (table, report). The table has one row per window, by ascending window_uid:
      window_uid   the window's uid
      seg_uid      uid of its pseudo-segment, make_uid('validation_seg', shard, rec) of the anchor; 0 when dropped
      offset       step of the window's step 0 on its group's timeline (earliest member 0)
      role         G4
      lists_ooi    the window lists objects_of_interest
      how          'fp_dims' (a candidate group of G1 left as it was), 'rescued' (formed by a merge of G3) or
                   'single' (a singleton left alone)
      kept         the group is stitched
      drop_reason  None when kept, else 'pattern', 'fp_sdc disagrees' or 'mining unknown'
      scenario_id  the window's scenario_id
      part         the anchor's part of the store, where the pseudo-segment is written; -1 when dropped
    The report (JSON-ready) counts: windows; candidate groups by layout ('other' for a layout not in LAYOUTS);
    dropped groups and windows by reason; groups dropped as 'mining unknown' by layout (mining_unknown: '0' for a
    single window that lists no objects_of_interest, the others for a role-2 window that lists none); kept groups by
    layout and kept windows; fp_sdc links (G3) between windows of different candidate groups (sdc_links_across) and
    the pairs of such windows in one fp_sdc component that have direct votes but no link (sdc_pairs_not_linked);
    rescue checks (links whose union is a layout), failed checks and merges (rescues); cross-segment links (fp_sdc
    links between windows of different final groups); role-1 or role-3 windows of kept groups that list
    objects_of_interest; groups, offset conflicts and contradictions of both linkings.
    """
    uids = [int(u) for u in windows["uid"]]
    fp_sdc = dict(zip(uids, windows["fp_sdc"], strict=True))
    by_dims = link_by_fingerprint(dict(zip(uids, windows["fp_dims"], strict=True)), min_match=MIN_MATCH)
    by_sdc = link_by_fingerprint(fp_sdc, min_match=MIN_MATCH)

    # G1, G2: candidate groups, members[g] = {uid: offset} with the earliest member at 0; final[uid] = its group
    members: dict[int, dict[int, int]] = {}
    reason: dict[int, str | None] = {}
    final: dict[int, int] = {}
    for g, us in enumerate(by_dims.groups().values()):
        lo = min(by_dims.offset[u] for u in us)
        members[g] = {u: by_dims.offset[u] - lo for u in us}
        reason[g] = _check(members[g], fp_sdc)
        final.update(dict.fromkeys(us, g))
    candidates = Counter(_name(m) for m in members.values())

    links, not_linked = _sdc_links(by_sdc, fp_sdc, final)
    rescued, checked = _rescue(members, final, {g for g in members if reason[g] is None}, links, _loader(root))
    table, counts = _table(windows, members, reason, rescued)

    dropped_groups: Counter = Counter()
    for (why, _), n in counts.items():
        if why is not None:
            dropped_groups[why] += n
    kept = table[table["kept"]]
    report = {
        "windows": len(uids),
        "candidate_groups": dict(sorted(candidates.items())),
        "dropped_groups": dict(sorted(dropped_groups.items())),
        "dropped_windows": dict(sorted(Counter(table.loc[~table["kept"], "drop_reason"]).items())),
        "mining_unknown": dict(sorted((name, n) for (why, name), n in counts.items() if why == "mining unknown")),
        "kept_groups": dict(sorted((name, n) for (why, name), n in counts.items() if why is None)),
        "kept_windows": int(len(kept)),
        "sdc_links_across": len(links),
        "sdc_pairs_not_linked": not_linked,
        "rescue_checks": len(checked),
        "rescue_checks_failed": sum(not ok for ok in checked.values()),
        "rescues": sum(rescued.values()),
        "cross_segment_links": sum(final[u] != final[v] for u, v, _ in links),
        "role13_with_ooi": int((kept["role"].isin([1, 3]) & kept["lists_ooi"]).sum()),
        "linking": {name: {"groups": res.stats["n_groups"], "conflicts": len(res.conflicts),
                           "contradictions": len(res.contradictions)}
                    for name, res in (("fp_dims", by_dims), ("fp_sdc", by_sdc))},
    }
    return table, report


def _rescue(members: dict[int, dict[int, int]], final: dict[int, int], accepted: set[int],
            links: list[tuple[int, int, int]], load: Callable[[int], ScenarioArrays]
            ) -> tuple[Counter, dict[tuple[int, int], bool]]:
    """G3, in place: merges groups of `accepted` in `members` (group -> {uid: offset}) along the fp_sdc `links` and
    updates `members`, `final` (uid -> group) and `accepted`. Returns the number of merges into each surviving group
    and the result of every check."""
    rescued: Counter = Counter()
    checked: dict[tuple[int, int], bool] = {}
    merging = True
    while merging:
        merging = False
        for u, v, d in links:
            gu, gv = final[u], final[v]
            if gu == gv or gu not in accepted or gv not in accepted:
                continue
            shift = members[gu][u] + d - members[gv][v]           # gv's timeline on gu's
            union = members[gu] | {w: o + shift for w, o in members[gv].items()}
            if _layout(union.values()) not in LAYOUTS:
                continue
            if (u, v) not in checked:
                checked[u, v] = _copies(load(u), load(v), d)
            if not checked[u, v]:
                continue
            lo = min(union.values())
            members[gu] = {w: o - lo for w, o in union.items()}
            for w in members.pop(gv):
                final[w] = gu
            accepted.discard(gv)
            rescued[gu] += rescued.pop(gv, 0) + 1
            merging = True
    return rescued, checked


def _table(windows: pd.DataFrame, members: dict[int, dict[int, int]], reason: dict[int, str | None],
           rescued: Counter) -> tuple[pd.DataFrame, Counter]:
    """G4, G5: the table of groups() and the number of groups by (drop reason, None when kept; report key of the
    layout)."""
    uids = [int(u) for u in windows["uid"]]
    part = dict(zip(uids, (int(p) for p in windows["part"]), strict=True))
    ooi = dict(zip(uids, (bool(x) for x in windows["lists_ooi"]), strict=True))
    scenario_id = dict(zip(uids, (str(x) for x in windows["scenario_id"]), strict=True))
    rows = []
    counts: Counter = Counter()
    for g, m in members.items():
        if reason[g] is None:
            role = _roles(m, ooi)
            anchor = next((u for u, r in role.items() if r == 2 and ooi[u]), None)
            why = None if anchor is not None else "mining unknown"
        else:
            role, anchor, why = dict.fromkeys(m, 0), None, reason[g]
        seg_uid = make_uid(SPLIT, *split_uid(anchor)[1:]) if anchor is not None else 0
        how = "rescued" if g in rescued else "fp_dims" if len(m) > 1 else "single"
        rows += [(u, seg_uid, o, role[u], ooi[u], how, why is None, why, scenario_id[u],
                  part[anchor] if anchor is not None else -1) for u, o in m.items()]
        counts[why, _name(m)] += 1
    table = pd.DataFrame(rows, columns=list(_COLUMNS)).astype(
        {"window_uid": np.int64, "seg_uid": np.int64, "offset": np.int64, "role": np.int64, "lists_ooi": bool,
         "kept": bool, "part": np.int64})
    return table.sort_values("window_uid", ignore_index=True), counts


def _layout(offsets: Iterable[int]) -> tuple[int, ...]:
    """Offsets minus the smallest, ascending."""
    o = sorted(offsets)
    return tuple(x - o[0] for x in o)


def _name(m: dict[int, int]) -> str:
    """Report key of the layout of group m (uid -> offset): '0,50,94', ... or 'other'."""
    layout = _layout(m.values())
    return ",".join(map(str, layout)) if layout in LAYOUTS else "other"


def _overlap(o_a: int, n_a: int, o_b: int, n_b: int) -> bool:
    """Windows of n_a and n_b steps whose step 0 is at steps o_a and o_b share at least one step."""
    return max(o_a, o_b) < min(o_a + n_a, o_b + n_b)


def _agree(a: np.ndarray, b: np.ndarray, d: int) -> bool:
    """G1: windows with the fp_sdc values a and b agree on fp_sdc at relative offset d (b's step 0 is step d of a)."""
    sa, sb = _shared(a.size, b.size, d)
    x, y = a[sa], b[sb]
    both = (x != 0) & (y != 0)
    return int(np.count_nonzero(both & (x == y))) >= MIN_MATCH and not bool((both & (x != y)).any())


def _votes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G3: the direct votes of two windows with the fp_sdc values a and b (every non-zero value found exactly once in
    each votes for its step in a minus its step in b), as the offsets voted for, ascending, and their votes."""
    (va, ia, ca), (vb, ib, cb) = (np.unique(x, return_index=True, return_counts=True) for x in (a, b))
    ka, kb = (va != 0) & (ca == 1), (vb != 0) & (cb == 1)
    _, ja, jb = np.intersect1d(va[ka], vb[kb], assume_unique=True, return_indices=True)
    return np.unique(ia[ka][ja] - ib[kb][jb], return_counts=True)


def _check(m: dict[int, int], fp_sdc: dict[int, np.ndarray]) -> str | None:
    """G2: None if the candidate group m (uid -> offset) is accepted, else its drop reason."""
    if _layout(m.values()) not in LAYOUTS:
        return "pattern"
    for u, v in combinations(sorted(m), 2):
        a, b, d = fp_sdc[u], fp_sdc[v], m[v] - m[u]
        if _overlap(0, a.size, d, b.size) and not _agree(a, b, d):
            return "fp_sdc disagrees"
    return None


def _sdc_links(by_sdc: LinkResult, fp_sdc: dict[int, np.ndarray],
               group_of: dict[int, int]) -> tuple[list[tuple[int, int, int]], int]:
    """G3: the fp_sdc links (u, v, d), ascending, u < v, between windows of different candidate groups (group_of: uid
    -> candidate group), and the number of pairs of such windows in one fp_sdc component that have direct votes but
    are not linked."""
    links, not_linked = [], 0
    for us in by_sdc.groups().values():
        for u, v in combinations(us, 2):
            if group_of[u] == group_of[v]:
                continue
            offsets, votes = _votes(fp_sdc[u], fp_sdc[v])
            if not offsets.size:
                continue
            best = offsets[votes == votes.max()]
            if best.size == 1 and _agree(fp_sdc[u], fp_sdc[v], int(best[0])):
                links.append((u, v, int(best[0])))
            else:
                not_linked += 1
    return sorted(links), not_linked


def _loader(root: Path | None) -> Callable[[int], ScenarioArrays]:
    """uid -> the window from the store without its map; each window and each index is read once."""
    index = functools.cache(lambda split: store.read_index(split, root))
    return functools.cache(lambda uid: store.load_scenario(uid, root, with_map=False, index=index(split_uid(uid)[0])))


def _copies(a: ScenarioArrays, b: ScenarioArrays, d: int) -> bool:
    """G3: window b, whose step 0 is step d of window a, copies a on the steps they share."""
    if min(a.sdc_track_index, b.sdc_track_index) < 0 or a.object_id[a.sdc_track_index] != b.object_id[b.sdc_track_index]:
        return False
    sa, sb = _shared(a.n_steps, b.n_steps, d)
    va, vb = a.valid[:, sa], b.valid[:, sb]
    ia, _, _ = _id_links(a.object_id, b.object_id, _planar(a, sa), _planar(b, sb), va, vb)
    n = max(int(va.any(axis=1).sum()), int(vb.any(axis=1).sum()))
    return n > 0 and ia.size >= RESCUE_SHARE * n


def _roles(m: dict[int, int], lists_ooi: dict[int, bool]) -> dict[int, int]:
    """G4: the role of every member of an accepted group m (uid -> offset)."""
    order = sorted(m, key=m.__getitem__)
    if len(order) == 1:
        return {order[0]: 2 if lists_ooi[order[0]] else 0}
    return dict(zip(order, LAYOUTS[_layout(m.values())], strict=True))


# ---- stitching ----------------------------------------------------------------------------------
def stitch_windows(windows: list[ScenarioArrays], offsets: list[int], roles: list[int]) -> tuple[ScenarioArrays, dict]:
    """One sibling group -> its pseudo-segment (rules S1-S12 of the module docstring) and QA counts.

    windows: the group's windows, with their maps, in any order; offsets: the step of each window's step 0 on the
    group's timeline (the earliest 0); roles: each window's role (exactly one 2, the anchor). The windows are not
    modified; the pseudo-segment's map shares the anchor's static map arrays.
    Returns (pseudo-segment, qa); qa counts
      tracks                stitched tracks
      links_id              links by object id (S4 (1)); links_position: links by position (S4 (2))
      id_rejected_distance  pairs of one object id, valid together on a shared step, farther apart than ID_TOL
      unlinked_in_overlap   tracks valid on a step shared with a neighbouring window and not linked to it (per pair
                            of consecutive windows and per side)
      chains_without_state  chains left out by S5
      id_collisions, type_disagreements (S6); ooi_not_found, ooi_without_state (S8)
      same_map_ids          every window has a map with the anchor's set of feature ids
    Raises StitchError with reason 'input' (lists of different lengths or empty), 'anchor' (not exactly one role 2),
    'offsets' (not starting at 0 and increasing, or a window that would own no step or steps outside itself), 'gap',
    'ids' (an object id repeated within a window), 'sdc' or 'timestamps'.
    """
    if not len(windows) == len(offsets) == len(roles) >= 1:
        raise StitchError("input", f"{len(windows)} windows, {len(offsets)} offsets, {len(roles)} roles")
    order = sorted(range(len(windows)), key=lambda i: int(offsets[i]))
    ws = [windows[i] for i in order]
    offs = [int(offsets[i]) for i in order]
    rl = [int(roles[i]) for i in order]
    if rl.count(2) != 1:
        raise StitchError("anchor", f"roles {rl}: exactly one window must have role 2")
    ka = rl.index(2)
    anchor = ws[ka]
    own = _ownership(ws, offs)
    for w in ws:
        if np.unique(w.object_id).size != w.n_tracks:
            raise StitchError("ids", f"window {w.uid} repeats an object id")
    shift = _timestamp_shifts(ws, offs)
    delta = [w.origin - anchor.origin for w in ws]

    # S4: links between consecutive windows, then chains
    fwd: list[dict[int, int]] = [{} for _ in ws]
    bwd: list[dict[int, int]] = [{} for _ in ws]
    qa: Counter = Counter()
    for k in range(len(ws) - 1):
        a, b = ws[k], ws[k + 1]
        sa, sb = _shared(a.n_steps, b.n_steps, offs[k + 1] - offs[k])
        pa, pb, va, vb = _planar(a, sa), _planar(b, sb), a.valid[:, sa], b.valid[:, sb]
        ia, jb, n_rejected = _id_links(a.object_id, b.object_id, pa, pb, va, vb)
        free_a = np.setdiff1d(np.flatnonzero(va.any(axis=1)), ia)
        free_b = np.setdiff1d(np.flatnonzero(vb.any(axis=1)), jb)
        pi, pj = _position_links(a.object_type[free_a], b.object_type[free_b], pa[free_a], pb[free_b],
                                 va[free_a], vb[free_b])
        for i, j in zip(np.concatenate([ia, free_a[pi]]).tolist(), np.concatenate([jb, free_b[pj]]).tolist(),
                        strict=True):
            fwd[k][i] = j
            bwd[k + 1][j] = i
        qa.update(links_id=ia.size, links_position=pi.size, id_rejected_distance=n_rejected,
                  unlinked_in_overlap=free_a.size - pi.size + free_b.size - pj.size)
    chains, chain_of = _chains(ws, fwd, bwd)

    # S7
    if min(w.sdc_track_index for w in ws) < 0:
        raise StitchError("sdc", "a window has no SDC track")
    sdc_chains = {int(chain_of[k][w.sdc_track_index]) for k, w in enumerate(ws)}
    if len(sdc_chains) != 1:
        raise StitchError("sdc", f"the SDC tracks of the windows form {len(sdc_chains)} chains")

    # S5, S9, S11 (fingerprints): every step from its owner window
    n_steps, n_chains = own[-1][1], len(chains)
    valid = np.zeros((n_chains, n_steps), dtype=bool)
    xyz = np.full((n_chains, n_steps, 3), np.nan, dtype=np.float32)
    size = np.full((n_chains, n_steps, 3), np.nan, dtype=np.float32)
    heading = np.full((n_chains, n_steps), np.nan, dtype=np.float32)
    vel = np.full((n_chains, n_steps, 2), np.nan, dtype=np.float32)
    timestamps = np.zeros(n_steps, dtype=np.float64)
    fp_sdc = np.zeros(n_steps, dtype=np.uint64)
    fp_dims = np.zeros(n_steps, dtype=np.uint64)
    for k, w in enumerate(ws):
        lo, hi = own[k]
        loc = slice(lo - offs[k], hi - offs[k])
        rows = chain_of[k]
        valid[rows, lo:hi] = w.valid[:, loc]
        xyz[rows, lo:hi] = (w.xyz[:, loc].astype(np.float64) + delta[k]).astype(np.float32)
        size[rows, lo:hi] = w.size[:, loc]
        heading[rows, lo:hi] = w.heading[:, loc]
        vel[rows, lo:hi] = w.vel[:, loc]
        timestamps[lo:hi] = w.timestamps[loc] + shift[k]
        fp_sdc[lo:hi] = w.fp_sdc[loc]
        fp_dims[lo:hi] = w.fp_dims[loc]
    keep = valid.any(axis=1)
    new_index = np.cumsum(keep) - 1                               # stitched index of a kept chain
    qa["chains_without_state"] = int((~keep).sum())

    # S6: ids and types
    object_id, object_type = _labels(ws, ka, chains, keep, qa)
    c_sdc = sdc_chains.pop()
    sdc = int(new_index[c_sdc]) if keep[c_sdc] else -1

    # S8
    ooi: list[int] = []
    for k, w in enumerate(ws):
        row_of = {o: i for i, o in enumerate(w.object_id.tolist())}
        for o in w.objects_of_interest.tolist():
            i = row_of.get(o)
            if i is None:
                qa["ooi_not_found"] += 1
            elif not keep[chain_of[k][i]]:
                qa["ooi_without_state"] += 1
            elif (stitched := int(object_id[new_index[chain_of[k][i]]])) not in ooi:
                ooi.append(stitched)

    # S12
    flags = synthesised = 0
    for w in ws:
        flags |= int(w.flags)
        synthesised |= int(w.flags) & FLAG_TS_IRREGULAR & ~timestamp_flags(w.timestamps)
    flags &= ~(FLAG_SDC_INVALID | FLAG_SDC_GAPS | FLAG_TS_IRREGULAR | FLAG_TS_DROPPED)
    flags |= timestamp_flags(timestamps) | synthesised
    if sdc < 0 or object_type[sdc] != TYPE_VEHICLE:
        flags |= FLAG_SDC_INVALID
    if sdc >= 0 and not valid[keep][sdc].all():
        flags |= FLAG_SDC_GAPS

    feat_ids = None if anchor.map is None else np.unique(anchor.map.feat_id)
    seg = ScenarioArrays(
        uid=make_uid(SPLIT, int(anchor.shard), int(anchor.rec)),
        scenario_id=anchor.scenario_id,
        split=SPLIT,
        shard=int(anchor.shard),
        rec=int(anchor.rec),
        timestamps=timestamps,
        current_time_index=offs[ka] + int(anchor.current_time_index) if anchor.current_time_index >= 0 else -1,
        sdc_track_index=sdc,
        objects_of_interest=np.array(ooi, dtype=np.int32),
        ttp_index=np.zeros(0, dtype=np.int32),
        ttp_difficulty=np.zeros(0, dtype=np.int32),
        origin=anchor.origin.copy(),
        object_id=object_id,
        object_type=object_type,
        valid=valid[keep],
        xyz=xyz[keep],
        size=size[keep],
        heading=heading[keep],
        vel=vel[keep],
        fp_sdc=fp_sdc,
        fp_dims=fp_dims,
        flags=flags,
        map=None if anchor.map is None else _signals(anchor.map, ws, offs, own, delta),
        extra={"windows": [int(w.uid) for w in ws], "offsets": offs},
    )
    out = {name: int(qa[name]) for name in (
        "links_id", "links_position", "id_rejected_distance", "unlinked_in_overlap", "chains_without_state",
        "id_collisions", "type_disagreements", "ooi_not_found", "ooi_without_state")}
    out["tracks"] = seg.n_tracks
    out["same_map_ids"] = feat_ids is not None and all(
        w.map is not None and np.array_equal(np.unique(w.map.feat_id), feat_ids) for w in ws)
    return seg, out


def _ownership(ws: list[ScenarioArrays], offs: list[int]) -> list[tuple[int, int]]:
    """S1, S2: the steps [start, stop) of the timeline owned by each window."""
    if offs[0] != 0 or any(b <= a for a, b in zip(offs, offs[1:], strict=False)):
        raise StitchError("offsets", f"offsets {offs} must start at 0 and increase")
    ends = [o + w.n_steps for o, w in zip(offs, ws, strict=True)]
    for k in range(1, len(ws)):
        if offs[k] >= ends[k - 1]:
            raise StitchError("gap", f"the window at step {offs[k]} does not overlap the one ending at step {ends[k - 1]}")
    cuts = [0] + [(offs[k] + ends[k - 1]) // 2 for k in range(1, len(ws))] + [max(ends)]
    own = list(zip(cuts[:-1], cuts[1:], strict=True))
    for (lo, hi), o, e in zip(own, offs, ends, strict=True):
        if not o <= lo < hi <= e:
            raise StitchError("offsets", f"offsets {offs}: a window would own steps [{lo}, {hi}) of its [{o}, {e})")
    return own


def _shared(n_a: int, n_b: int, d: int) -> tuple[slice, slice]:
    """The steps shared by a window a of n_a steps and a window b of n_b steps whose step 0 is step d of a, as
    (steps of a, steps of b)."""
    lo, hi = max(0, d), min(n_a, d + n_b)
    return slice(lo, hi), slice(lo - d, hi - d)


def _timestamp_shifts(ws: list[ScenarioArrays], offs: list[int]) -> list[float]:
    """S9: the shift of each window's timestamps to the common base."""
    shift = [0.0]
    for k in range(1, len(ws)):
        a, b = ws[k - 1], ws[k]
        sa, sb = _shared(a.n_steps, b.n_steps, offs[k] - offs[k - 1])
        gap = a.timestamps[sa] + shift[-1] - b.timestamps[sb]
        s = float(np.median(gap))
        if not bool(np.all(np.abs(gap - s) <= TS_TOL)):
            raise StitchError("timestamps", f"windows {a.uid} and {b.uid} differ by more than {TS_TOL} s on a shared "
                                            "step after the shift")
        shift.append(s)
    return shift


def _planar(s: ScenarioArrays, steps: slice) -> np.ndarray:
    """Global planar positions float64 [N, S, 2] of every track of s at `steps` (NaN where invalid)."""
    return s.xyz[:, steps, :2].astype(np.float64) + s.origin[:2]


def _id_links(ids_a: np.ndarray, ids_b: np.ndarray, pa: np.ndarray, pb: np.ndarray, va: np.ndarray,
              vb: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """S4 (1) between the tracks of windows a and b, given their object ids, planar positions [N, S, 2] and validity
    [N, S] on the shared steps: track indices (i, j) of the links, and the number of pairs of one object id, valid
    together on at least one step, rejected for distance."""
    _, ia, jb = np.intersect1d(ids_a, ids_b, return_indices=True)
    both = va[ia] & vb[jb]
    dist = np.where(both, np.hypot(*np.moveaxis(pa[ia] - pb[jb], -1, 0)), 0.0)
    together = both.any(axis=1)
    near = together & (dist.max(axis=1, initial=0.0) <= ID_TOL)
    return ia[near], jb[near], int((together & ~near).sum())


def _position_links(type_a: np.ndarray, type_b: np.ndarray, pa: np.ndarray, pb: np.ndarray, va: np.ndarray,
                    vb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S4 (2) between tracks of windows a and b, given their object types, planar positions [N, S, 2] and validity
    [N, S] on the shared steps: indices (i, j), into the given tracks, of the links."""
    if not (type_a.size and type_b.size):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    both = va[:, None, :] & vb[None, :, :]
    dist = np.where(both, np.hypot(*np.moveaxis(pa[:, None] - pb[None, :], -1, 0)), 0.0)
    n = both.sum(axis=-1)
    candidate = (type_a[:, None] == type_b[None, :]) & (n >= POS_MIN_STEPS) & (dist.max(axis=-1) <= POS_TOL)
    mean = np.where(candidate, dist.sum(axis=-1) / np.maximum(n, 1), np.inf)
    best_b, best_a = _unique_argmin(mean, 1), _unique_argmin(mean, 0)
    i = np.flatnonzero(best_b >= 0)
    i = i[best_a[best_b[i]] == i]
    return i, best_b[i]


def _unique_argmin(m: np.ndarray, axis: int) -> np.ndarray:
    """Along `axis`: the index of the finite minimum of m if it is unique, else -1 (no finite value or a tie)."""
    lo = m.min(axis=axis, keepdims=True)
    hit = (m == lo) & np.isfinite(lo)
    return np.where(hit.sum(axis=axis) == 1, hit.argmax(axis=axis), -1)


def _chains(ws: list[ScenarioArrays], fwd: list[dict[int, int]],
            bwd: list[dict[int, int]]) -> tuple[list[list[tuple[int, int]]], list[np.ndarray]]:
    """S4, S5: the chains as lists of (window, track) in timeline order, ordered by their earliest member, and the
    chain of every track of every window."""
    chains: list[list[tuple[int, int]]] = []
    chain_of = [np.full(w.n_tracks, -1, dtype=np.int64) for w in ws]
    for k, w in enumerate(ws):
        for i in range(w.n_tracks):
            if i in bwd[k]:
                continue
            members = [(k, i)]
            while members[-1][1] in fwd[members[-1][0]]:
                kk, ii = members[-1]
                members.append((kk + 1, fwd[kk][ii]))
            for kk, ii in members:
                chain_of[kk][ii] = len(chains)
            chains.append(members)
    return chains, chain_of


def _labels(ws: list[ScenarioArrays], ka: int, chains: list[list[tuple[int, int]]], keep: np.ndarray,
            qa: Counter) -> tuple[np.ndarray, np.ndarray]:
    """S6: object ids (int32) and types (uint8) of the kept chains, in stitched track order; counts id_collisions and
    type_disagreements into qa."""
    kept = np.flatnonzero(keep)
    ref = [next(((k, i) for k, i in chains[c] if k == ka), chains[c][0]) for c in kept]
    object_id = np.zeros(kept.size, dtype=np.int32)
    object_type = np.array([ws[k].object_type[i] for k, i in ref], dtype=np.uint8)
    next_id = max(int(w.object_id.max()) for w in ws if w.n_tracks) + 1 if kept.size else 0
    taken: set[int] = set()
    for r in sorted(range(kept.size), key=lambda r: ref[r][0] != ka):     # chains with an anchor member first
        oid = int(ws[ref[r][0]].object_id[ref[r][1]])
        if oid in taken:
            oid, next_id = next_id, next_id + 1
            qa["id_collisions"] += 1
        taken.add(oid)
        object_id[r] = oid
    qa["type_disagreements"] = sum(len({int(ws[k].object_type[i]) for k, i in chains[c]}) > 1 for c in kept)
    return object_id, object_type


def _signals(m: MapArrays, ws: list[ScenarioArrays], offs: list[int], own: list[tuple[int, int]],
             delta: list[np.ndarray]) -> MapArrays:
    """S11: the anchor's map m with the traffic-signal rows of the owner windows on the timeline."""
    t, lane, state, stop = [], [], [], []
    for w, o, (lo, hi), dl in zip(ws, offs, own, delta, strict=True):
        if w.map is None:
            continue
        sel = (w.map.sig_t >= lo - o) & (w.map.sig_t < hi - o)
        t.append(w.map.sig_t[sel].astype(np.int64) + o)
        lane.append(w.map.sig_lane[sel])
        state.append(w.map.sig_state[sel])
        stop.append((w.map.sig_stop_xy[sel].astype(np.float64) + dl[:2]).astype(np.float32))
    return dataclasses.replace(m, sig_t=np.concatenate(t).astype(np.uint16), sig_lane=np.concatenate(lane),
                               sig_state=np.concatenate(state), sig_stop_xy=np.concatenate(stop))
