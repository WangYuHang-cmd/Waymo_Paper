# Validation plan: replication of H1-H5 on the validation split

**Status: draft (2026-12-17); frozen by the git tag `prereg-v1-validation` on the commit that contains this text,
before the validation run reads any outcome.** It details section 9 of `prereg/ANALYSIS_PLAN.md` (approved
2026-12-14, frozen by `prereg-v1`), which fixed the criterion and required "the same code, once events and
opportunity rows exist for the 9.1 s windows and overlapping windows are de-duplicated". `womdcut/sample.py`
refuses to read the validation tables before that tag exists, from code that differs from it, or from inputs that
differ from `prereg/data_manifest_validation.json`.

## 1. What is replicated, and the criterion

- **Family.** H1-H5 of plan section 5, computed by `scripts/s50_confirmatory.py` with `WOMD_SAMPLE=validation`:
  the same estimands, samples (neither participant mined; H1 with the cutter within 60 m of the SDC), estimators
  (H1 Mantel-Haenszel within segment x lag-gap band x cutter-speed band, 2,000 segment bootstrap draws; H2-H5 OLS
  with segment-clustered standard errors), settings and seeds.
- **Criterion** (plan section 9). A hypothesis is replicated when (a) the validation estimate has the sign of the
  confirmation estimate, on the scale of the test (the log odds ratio for H1, the coefficient for H2-H5), and (b)
  the confirmation estimate (`results/confirm/confirmatory.json`, the frozen run) lies inside the validation 95%
  interval of `s50` (`ci95`: estimate ± 1.96 SE on the scale of the test, bounds included, before rounding; for H1
  the log odds ratio ± 1.96 times its segment-bootstrap SE, not the percentile interval `s50` also reports). A
  hypothesis whose estimate or SE cannot be computed is reported as not estimable and does not meet the criterion.
  `scripts/s51_validation_criterion.py` computes the criterion under the same guard as the analyses. Each
  hypothesis is reported on its own; no combined verdict is formed.
- **Expected precision.** The validation split holds about a quarter of the information of the confirmation part
  ([N] pseudo-segments of up to 18.4 s against 59,795 segments of about 19.8 s), so its standard errors should be
  about 2.1-2.2 times the confirmation ones (H1: about x/÷ 1.22). If the true effects equal the confirmation
  estimates and the standard errors are 2.1 times the confirmation ones, each hypothesis meets the criterion with
  probability about 0.95 (H1), 0.94 (H2), 0.90 (H3), 0.95 (H4) and 0.87 (H5), and all five together with probability
  about 0.66 (taking them as independent). One hypothesis that misses the criterion is therefore weak evidence
  against it, and every estimate and interval is reported in full.
- **Reported alongside, outside the criterion:** `s50`'s Holm decisions on the validation split, its secondary
  analyses (plan section 6), the post hoc block of deviation D2 (intervals clustered by drive; independent
  segments only), and the secondary scripts of section 4.

## 2. From windows to segments

- **Data.** WOMD v1.3.1 `validation`: 44,097 windows of 9.1 s (91 steps at 10 Hz) in 150 shards, in the compact
  store with the exclusions of `docs/PARSE_LAYER.md`. The windows are overlapping cuts of 20 s segments that WOMD
  does not release; nothing links them. The windows of one segment start at its steps 0, 50 and 94 (windows 1, 2
  and 3); sibling windows are exact copies on the steps they share, except that each has its own origin, its own
  timestamps (from 0), track order and traffic-signal steps, and that only the middle window lists the mined pair
  (`objects_of_interest`).
- **Linking** (`womdcut.stitch.groups`, rules G1-G5; `womdcut.segments.link_by_fingerprint`, at least 20 shared
  steps).
  - Candidate groups: windows linked by the per-step fingerprint of the set of box sizes (`fp_dims`).
  - A candidate group is accepted when its offsets form the validation layout (0, 50, 94) or a part of it ((0, 50)
    = windows 1-2, (0, 44) = windows 2-3, a single window), and every two members that overlap in time carry the
    same SDC pose at that offset: at least 20 of the steps they share have equal, non-zero SDC-pose fingerprints
    (`fp_sdc`) and none has two different ones. A group that is not accepted is dropped whole, never split.
  - Rescue: two accepted groups are merged when an `fp_sdc` match between overlapping windows of the two (same test,
    at the offset their fingerprints give) makes their union a layout, and the two windows are copies on the steps
    they share: the same SDC object id, and at least 90% of the tracks valid there in each window have a track with
    the same object id within 0.05 m at every shared step where both are valid.
  - Observed (`results/validation/stitch_report.json`): [counts: candidate groups, rescues, drops by reason, kept
    groups by layout].
- **Other segments of the same drive.** [3,469] `fp_sdc` links join overlapping windows of different candidate
  groups; [16] join copies and were merged by the rescue; the other [3,453] join different segments of one drive,
  whose SDC pose is bit-identical at the shared steps while boxes and maps differ and object ids mostly differ (in 8
  of these window pairs 53-77% of the tracks keep id and position; in 8 others the SDC keeps its object id; neither
  passes the rescue, which needs both). They are never stitched together. Each segment stays a unit, as in the
  confirmation run, where 7.1% of the `training_20s` segments share instants with another (deviation D2); the D2
  block treats them as one drive. The validation split shares no instant with `training_20s` (fingerprints of all
  scenarios of both splits).
- **Stitching** (`womdcut.stitch.stitch_windows`, rules S1-S12). Each kept group becomes one pseudo-segment of the
  store split `validation_seg`:
  - every step is taken from exactly one window (overlaps are split at their midpoint: steps 0-69 from window 1,
    70-116 from window 2, 117-184 from window 3), so no vehicle appears twice at a step;
  - tracks are joined across windows by object id with positions within 0.05 m on the shared steps where both are
    valid, otherwise by position (same type, at least 3 such steps, within 0.5 m, mutual nearest, no tie); a track
    left unjoined ends at the boundary;
  - coordinates are re-based to the middle window's origin; its map is used (all siblings carry the same map
    features); traffic-signal rows and fingerprints come from the window that owns each step; timestamps are
    chained (each window shifted by the median difference on the steps it shares with the previous one);
  - the pseudo-segment takes the uid (split `validation_seg`), shard and part of its middle window, so each lies in
    one stored part;
  - a group the stitcher refuses is left out and counted by reason in the report: the SDC tracks of the windows do
    not form one track (or a window has none), timestamps differ by more than 0.005 s on a shared step after the
    shift, an object id repeats within a window, windows that should overlap do not, or offsets outside the
    layouts. [None on the validation windows.]
- **Mining.** `objects_of_interest` is listed only by the middle window of a segment, and in `training_20s` 70,534
  of 70,541 segments list a pair. A pseudo-segment's list is the middle window's. A group is left out as "mining
  unknown" when it has no middle window (a single window that lists no object of interest) or when its middle
  window lists none: an empty list there does not show that nothing was mined. [Counts.]
- **Units.** One pseudo-segment is one segment of the confirmation analyses (cluster unit, Mantel-Haenszel strata,
  bootstrap unit). The event table and the opportunity rows are built by the unchanged builders
  (`scripts/s20_events.py`, `scripts/s22_opportunity.py --keep-other 1.0`) on `validation_seg`.
- **Differences to the confirmation units**, accepted:
  - pseudo-segments last up to 18.4 s instead of about 19.8 s (a little less exposure and slightly more
    end-of-segment censoring of onsets);
  - their time origin is the start of their first window: the middle window, the one that lists the mined pair,
    starts at 5.0 s on complete triples and (0, 50) pairs, as the windows that list it start at 4-6 s of their
    `training_20s` segment (`docs/PILOT_REPORT.md`, P4), but at 0 s on (0, 44) pairs and single windows;
  - every track active in an overlap continued across the boundary under its object id ([1,509,889] joins, none by
    position, none left unjoined), so stitched tracks carry no step at the boundaries; [28] vehicles that were
    invalid throughout an overlap became two tracks (the second with a new id).

## 3. Code

- **Same estimators.** The analysis scripts are those of `prereg-v1` with deviations D1 (memory) and D2 (post hoc
  block). Changes after `prereg-v1` that prepare this replication (listed here rather than as deviations; they do
  not touch the confirmation analyses, which can no longer be run from a checkout holding them):
  - `womdcut/scenario.py` (split code of `validation_seg`), `womdcut/paths.py` (`DERIVED_SPLITS`),
    `womdcut/stitch.py` (new: linking and stitching), `scripts/s23_stitch_validation.py` and
    `scripts/s24_stitch_check.py` (new: build and checks), `scripts/s20_events.py` and
    `scripts/s22_opportunity.py` (`--split` accepts `validation_seg`; nothing else);
  - `scripts/s43`, `s44`, `s45`, `s48` and `s50`: read the tables of the current sample's split
    (`womdcut.sample.split()`) instead of the fixed `training_20s`, and refuse rows of another split
    (`check_split`); `s45` reads `opportunity/validation_seg` without a development filter;
  - `womdcut/sample.py`, `womdcut/manifest.py`, `scripts/s49_data_manifest.py` (the validation sample, its tag,
    manifest and checks) and `scripts/s51_validation_criterion.py` (new: the criterion).
  With this code every development script gives results identical to the committed `results/dev/` apart from the
  provenance ([evidence]).
- **Guard.** With `WOMD_SAMPLE=validation` the scripts read only `validation_seg` tables, from the code of the tag
  `prereg-v1-validation` and inputs pinned by `prereg/data_manifest_validation.json` (sha256 of every part of the
  derived events and opportunity rows, the stitched store and the source windows' store, the link table), whose
  consistency is checked (the stitched index lists exactly the stored pseudo-segments; every derived part holds
  only pseudo-segments of the stored part of the same number). Results go to `results/validation/`, written once. A
  change after the tag is a deviation `V<k>` in `prereg/DEVIATIONS.md`; the guard refuses ids of another sample for
  validation runs (a confirm run uses the frozen guard of `prereg-v1`, so there the `D` prefix is a convention).
  Because the guard module now differs from `prereg-v1`, the confirmation part cannot be read from this checkout.

## 4. Secondary scripts on the validation split

`s43` (interactions), `s44` (response dynamics), `s45` (cut-in hazard), `s46` (measurement checks), `s47` (gap
bands) and `s48` (headway recovery) run once each with `WOMD_SAMPLE=validation` and are reported as secondary. The
`s45` stratum "without the segment centre" (instants 8.5-12.5 s left out) is computed as coded: on complete
triples and (0, 50) pairs it keeps its meaning relative to the mined window (section 2), on (0, 44) pairs and single
windows ([n] pseudo-segments) the window that lists the pair lies 5 s earlier on the timeline.

## 5. Checks before the freeze (no validation outcome looked at)

- Synthetic round trips of the stitcher (`tests/test_stitch.py`, `tests/test_stitch_scripts.py`).
- Emulation on development segments of `training_20s` (`scripts/s24_stitch_check.py`): windows cut at (0, 50, 94)
  with their own origins, track order and window-relative signals, objects of interest only in the middle window,
  stitched, and compared with the same segment cut to 185 steps (tracks, events and opportunity rows; the reference
  carries the pseudo-segment's objects of interest, so this check does not test mining status, which the unit
  tests cover): [result].
- Real 9.1 s windows of the `training` split that belong to development segments, stitched (offsets 0, 50, 100)
  and compared with their 20 s segment: [result].

## 6. What was seen of the validation split before the freeze

Format checks of 10 shards (pilot, `docs/PILOT_REPORT.md`); the linking structure (counts of groups, offsets and
cross-segment pairs); the stitching report (track joins, dropped groups, steps per pseudo-segment, drives); the
row counts of the derived tables; the share of windows and pseudo-segments that list objects of interest. Nothing
that compares the SDC with other vehicles.

## 7. Procedure

1. Commit the code. From a clean checkout of that commit: `s23_stitch_validation.py --force` (link table,
   `validation_seg` store, report; it deletes the derived tables built from an earlier store and records the commit
   and the code state in its report), then `s20_events.py --split validation_seg` and
   `s22_opportunity.py --split validation_seg --keep-other 1.0`.
2. Checks: the stitching report; `s24_stitch_check.py` on development data; the development scripts re-run with
   this code and compared with `results/dev/`.
3. `s49_data_manifest.py --sample validation --write` (it refuses unless the stitching report comes from a clean
   checkout whose code equals the current one). Before the tag: at the commit to be tagged,
   `stitch.groups(stitch.read_windows())` equals the pinned link table, and 200 random pseudo-segments re-stitched
   from their windows equal the stored ones. Commit this plan, the manifest and the reports; set and push the tag
   `prereg-v1-validation`.
4. `s49_data_manifest.py --sample validation` (must pass); `WOMD_SAMPLE=validation` `s50`, then `s43`-`s48`; `s49`
   again; then `s51_validation_criterion.py`. No validation result is opened before every script of this step has
   finished or failed. A script that fails is fixed by a deviation `V<k>` in `prereg/DEVIATIONS.md` (memory or error
   handling only, no estimand, sample, statistic or setting changed, shown on the development subset to reproduce
   `results/dev/` apart from the provenance), written before any validation result is read and run once with
   `WOMD_ALLOW_DEVIATION=V<k>`; its file `<name>.V<k>.json` is the reported result. `s51` uses
   `results/validation/confirmatory.json` when the frozen `s50` run completed, otherwise `confirmatory.V<k>.json` of
   the named deviation, and records which.
5. Each run is coordinated with the higher-priority project sharing the machine (one job at a time, a hard memory
   cap, a stop if available memory falls below 6 GB).
