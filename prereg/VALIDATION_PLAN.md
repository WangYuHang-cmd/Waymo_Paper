# Validation plan: replication of H1-H5 on the validation split

**Status: final text of 2026-12-17, prepared by the analysts under section 9 of `prereg/ANALYSIS_PLAN.md` (approved
by the authors on 2026-12-14, frozen by `prereg-v1`), without a separate review of this text by the authors; frozen
by the git tag `prereg-v1-validation` on the commit that contains it, before the validation run reads any
outcome.** Section 9 fixed the criterion and required "the same code, once events and opportunity rows exist for the
9.1 s windows and overlapping windows are de-duplicated". `womdcut/sample.py` refuses to read the validation tables
before that tag exists, from code that differs from it, or from inputs that differ from
`prereg/data_manifest_validation.json`.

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
- **Expected precision.** The validation split holds about 22% of the segment time of the confirmation part (14,600
  pseudo-segments of 18.1 s on average and at most 18.4 s, against 59,795 segments of about 19.8 s), so its standard
  errors should be about 2.1 times the confirmation ones (for H1, a 95% interval of about x/÷ 1.22 around the odds
  ratio, against x/÷ 1.10 in the confirmation run). If the true effects equal the confirmation estimates, each
  hypothesis then meets the criterion with probability about 0.95 (H1), 0.94 (H2), 0.90 (H3), 0.95 (H4) and 0.87
  (H5), and all five together with probability about 0.66 (taking them as independent). H4 and H5 rest on few SDC
  events (187 and 128 in the confirmation run): on the development subset (38 and 23 SDC events) their standard
  errors were 4.0 and 3.2 times the confirmation ones, against 2.4 implied by its size (H1-H3: 2.45-2.55). If the
  validation standard errors grow the same way (about 3.6 and 2.9 times), the probabilities are about 0.85 (H4) and
  0.79 (H5), and about 0.54 for all five. One hypothesis that misses the criterion is therefore weak evidence
  against it, and every estimate and interval is reported in full.
- **Reported alongside, outside the criterion:** `s50`'s Holm decisions on the validation split, its secondary
  analyses (plan section 6), the post hoc block of deviation D2 (intervals clustered by drive; independent
  segments only), and the secondary scripts of section 4.

## 2. From windows to segments

- **Data.** WOMD v1.3.1 `validation`: 44,097 windows of 9.1 s (91 steps at 10 Hz) in 150 shards, in the compact
  store with the exclusions of `docs/PARSE_LAYER.md`. The windows are overlapping cuts of 20 s segments that WOMD
  does not release; nothing links them. The windows of one segment are spaced 50 and 44 steps apart (windows 1, 2
  and 3; where they sit inside the unreleased segment cannot be observed). Sibling windows are copies on the steps
  they share, except that each has its own origin, timestamps (from 0), track order and SDC track index, and its
  own traffic-signal rows (which differ in content on about half of the shared stretches; no builder or analysis
  reads them), and that only the middle window lists the mined pair (`objects_of_interest`).
- **Linking** (`womdcut.stitch.groups`, rules G1-G5; `womdcut.segments.link_by_fingerprint`, at least 20 shared
  steps).
  - Candidate groups: windows linked by the per-step fingerprint of the set of box sizes (`fp_dims`).
  - A candidate group is accepted when its offsets form the validation layout (0, 50, 94) or a part of it ((0, 50)
    = windows 1-2, (0, 44) = windows 2-3, a single window), and every two members that overlap in time carry the
    same SDC pose at that offset: at least 20 of the steps they share have equal, non-zero SDC-pose fingerprints
    (`fp_sdc`) and none has two different ones. A group that is not accepted is dropped whole, never split.
  - Rescue: two accepted groups are merged when an `fp_sdc` match between overlapping windows of the two (same test,
    at the offset given by their own fingerprints) makes their union a layout, and the two windows are copies on the
    steps they share: the same SDC object id, and at least 90% of the tracks valid there in each window have a track
    with the same object id within 0.05 m at every shared step where both are valid.
  - Observed (`results/validation/stitch_report.json`): 15,029 candidate groups (14,138 complete triples, 716
    pairs (0, 44), 76 pairs (0, 50), 99 single windows); every candidate group accepted; 16 rescues; after the
    mining rule below, 14,600 pseudo-segments from 42,883 windows: 13,756 complete triples of 185 steps, 697 pairs
    (0, 44) of 135 steps, 74 pairs (0, 50) of 141 steps and 73 single middle windows of 91 steps.
- **Other segments of the same drive.** Within the components of the `fp_sdc` linking, 3,469 pairs of overlapping
  windows of different candidate groups carry the same SDC pose at some offset. 731 of them fail the agreement test;
  16 of the other 2,738 join copies and were merged by the rescue; the remaining 2,722 join different segments of
  one drive, whose SDC pose is bit-identical at the shared steps while their boxes differ and their object ids and
  maps mostly differ (a few such pairs share most tracks or the SDC's object id, none both, which the rescue
  requires). They are never stitched together. Each segment stays a unit, as in the confirmation run, where segments
  of one drive also overlap (deviation D2); the D2 block treats them as one drive (943 pseudo-segments share
  instants with another; 14,113 drives). The validation split shares no instant with `training_20s` or with the
  downloaded `training` windows: none of the validation windows' distinct SDC-position fingerprints occurs among
  theirs (`results/validation/structure_check.json`).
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
  - a group the stitcher refuses is left out and counted by reason in the report: windows, offsets and roles that do
    not match ('input'); not exactly one middle window ('anchor'); offsets that do not start at 0 and increase or
    would leave a window no step ('offsets'); consecutive windows that do not overlap ('gap'); an object id repeated
    within a window ('ids'); a window without an SDC track, or SDC tracks that do not form one track ('sdc');
    timestamps that differ by more than 0.005 s on a shared step after the shift ('timestamps'). None occurred on
    the validation windows.
- **Mining.** `objects_of_interest` is listed only by the middle window of a segment, while 70,534 of the 70,541
  `training_20s` segments list a pair (`results/validation/structure_check.json`). A pseudo-segment's list is the
  middle window's, with an id listed twice kept once (rule S8; 27 middle windows list one id twice, as 69
  `training_20s` segments do; the builders test membership only). A group is left out as "mining unknown" when it
  has no middle window (a single window that lists none) or when its middle window lists none: an empty list there
  does not show that nothing was mined. Left out: 413 groups (1,214 windows): 412 whose middle window lists none
  (389 complete triples, 21 pairs (0, 44), 2 pairs (0, 50)) and one single window that lists none.
- **Units.** One pseudo-segment is one segment of the confirmation analyses (cluster unit, Mantel-Haenszel strata,
  bootstrap unit). The event table and the opportunity rows are built by the unchanged builders
  (`scripts/s20_events.py`, `scripts/s22_opportunity.py --keep-other 1.0`) on `validation_seg`.
- **Differences to the confirmation units**, accepted:
  - pseudo-segments last up to 18.4 s instead of about 19.8 s (a little less exposure and slightly more
    end-of-segment censoring of onsets);
  - their time origin is the start of their first window: the middle window, the one that lists the mined pair,
    starts at 5.0 s on complete triples and (0, 50) pairs and at 0 s on (0, 44) pairs and single windows;
  - every track active in an overlap continued across the boundary under its object id (1,463,572 joins, none by
    position, none left unjoined), so stitched tracks carry no step at the boundaries; 28 objects that were invalid
    throughout an overlap became two tracks (rule S6: the piece without a member in the middle window gets a new id).

## 3. Code

- **Same estimators.** The analysis scripts are those of `prereg-v1` with deviations D1 (memory) and D2 (post hoc
  block). Changes after `prereg-v1` that prepare this replication (listed here rather than as deviations; they do
  not touch the confirmation analyses, which can no longer be run from a checkout holding them):
  - `womdcut/scenario.py` (split code of `validation_seg`), `womdcut/paths.py` (`DERIVED_SPLITS`),
    `womdcut/stitch.py` (new: linking and stitching), `scripts/s23_stitch_validation.py` and
    `scripts/s24_stitch_check.py` (new: build and checks, with the provenance of the code in their outputs),
    `scripts/s20_events.py` and `scripts/s22_opportunity.py` (`--split` accepts `validation_seg`; nothing else);
  - `scripts/s43`, `s44`, `s45`, `s48` and `s50`: read the tables of the current sample's split
    (`womdcut.sample.split()`) instead of the fixed `training_20s`, and refuse rows of another split
    (`check_split`); `s45` reads `opportunity/validation_seg` without a development filter;
  - `womdcut/sample.py`, `womdcut/manifest.py`, `scripts/s49_data_manifest.py` (the validation sample, its tag,
    manifest and checks) and `scripts/s51_validation_criterion.py` (new: the criterion);
  - outside the guarded code paths: `qc/s23_pretag_check.py` and `qc/validation_structure.py` (checks of section 5).
  With this code (commit 9ca2f9d) the development scripts `s43`-`s48` and `s50`, re-run on 2026-12-17, give results
  identical to the committed `results/dev/` apart from the provenance.
- **Guard.** With `WOMD_SAMPLE=validation` the scripts read only `validation_seg` tables, from the code of the tag
  `prereg-v1-validation` and inputs pinned by `prereg/data_manifest_validation.json`: the derived events and
  opportunity rows (sha256 of every part), the link table (sha256), the stitched store and the source windows' store
  (sha256 of their index, name and size of every track and map file). Their consistency is checked: the stitched
  index lists exactly the stored pseudo-segments, and every derived part holds only pseudo-segments of the stored
  part of the same number. A frozen run must be started as the program itself, without arguments; the guard refuses
  `python -c`, `-m`, a wrapper that runs the script through runpy, stdin, `-i`, `PYTHONINSPECT` and IPython. It
  guards against mistakes, not against deliberate circumvention; the run uses the plain command lines of step 4,
  which the run record lists. Results go to `results/validation/`, written once. A change after the tag is a
  deviation `V<k>` (section 7); the guard refuses ids of another sample for validation runs (a confirm run uses the
  frozen guard of `prereg-v1`, so there the `D` prefix is a convention). Because the guard module now differs from
  `prereg-v1`, the confirmation part cannot be read from this checkout.

## 4. Secondary scripts on the validation split

`s43` (interactions), `s44` (response dynamics), `s45` (cut-in hazard), `s46` (measurement checks), `s47` (gap
bands) and `s48` (headway recovery) run once each with `WOMD_SAMPLE=validation` and are reported as secondary. The
`s45` stratum "without the segment centre" (instants 8.5-12.5 s left out) is computed as coded and reported with this
note: on complete triples and (0, 50) pairs the middle window covers 5.0-14.0 s of the pseudo-segment; on (0, 44)
pairs and single windows (770 pseudo-segments) it covers 0-9.0 s, so the band falls in a different part of the mined
window there.

## 5. Checks before the freeze (no validation outcome looked at)

- Synthetic round trips of the stitcher (`tests/test_stitch.py`, `tests/test_stitch_scripts.py`).
- Emulation on development segments of `training_20s` (`scripts/s24_stitch_check.py`,
  `results/validation/stitch_check.json`): windows cut at (0, 50, 94) with their own origins, track order and
  window-relative signals, objects of interest only in the middle window, stitched, and compared with the same
  segment cut to 185 steps (tracks, events and opportunity rows; the reference carries the pseudo-segment's objects
  of interest, so this check does not test mining status, which the unit tests cover). On 571 segments: all 56,914
  tracks paired by object id (positions within 8e-6 m; one object invalid throughout an overlap became two tracks);
  timestamps, flags, fingerprints, map and signal rows identical; all 1,384 lane changes and all 127,468 opportunity
  rows paired, with floating-point differences up to 2.2e-3 and 1.4e-4 (onset-dependent quantities). With about 1%
  of the tracks of each overlap renumbered and moved by 1-10 cm in one of its two windows (591 tracks), all lane
  changes stay paired and 2 of the 127,468 opportunity rows on each side lose their pair; values move with the moved
  positions: by up to 1.5 m/s² in accelerations and 0.47 m/s in speeds of paired rows, and by up to 0.08 s in onset
  times.
- Real 9.1 s windows of the `training` split that belong to development segments, stitched (offsets 0, 50, 100)
  and compared with their 20 s segment (only 26 development segments have windows at those offsets among the 140
  downloaded `training` shards): all 3,395 tracks paired by object id (within 3e-5 m), all 51 lane changes and all
  4,584 opportunity rows paired (differences up to 3.4e-3; one validity flag differs where the segment has a dropped
  frame that its windows lack); the windows' objects of interest differ from the segment's in 1 of 26, signal rows
  in 13.
- `qc/s23_pretag_check.py` (`results/validation/pretag_check.json`, with the commit and the code state): with the
  code to be tagged, the link table recomputed by `stitch.groups(stitch.read_windows())` equals the pinned one
  (44,097 rows), and 200 pseudo-segments drawn with seed 20261217 and re-stitched from their windows equal the
  stored ones in every stored field.
- `qc/validation_structure.py` (`results/validation/structure_check.json`): the structural facts cited in section 2
  and in deviation D2.

## 6. What was seen of the validation split before the freeze

Format checks of 10 shards (pilot, `docs/PILOT_REPORT.md`); the linking structure (counts of groups, offsets and
cross-segment pairs); the stitching report (track joins, dropped groups, steps per pseudo-segment, drives); the row
counts of the derived tables; the lists of objects of interest by window role; and the structural probes of the
reviews (ids, maps and signal rows shared between windows, object types of split tracks, fingerprints shared with
other splits). Nothing that compares the SDC with other vehicles.

## 7. Procedure

1. Commit the code. From a clean checkout of that commit: `s23_stitch_validation.py --force` (link table,
   `validation_seg` store, report; it deletes the derived tables built from an earlier store and records the commit
   and the code state in its report), then `s20_events.py --split validation_seg` and
   `s22_opportunity.py --split validation_seg --keep-other 1.0`.
2. Checks: the stitching report; `s24_stitch_check.py`; the development scripts re-run with this code and compared
   with `results/dev/`; `qc/s23_pretag_check.py`; `qc/validation_structure.py`.
3. `s49_data_manifest.py --sample validation --write` (it refuses unless the stitching report comes from a clean
   checkout whose code equals the current one). Commit this plan, the manifest and the reports; set and push the
   tag `prereg-v1-validation`.
4. `s49_data_manifest.py --sample validation` (must pass); then, each with `WOMD_SAMPLE=validation`, without
   arguments and started as `python scripts/<name>.py`: `s50_confirmatory.py`, `s51_validation_criterion.py` (so
   that the criterion comes from the frozen code even if a later script needs a deviation), and
   `s43_dev_interactions.py`, `s44_dev_response_dynamics.py`, `s45_dev_cutin_hazard.py`, `s46_dev_cutin_checks.py`,
   `s47_dev_cutin_by_gap.py`, `s48_dev_headway_recovery.py`; then `s49_data_manifest.py --sample validation` again.
   - No validation result or log is opened before every script of this step has finished or failed, which is read
     from its exit status (reported by the job runner outside the log). After that, until every deviation needed is
     written and committed, only the logs of the scripts that failed are opened: a finished script's log holds its
     result.
   - A run stopped from outside before it writes its result (memory cap, memory watchdog, reboot) has written and
     printed nothing; it is repeated with the frozen code, under a larger cap within the agreed 10 GB if the cap
     stopped it, and noted in the run record. This is not a deviation.
   - A script that stops with an error, or cannot finish within 10 GB, is fixed by a deviation `V<k>` in
     `prereg/DEVIATIONS.md` (memory or error handling only, no estimand, sample, statistic or setting changed, shown
     on the development subset to reproduce `results/dev/` apart from the provenance), written before any
     validation result is read and run once with `WOMD_ALLOW_DEVIATION=V<k>`; its file `<name>.V<k>.json` is the
     reported result of that script.
   - Any other change after the tag is also a deviation `V<k>`, run with its id; its results are reported next to
     the frozen ones, which are reported in any case. The criterion is computed from the frozen `s50` result
     whenever it exists (`s51` reads `results/validation/confirmatory.json` if present, otherwise
     `confirmatory.V<k>.json` of the named deviation, and records which).
5. Each run is coordinated with the higher-priority project sharing the machine: one job at a time, hard memory caps
   of 5 GB for `s50` and 3 GB for the other scripts, and a stop if available memory falls below 6 GB.
