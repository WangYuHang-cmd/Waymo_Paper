# Parsing layer

Raw TFRecord shards → `ScenarioArrays` (contract: `womdcut/scenario.py`) → compact Parquet store.
Run with `scripts/s10_parse.py --split <split>` then `scripts/s11_index.py --split <split>`.

## Public API

| Module | Functions |
|---|---|
| `tfrecord` | `iter_records(path, *, check_data_crc=True, chunk_bytes=32 << 20) -> Iterator[bytes]`, `count_records(path) -> int`, `write_records(path, records) -> int` (atomic), `TFRecordError(path, offset, reason)` |
| `proto_io` | `parse_scenario(data, split, shard, rec, with_map=True) -> ScenarioArrays` |
| `store` | `write_part(scenarios, split, part, root=None) -> dict`, `read_part(split, part, root=None, with_map=True)`, `build_index / write_index / read_index(split, root=None)`, `load_scenario(uid, root=None, with_map=True, index=None)`, `part_path`, `index_path`, `list_parts` |
| `segments` | `window_from_segment(seg, start, length=91, *, uid, scenario_id, current_time_index=10)`, `link_by_fingerprint(fps, *, anchors=None, min_match=20) -> LinkResult`, `dedup_events(df, *, time_tol=5, max_span=None)` |
| `ingest` | `ingest_part(split, part, shard_paths, store_root=None, with_map=True, force=False, *, log_dir=None) -> dict`, `run_ingest(split, shard_ids=None, workers=3, ...) -> dict`, `plan_parts(...)`, `write_split_index(split, store_root=None, fast_dir=None)`, `lower_priority()` |

`root` / `store_root` default to `womdcut.paths.STORE` = `$WOMD_STORE_ROOT` (the SSD, `fast/store`, when
`env.sh` is sourced). A store part holds the scenarios of 10 consecutive shards (`part = shard // 10`).

## Conventions every later stage must respect

- **Index versus id.** `sdc_track_index` and `ttp_index` are indices into the track arrays;
  `objects_of_interest` and `object_id` are WOMD object ids.
- **Ids are not stable across copies.** A 9.1 s window and the 20 s segment it was cut from can give the
  same object different ids: in the 105 linked pilot pairs, 7.4% of window tracks had no id in the segment
  and the SDC's id differed in 9 pairs. Match objects across copies by their states, never by id.
- **Time.** Step `t` is at `timestamps[t]` (seconds from the first step). Frames can be missing from the log
  (`FLAG_TS_DROPPED`): over a 0.2 s timestamp step the displacement doubles, so the timestamps are right and
  every derivative must use them. `current_time_index` is −1 in 20 s segments (10 in 9.1 s windows): never
  use it as an index without checking.
- **Space.** Metres in the scenario's global frame, stored relative to `origin` (integer metres, float64);
  heading wrapped to [−π, π); NaN where a state is invalid. Velocities of perceived objects are derived
  from positions, the SDC's are not (pilot P8): recompute kinematics with one filter for every vehicle.
- **Map.** Lane-neighbour index ranges (`self/neighbor_start/end_index`) are inclusive at both ends and refer
  to the original polyline points; about 0.4% of neighbour entries are not mirrored by the other lane;
  about 0.2% of road lines and edges have fewer than 2 points; a stop sign can list no lanes.
- **Signals.** `map.sig_t` are step indices of the scenario. A window from `window_from_segment` shares the
  segment's map, so its signal rows stay on the segment timeline (`sig_t == t + start`).

## Flags on real data (pilot: 1,458 segments of `training_20s`, 4,899 windows of `training`)

| Flag | 20 s segments | 9.1 s windows | Meaning and rule |
|---|---|---|---|
| `FLAG_LEN_MISMATCH` | 0.2% | 0 | tracks hold more states than there are timestamps; the timestamps are the incomplete side, so the truncated tracks are misaligned: **exclude** |
| `FLAG_TS_IRREGULAR` | 10.3% | 3.3% | a step deviates from 0.1 s by more than 1 ms; mostly 1–5 ms jitter |
| `FLAG_TS_DROPPED` | 2.5% | 1.6% | a step longer than 0.15 s: a missing frame |
| `FLAG_SDC_GAPS` | 0.07% | 0 | the SDC track has invalid states |
| `FLAG_SDC_INVALID`, `FLAG_UNKNOWN_FIELDS` | 0 | 0 | |

## Verification on real data

- An independent walk of the raw protos (separate reader and code) agreed with `parse_scenario` on all
  389 compared scenarios from the three splits.
- Store round trip: every field of 75 real segments equals a direct parse (NaN-aware, dtype- and shape-strict).
- `link_by_fingerprint` reproduces the pilot's independent linkage exactly: 105 of 4,899 windows linked to
  a segment, the same offsets and match counts; window-to-window links agree as well (147 pairs).

## Performance (this machine, nice 19)

- Parsing with the map: 0.035 s per 20 s segment on average; the largest scenario seen (363 tracks × 199
  steps, 41,954 map points) 0.065 s. Without the map: 0.002–0.05 s.
- Ingest: a part of `training_20s` (10 shards, 0.95 GB raw, about 730 segments) takes 31 s in one worker,
  peak 270 MB, and becomes 0.22 GB of store (0.30 MB per segment).
- Linking 141,600 scenarios (20.7 million steps): 3.7 s and 0.8 GB.

## Known limitations

- `FLAG_LEN_MISMATCH` scenarios are truncated, not realigned; they are excluded instead.
- Windows that overlap by fewer than `min_match` = 20 steps are not linked (21 window pairs with 11
  shared steps in the pilot); event de-duplication across such windows needs a lower threshold.
- A part on disk is replaced by one made from fewer of its shards only with `--force`.
