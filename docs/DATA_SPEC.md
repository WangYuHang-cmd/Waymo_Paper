# Data specification

## Pipeline layers

```
raw TFRecord shards            $WOMD_DATA_ROOT/raw/womd_v1_3_1/scenario/<split>/
   | womdcut.tfrecord + womdcut.proto_io            (s10_parse)
compact store                  $WOMD_STORE_ROOT/<split>/{tracks,maps}/part-NNN.parquet
   | womdcut.store.load_scenario -> ScenarioArrays  (womdcut/scenario.py is the contract)
derived tables                 events, opportunities, time series (later stages)
```

The compact store is read by every later stage, so `env.sh` puts it on the system SSD
(`WOMD_STORE_ROOT=$WOMD_FAST_ROOT/store`, about 50 GB); without that variable it is `$WOMD_DATA_ROOT/store`.
To move it, set `WOMD_STORE_ROOT` and re-run `s10_parse.py` and `s11_index.py` (or move the directory).
While the store is on the SSD, `s10_parse.py` starts only the parts that fit the SSD budget
(`WOMD_FAST_CAP_GB`, `WOMD_SSD_MIN_FREE_GB`; see `womdcut/paths.py`).

## In-memory contract

`womdcut.scenario.ScenarioArrays` and `MapArrays`. Read the docstrings there; they define units,
frames, index-vs-id conventions and flag bits. Two flags matter for every analysis: scenarios with
`FLAG_LEN_MISMATCH` (0.2% of 20 s segments; their tracks are misaligned with their timestamps) are
excluded, and `FLAG_TS_DROPPED` (about 2.5%) marks missing frames, which is why derivatives always use
the timestamps.

## Scenario key

`uid = split_code << 24 | shard << 14 | record_index` (uint32). Split codes: `training_20s` 1,
`training` 2, `validation` 3, `synthetic` 9. `record_index` is the position of the scenario inside its
shard. The key is deterministic, so any table can be joined back to the raw file.

## Compact store

One Parquet row per scenario; array-valued fields are stored flattened (C order) as list columns, with
the shape recoverable from `n_tracks`, `n_steps`, `n_features`, `n_points`. A part file holds the
scenarios of 10 consecutive shards. Compression is zstd; float columns use byte-stream-split encoding.
Row groups are small (16 scenarios) so one scenario can be read without loading the whole file.

### `tracks/part-NNN.parquet`

| Column | Type | Content |
|---|---|---|
| `uid` | uint32 | scenario key |
| `scenario_id` | string | WOMD scenario id |
| `shard`, `rec` | uint16 | location in the raw data |
| `n_tracks`, `n_steps` | uint16 | N, T |
| `current_time_index`, `sdc_track_index` | int16 | as in the proto (`-1` if absent) |
| `flags` | uint16 | `FLAG_*` bits |
| `origin` | list<float64>[3] | integer-valued metres |
| `timestamps` | list<float64>[T] | seconds |
| `objects_of_interest` | list<int32> | object ids |
| `ttp_index`, `ttp_difficulty` | list<int32> | tracks to predict |
| `object_id` | list<int32>[N] | `Track.id` |
| `object_type` | list<uint8>[N] | 1 vehicle, 2 pedestrian, 3 cyclist, 4 other |
| `valid` | list<uint8>[N*T] | 1 where the state is valid |
| `x`, `y`, `z` | list<float32>[N*T] | box centre relative to `origin`; NaN where invalid |
| `length`, `width`, `height` | list<float32>[N*T] | box dimensions |
| `heading` | list<float32>[N*T] | radians, wrapped to [-pi, pi) |
| `vx`, `vy` | list<float32>[N*T] | velocity along the global axes |
| `fp_sdc`, `fp_dims` | list<uint64>[T] | fingerprints (`womdcut/fphash.py`) |

### `maps/part-NNN.parquet`

One row per scenario with the fields of `MapArrays`, each as a flattened list column with the same
name (`points` is stored as `[P*3]`, `sig_stop_xy` as `[G*2]`), plus `uid`, `n_features`, `n_points`.

### `index/<split>.parquet`

One row per scenario: `uid`, `scenario_id`, `part`, `row` (position inside the part file), `n_tracks`,
`n_steps`, `n_features`, `sdc_track_index`, `flags`, `n_vehicles`, and the SDC's speed summary used
for the conference paper's scenario filter. Small enough to keep on the SSD.

## What never enters the repository

Raw shards, the compact store and every per-frame derived table stay on the local disks (data disk or
SSD). The repository holds code and aggregates only.
