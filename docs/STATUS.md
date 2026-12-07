# Status

Updated: 2026-12-07

## Stages

| Stage | Content | State |
|---|---|---|
| 0 | Repository, environment, download tooling | done |
| 1 | Pilot shards, TFRecord/proto parser, compact store, format checks (pilot report) | pilot report done (`docs/PILOT_REPORT.md`); parsing layer written and tested (344 synthetic tests pass), independent review not yet run; data not yet ingested |
| 2 | Lane association, lane-change/cut-in events, opportunity table, quality control | not started |
| 3 | Reproduction of the conference results (replica detector, reconciliation table) | not started |
| 4 | Freeze the analysis plan on a development subset | not started |
| 5 | Core analyses: accepted gaps, opportunity-level hazard, follower response | not started |
| 6 | Learning-based models: transfer test, causal ML, structural and leader-follower models | not started |
| 7 | Robustness, held-out replication, second dataset | not started |
| 8 | Manuscript | not started |

## Environment (verified)

- Python 3.12 venv layered on the base conda environment; protobuf 7.36 with the `upb` backend.
- Waymo scenario and map protos import without TensorFlow
  (`waymo-open-dataset-tf-2-12-0==1.6.7`, installed with `--no-deps`).
- Google Cloud CLI 594.0.1.

## Log

- 2026-12-01: repository created; environment and download scripts in place.
- 2026-12-01: pilot shards downloaded (20 / 10 / 10); format checks run on 9,333 real scenarios, see `docs/PILOT_REPORT.md`. Full download running (training_20s 92.5 GB, validation 41.2 GB, 140 shards of training).
- 2026-12-02: download finished for training_20s (1000/1000 shards), validation (150/150) and training shards 0–99. Shards 100–139 of training were added to the scope after the download had started and are still to be fetched.
- 2026-12-07: parsing layer committed: TFRecord reader/writer with CRC checks (`womdcut/tfrecord.py`), proto conversion (`proto_io.py`), Parquet compact store (`store.py`), synthetic scenes with analytic ground truth (`synth.py`), window-to-segment linkage and event de-duplication (`segments.py`), ingest driver (`ingest.py`, `scripts/s10_parse.py`, `s11_index.py`). The review run that was to check them stopped half-way (expired login) and will be re-run.

## Next steps

1. `python scripts/s01_download.py --all --split training` (shards 100–139, about 18 GB), then `python scripts/s02_verify_raw.py` (size and CRC32C of every raw shard).
2. Independent review of the parsing layer, then ingestion of the pilot shards and a comparison with the direct parse used in the pilot report.
3. Ingestion of all splits; stage 2 (lane association, events, opportunity table).
