# Status

Updated: 2026-12-01

## Stages

| Stage | Content | State |
|---|---|---|
| 0 | Repository, environment, download tooling | done |
| 1 | Pilot shards, TFRecord/proto parser, compact store, format checks (pilot report) | pilot report done (`docs/PILOT_REPORT.md`); store in progress |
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
