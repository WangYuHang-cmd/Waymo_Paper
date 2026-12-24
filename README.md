# Waymo_Paper

Code for studying cut-in manoeuvres in front of the Waymo data-collection vehicle and in front of
surrounding vehicles, using the Waymo Open Motion Dataset (WOMD). It reproduces and extends

> A. Alhuraish, Y. Wang, H. Zhou, "Cut-In Gap Acceptance Toward Autonomous vs. Human-Driven Vehicles:
> Evidence from the Waymo Open Motion Dataset," ITSC 2026 (arXiv:2605.01485).

## What is in this repository

| Path | Content |
|---|---|
| `womdcut/` | Python package: TFRecord/proto reader (no TensorFlow), compact store, lane association, lane-change and cut-in detectors, opportunity (risk-set) builder, quality control, statistics and models |
| `scripts/` | Numbered stage scripts (`sNN_*.py`) that run the pipeline end to end |
| `configs/` | Run configurations and detector parameter grids |
| `tests/` | Unit tests on synthetic scenarios (no WOMD data needed) |
| `docs/` | Data specification, pilot report, decisions |
| `results/`, `figs/` | Aggregate tables, counts and figures |

The repository contains **no dataset content**. The Waymo Open Dataset licence does not allow
redistribution, so trajectories and per-frame data are never committed; event lists, where published,
contain identifiers only (scenario id, track id, frame index) so that licensed users can reproduce them.

## Data

WOMD v1.3.1, scenario format, from `gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario/`:
`training_20s` (all shards), `validation` (all shards) and the first 140 shards of `training`.
Access requires a Google account that has accepted the licence at <https://waymo.com/open>.
See `docs/DATA_ACCESS.md`.

The checks on external data (`scripts/s57` to `s64`, plan `prereg/EXTERNAL_PLAN.md`) use two more datasets, neither of which is
in this repository:

- nuPlan v1.1, the log databases of mini, val and test and the maps. nuPlan was accessed on 2026-12-21 and 2026-12-22 from
  <https://registry.opendata.aws/motional-nuplan>. It is available under CC BY-NC-SA 4.0 and the Motional Dataset Terms, for
  non-commercial use. What is given here are aggregate results and names of logs and tracks; Motional does not endorse this work.
- Third Generation Simulation Data (TGSIM), U.S. Department of Transportation, Federal Highway Administration, in the public
  domain, accessed on 2026-12-21: [I-294 L1](https://doi.org/10.21949/1404217), [I-294 L2](https://doi.org/10.21949/1404224),
  [I-90/I-94 stationary](https://doi.org/10.21949/1404218), [I-90/I-94 moving](https://doi.org/10.21949/1404212) and
  [I-395](https://doi.org/10.21949/1404222).

## Setup

```bash
source env.sh                     # paths, interpreter, caches
python scripts/s00_env_check.py   # verifies packages, protobuf backend, paths
pytest                            # synthetic tests
```

`env.sh` defines three locations: the code (`WOMD_CODE`), a capped directory on the system SSD for
frequently-read derived tables (`WOMD_FAST_ROOT`), and the data disk for raw files and all large
artefacts (`WOMD_DATA_ROOT`).

## Status

Work in progress. See `docs/STATUS.md` for the current stage and results.

## Acknowledgement

This work was made using the Waymo Open Dataset, provided by Waymo LLC under licence terms available
at <https://waymo.com/open>. Waymo describes the dataset as an unlabeled mixture of data collected in
manually-driven and autonomously-driven modes; nothing here should be read as a statement about the
behaviour or performance of any real-life vehicle.
