# Status

Updated: 2026-12-17

## Stages

| Stage | Content | State |
|---|---|---|
| 0 | Repository, environment, download tooling | done |
| 1 | Pilot shards, TFRecord/proto parser, compact store, format checks | done: 182,967 scenarios in the store (`docs/PARSE_LAYER.md`, `docs/PILOT_REPORT.md`) |
| 2 | Lane association, lane-change events, followers and gaps, event table | event table and opportunity rows (full risk set) for the 20 s segments (`docs/EVENTS.md`); review tool not started |
| 3 | Reproduction of the conference results (replica detector, reconciliation table) | done (`docs/REPLICATION.md`): not reproduced under the protocol; the readings that reproduce it do so through detector artefacts and scenario mining |
| 4 | Freeze the analysis plan on a development subset | done: `prereg/ANALYSIS_PLAN.md`, tag `prereg-v1` (2026-12-14) |
| 5 | Core analyses: accepted gaps, opportunity-level hazard, follower response | confirmation run done (`docs/CONFIRMATION.md`): H1-H5 all differences in the bullying direction; deviations D1 (memory) and D2 (overlapping segments, post hoc) |
| 6 | Learning-based models: transfer test, causal ML, structural and leader-follower models | not started |
| 7 | Robustness, held-out replication, second dataset | validation replication done (`docs/VALIDATION.md`, tag `prereg-v1-validation`): H1-H5 each met the criterion of plan section 9; second dataset not started |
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

- 2026-12-08: all three splits ingested into the store on the SSD (70,541 + 44,097 + 68,329 scenarios, 0 failures, every record's CRC checked). Stage 2 modules written and tested on synthetic ground truth: kinematics, lane graph, lane association, lane changes, followers and gaps; event table built for all 20 s segments (130,839 valid lane changes). Replica of the conference detector and its replication protocol committed before any result.
- 2026-12-08: first look on the development subset (`docs/EVENTS.md`): the raw contrast of the conference paper reappears with the map-based detector. In this subset it is accounted for by Waymo's scenario mining: cut-ins in which cutter and follower are the mined pair have a gap near 6.8 m whoever the follower is, and they make up 54% of the cut-ins in front of the SDC against 24% of the others; among lane changes that were not mined the gaps do not differ. Exploratory, 15% of the data; to be confirmed on the rest under a frozen plan.

- 2026-12-08: replication under the protocol committed beforehand (`docs/REPLICATION.md`). The pre-specified reading of the paper's detector gives +1.1 m instead of −1.99 m (6 of 7 criteria fail); 88% of 392 readings give a negative difference. Reconciled with the map-based lane changes, the readings that reproduce the published difference report mostly non-cut-ins in front of other vehicles and find real cut-ins in front of the SDC 2.5 times as often; among real cut-ins the difference is about −0.5 m.
- 2026-12-13: readings of the paper's detector that keep ordinary lane changes (`docs/REPLICATION.md` 3.6): 91 of 288 reproduce the published pattern on the windows, with 2-4 times the published counts. On development segments most of the difference is made by the event sample (non-cut-ins in front of other vehicles, unequal detection, mined pairs with equal gaps); among cut-ins the selection did not touch the subset cannot exclude about -1.5 m, and cut-ins with exactly one mined participant show about -2 m. Numbers checked by an independent recomputation and an adversarial review.
- 2026-12-13: journal direction set with the authors: human drivers and the SDC ("is the AV bullied?"), adding a tailgating analysis, without a correction framing for the conference version. Car-following episodes extracted for all 20 s segments with the standard criteria (`womdcut/following.py`). Development subset (`docs/TAILGATING.md`): drivers keep about 10-16% longer headways behind the SDC than behind other vehicles, in every stratum and variant; the overtake-and-cut-back pattern behind the SDC is concentrated in mined interactions.
- 2026-12-14: analysis plan frozen (`prereg-v1`) after three independent reviews; confirmation run of H1-H5 (`docs/CONFIRMATION.md`).
- 2026-12-17: WOMD segments of one drive can overlap in time (7.1% of `training_20s` segments share >= 2 s with another); post hoc deviation D2 shows the confirmed results unchanged. Validation windows linked and stitched into pseudo-segments (`womdcut/stitch.py`), validation guard and criterion script added.

- 2026-12-17: validation plan frozen (`prereg-v1-validation`, after three review rounds) and run once: H1-H5 each met the criterion (H1 1.74 [1.44, 2.11]; Holm on the validation split alone: H1 difference, H2-H5 inconclusive at its precision) (`docs/VALIDATION.md`).

## Next steps

1. The manuscript (T-ITS), from the confirmed results and the replication; the paper direction and title with the authors.
2. Optional: a second dataset (nuPlan or TGSIM), decided with the authors.
