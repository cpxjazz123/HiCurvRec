# Phase 1 Euclidean 5-motif single-card baselines

This directory is a convenience copy of the five Phase 1 **Euclidean** GraphCoord
single-card baselines. The canonical archived copies remain in
`stage2_RQ-VAE/_archive/`; this folder exists so the five motif codes can be read
and compared side by side.

| motif | tree | Phase 1 hits@10 | SID sha256 (prefix) |
|---|---|---:|---|
| wedge | `TIGER_2018_graphwedge_singlecard_calib_rq` | 1,981 | `37fd1903…` |
| m4 | `TIGER_2018_graphm4_singlecard_calib_rq` | 2,021 | `4e02f547…` |
| m3 | `TIGER_2018_graphm3_singlecard_calib_rq` | 1,778 | `019f29ed…` |
| recip | `TIGER_2018_graphrecip_k64_base_rq` | 2,136 | `221404d6…` |
| ffl | `TIGER_2018_graphffl_singlecard_calib_rq` | 1,769 | `81409248…` |

Machine-readable source: `results/research/issue991/BASELINE_BATCH_PHASE1.json`.
Stage3 `test_final.json` paths and the full SID SHA-256 values are recorded there
and in `results/research/issue1053/V23_HARM_DIAGNOSIS.json`.

## What is copied

- The five single-card calibration arms (`micro-batch 1024 × accumulation 4 =
  global 4096`, seed 42, 1000 epochs).
- `model/*.py` is byte-identical to the corresponding Phase 1 `graphcoord/` source
  tree for wedge/m4/m3/ffl. The recip k64 base uses the `issue956` k64 target
  lineage; `_archive/graphcoord/TIGER_2018_graphrecip_rq` is the older `issue500` recip
  source and is not this baseline.
- The trainer differs from the `graphcoord/` source only in `ARM_NAME` and the
  single-card accumulation plumbing; `tests/test_singlecard_accumulation.py`
  covers that.

## Important

Running a copied tree writes to `results/stage2_RQ-VAE/<ARM_NAME>/`, the same
result directory as the archived baseline. For a new run, create a new candidate
tree/ARM name; do not overwrite the Phase 1 evidence.
