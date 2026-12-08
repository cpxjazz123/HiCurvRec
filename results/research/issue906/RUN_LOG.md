# Issue #906 RUN_LOG — K_geo v28 横向迁移至 graphm4(第一段)

Issue body sha256 `108bf443911978823ec9c2d10cfa205cf808ccd59a551d68f7ad1b04fbe1f813`.
INFRA_MODE=FROZEN; phase 1 only: no Stage2/SID/Stage3/Stage4.

## Log

- 2026-12-08: copied `graphcoord/TIGER_2018_graphm4_rq` file-by-file (16 files); added
  `geokernel_v28_m4.py` (v28 formula, m4 calibration/adjacency), `curvdiff_m4.py`, `zero_diag_m4.py`,
  rewired `train_rqvae.py` (ARM/import/identity/mechanism/head schema), tests + build script.
