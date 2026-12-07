# Issue #904 RUN_LOG — K_geo v30 第一段

Issue body sha256 `c0cb684a5ebfdfc5060c32f1d420b906956f19b91c33687764543467e49aa52e`.
INFRA_MODE=FROZEN; phase 1 only: no Stage2/SID/Stage3/Stage4.

## Log

- 2026-12-08: copied `graphcoord/TIGER_2018_graphwedge_rq` file-by-file to
  `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v30_rq/` (16 files, `__pycache__` excluded);
  added `geokernel_v30_wedge.py` (v28 scoring + v30 caps), `curvdiff_v30.py`, `zero_diag_v30.py`,
  rewired `train_rqvae.py` (ARM/import/identity/head schema), v30 tests + build script + MECHANISM.md.
