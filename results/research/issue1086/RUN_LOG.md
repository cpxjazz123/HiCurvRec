# Issue #1086 run log

Issue: `#1086` - m4-v1 implementation, no training. INFRA_MODE: `FROZEN`.

| step | command | result |
|---|---|---|
| source copy | `cp -a stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq stage2_RQ-VAE/TIGER_2018_graphm4_v1_l3bias_rq` | 10 changed paths; `model/*.py` 4/4 equal |
| identity | `target_identity.json` from frozen target/graph/calibration hashes | target `adda84...`, calibration `b04467...`, graph `21307...` |
| g=0/ON probe | `V1.build_targets(gain=0.0/0.1)` | g=0 bitwise; ON target built; kernel active |
| pytest candidate | `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphm4_v1_l3bias_rq/tests -q` | **57 passed in 108.28s**, exit 0 |
| DDP gloo | `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4`, exit 0 |
| export load | `test_export_load_smoke` | PASS; L1 buffers stripped, L3 buffers non-persistent |
| model invariance | `BASELINE_MANIFEST.json` | `model_files_equal=true` |

No Stage2/SID/Stage3/Stage4/R2 and no training.

## Changed paths

`curvdiff_m4.py` (copied frozen helper), `zero_diag.py` (copied frozen helper),
`geokernel_v1_m4.py` (frozen v20 kernel + m4 identity/edge accessor),
`v26_l1assign.py` (ported L1 prior, m4 target/graph),
`v1_l3bias.py` (L3 bias, no residual loss), `train_rqvae.py` (wiring),
`target_identity.json`, `tests/conftest.py`, `tests/test_v1_l3bias.py`,
`tests/test_v1_mutations.py`.

## First probe note

The first manual probe hit a `content_digest` use-after-close bug in the new
`V1.build_targets`; fixed before the recorded tests. It is not part of the
accepted evidence.
