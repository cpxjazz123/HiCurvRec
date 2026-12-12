# Issue #1116 run log

Implementation + unit/DDP evidence; no training.

| step | action | result |
|---|---|---|
| copy | recip k64 baseline -> `TIGER_2018_graphrecip_v47_curvspec_rq` | done |
| arm identity | `ARM_NAME` and guard updated | done |
| mechanism | fixed G, curvature mean, spectral low-pass, k64 standardization | done |
| target | `8e2e68ec...` / `6e78269d...`, valid 2052 | written |
| zero gate | Phase 1 target arrays bitwise | tested |
| tests | v47 + full candidate suite | 70 passed |
| DDP | 4-rank gloo `scripts/ddp_smoke.py` | `DDP_OK world=4` |
| boundary | no Stage2/SID/Stage3/Stage4/R2 | respected |
