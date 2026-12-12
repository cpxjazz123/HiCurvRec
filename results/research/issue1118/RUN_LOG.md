# Issue #1118 run log

Implementation + unit/DDP evidence; no training.

| step | action | result |
|---|---|---|
| copy | recip k64 baseline -> `TIGER_2018_graphrecip_v48_modesigned_rq` | done |
| arm identity | `ARM_NAME` and guard updated | done |
| mechanism | fixed G, signed mode curvature, per-mode gain | done |
| target | `43fceea0...` / `12d3d630...`, valid 2052 | written |
| zero gate | Phase 1 target arrays bitwise | tested |
| tests | v48 + full candidate suite | 70 passed |
| DDP | 4-rank gloo `scripts/ddp_smoke.py` | `DDP_OK world=4` |
| boundary | no Stage2/SID/Stage3/Stage4/R2 | respected |
