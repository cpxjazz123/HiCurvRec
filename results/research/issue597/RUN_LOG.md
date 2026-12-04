# Issue #597 run log
`FROZEN`. Trees: `TIGER_2018_graphwedge_conformalpt_rq`, `TIGER_2018_graphm3_conformalpt_rq`.
Target: existing `#579` zero-diagonal signed Ricci coordinates.
Tests: wedge 49 passed/1 skipped; m3 56 passed. Both four-rank smokes `DDP_OK` with bitwise
equal `raw_c`, `running_rms_l1/l2`, codebooks and head.
Stage2 A first attempt `stage2_1b09c834...` failed on a DDP `model.rq` attribute bug; fixed to `raw_module.rq`; restarted as `stage2_7ff08bd90b39403e8bbb6dbab60fe13b`, collision 0.0369885, l1_hard_er 20.4556.
Stage3 A `Dec-04-2026_11-51-58`, hits 2484, R@10 0.1002745, gate A PASS; Stage4 PASS; R2 295.
Stage2 B `stage2_c974dce814fb4b608634e75f99c01287`, collision 0.0794195; Stage3 B `Dec-04-2026_12-10-06`, hits 2303, R@10 0.0929679; gate B FAIL; Stage4 PASS; R2 296.
A first failure 12135/7865/1486/802; B 12005/8210/1357/897. H1 INCONCLUSIVE; H2/H3 SUPPORTED.
