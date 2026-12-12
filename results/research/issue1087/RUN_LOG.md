# Issue #1087 run log

INFRA_MODE: `FROZEN`.  Owner acceptance update: count-only Stage3; no trace.

| step | command | result |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphm4_v1_l3bias_rq` | run `stage2_b5747115b60b41f49881153a3f38edb9`, single card |
| Stage2 complete | 1000 epochs, exit 0 | SID `069719ec...`; collision 0.0448498; gate 1 |
| SID record | `stage2_layers.py` | `stage2_metrics/069719...json` |
| archive binding | `archive_audit.create_binding` | `result/archive_binding.json` |
| Stage3 start | `stage3_start` | protocol OK; SID quality gate allowed; count-only |
| Stage3 complete | 150 epochs, exit 0 | `test_final` `a010eff8...`; layer_hits present |
| Stage2 frozen | before/after hash set | `changed=0` |
| Decision | full 1,970 <= 2,021 | **NEGATIVE; stop m4** |

No Stage4/R2/replay/second seed.
