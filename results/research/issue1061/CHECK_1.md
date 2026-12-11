# Issue #1061 acceptance checks

| id | check | evidence | status |
|---|---|---|---|
| C1 | only `TIGER_2018_graphrecip_v25_l1preserve_active_rq`; model 4/4 | `STAGE2_EVIDENCE.json`, `TREE_MANIFEST.json` | PASS |
| C2 | Stage2 single card, 1024×4, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; native log | PASS |
| C3 | Stage3 single card 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; manifest | PASS |
| C4 | SID hash/collision/occupancy/P/N/C/edge distribution | `STAGE2_EVIDENCE.json`; `stage2_metrics/3b106...json` | PASS |
| C5 | final metrics and layer hits | `STAGE3_EVIDENCE.json`; `LAYER_DIAGNOSIS.md` | PASS |
| C6 | compare 2,136; negative stop | `VERDICT.md` | PASS (NEGATIVE) |
| C7 | no Stage4/R2/replay/second seed/other motifs | run log | PASS |
| C8 | no model/frozen-target/runtime edits | model 4/4; diff limited to wiring | PASS |
| C9 | evidence directory | `results/research/issue1061/` | PASS |

Stage2 result: 2,028 full hits, L1 10,309. Negative; stop executed.
