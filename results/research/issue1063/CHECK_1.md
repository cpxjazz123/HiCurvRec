# Issue #1063 acceptance checks

| id | check | evidence | status |
|---|---|---|---|
| C1 | v26 tree only; model 4/4 | #1062 tree manifest; no model edit | PASS |
| C2 | Stage2 single card, 1024×4, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; native log | PASS |
| C3 | SID hash/collision/occupancy/P/N/C/L1 signal | `STAGE2_EVIDENCE.json`; layer record | PASS |
| C4 | Stage3 single card 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; manifest | PASS |
| C5 | final metrics and layer hits | `STAGE3_EVIDENCE.json`; `LAYER_DIAGNOSIS.md` | PASS |
| C6 | compare 2,136; negative stop | `VERDICT.md` | PASS (NEGATIVE) |
| C7 | no Stage4/R2/replay/second seed/other motifs | run log | PASS |
| C8 | evidence directory | `results/research/issue1063/` | PASS |

Full hits 2,072; L1 12,290; L3 conditional 0.6444. Negative branch executed.
