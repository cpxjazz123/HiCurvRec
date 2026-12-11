## Result: NEGATIVE (first-negative stop)

| metric | Phase 1 recip | v24 recip | delta |
|---|---:|---:|---:|
| Stage3 full hits@10 | **2,136** | **1,953** | **-183** |
| R@10 | 0.086226 | 0.078839 | -0.007387 |
| R@5 | 0.072178 | 0.065679 | -0.006499 |
| NDCG@10 | 0.066848 | 0.060391 | -0.006456 |

Layer diagnosis (same-run `decode_trace.npz`, no replay):
- L1 survived: 11,604 → 9,957 (-1,647)
- L2 survived: 3,732 → 3,229 (-503)
- L3 survived: 2,788 → 2,515 (-273)
- full: 2,136 → 1,953 (-183)
- `L2|L1`: 0.3216 → 0.3243; `L3|L2`: 0.7471 → 0.7789

The failure is primarily **L1 coverage**; later conditional retention is slightly better. Per the issue, no later motif, Stage4, R2, replay, second seed, or second formal run was executed.

Stage2: run `stage2_4ef672ac6a7243b6871ef8b295517376`, 1000 epochs, single card, SID `69920877…`, collision 0.037996. Stage3: 150 epochs, single card, R@10 0.078839, trace `rank_mismatches=0`.

Evidence: `results/research/issue1059/{STAGE2_EVIDENCE.json,STAGE3_EVIDENCE.json,LAYER_DIAGNOSIS.md,VERDICT.md,REPORT.md,CHECK_1.md}`; Stage3 `test_final.json` and `decode_trace.npz` under the run directory. Post-refactor runtime repairs required for dispatch are disclosed in `VERDICT.md` (no model/frozen-target change). No further run is authorized by this negative branch.
