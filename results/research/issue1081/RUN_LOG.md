# Issue #1081 run log

| step | command | evidence |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v34_l3guard_rq` | run `stage2_037054dbc32543f59411119197766942` |
| Stage2 complete | 1000 epochs, exit 0 | collision 0.04686555130014114 |
| Phase A/B check | metrics | L3 loss 0 before 500, 1.74e-05 at 1000 |
| SID record | `stage2_layers.py` | `STAGE2_LAYERS.json`, SID sha `3839f494...` |
| Stage3 start | `stage3_start` | pid 284165, gate passed |

## Stage3 result

- Run `Dec-12-2026_12-46-36`; `rank_mismatches=0`; full 1,665; R@10 0.0672130.
- Stage2 hash comparison: `changed=0`.
- Decision: NEGATIVE_STOP; stop L3 residual family.
