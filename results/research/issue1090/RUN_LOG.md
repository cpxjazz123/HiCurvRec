# Issue #1090 run log

INFRA_MODE: `FROZEN`; owner acceptance count-only Stage3.

| step | command | result |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphm4_v2_l3residual_rq` | run `stage2_5000556deecc47f1a21013f07821771a` |
| Stage2 complete | 1000 epochs, exit 0 | SID collision 0.0406168; gate 1 |
| SID record | `stage2_layers.py` | stage2_metrics written |
| archive binding | `archive_audit.create_binding` | `result/archive_binding.json` |
| Stage3 start | `stage3_start` | protocol OK; count-only; quality gate allowed |
| Stage3 | running | 150 epochs |

## Completion

- Stage3 `Dec-12-2026_18-14-33`: 150 epochs, count-only, exit 0.
- Layer hits: L1 10,620; L2 3,345; L3 2,497; full 1,957.
- Stage2 frozen after Stage3: `changed=0`.
- Decision: **NEGATIVE; stop m4**.
