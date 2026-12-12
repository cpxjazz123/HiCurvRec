# Issue #1094 run log

INFRA_MODE: `FROZEN`; owner acceptance count-only Stage3.

| step | command | result |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v38_twohop_rq` | run `stage2_48c40d2d07154d268f946137832efaa6` |
| Stage2 complete | 1000 epochs, exit 0 | SID `4f1a884f...`; collision 0.0514009; gate 1 |
| metadata recovery | `twohop_metadata.json` from target/graph/calibration | W1 7,156; W2 added 101,352; W 108,508 |
| SID record | `stage2_layers.py` | `stage2_metrics/4f1a884f...json` |
| archive binding | `archive_audit.create_binding` | `result/archive_binding.json` |
| Stage3 start | `stage3_start` | protocol OK; quality gate allowed; count-only |
| Stage3 | running | 150 epochs |

## Completion

- Stage3 `Dec-12-2026_20-02-45`: 150 epochs, count-only, exit 0.
- Layer hits: L1 11,408; L2 3,623; L3 2,685; full 2,096.
- Stage2 frozen after Stage3: `changed=0`.
- Decision: **NEGATIVE; stop two-hop family**.
