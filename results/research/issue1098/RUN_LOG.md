# Issue #1098 run log

INFRA_MODE: `FROZEN`; owner approval comment 2026-12-12T11:47Z.

| step | command | result |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v39_nodepot_rq` | run `stage2_9eb1b8bd09f9417eb799b7fc9f78c28e` |
| Stage2 complete | 1000 epochs, exit 0 | SID `b5c1e2ab...`; collision 0.0486797; gate 1 |
| metadata | `nodepot_metadata.json` | K [4.44e-13, 0.9485]; W 7,156; max 1 |
| SID record | `stage2_layers.py` | stage2_metrics written |
| archive binding | `archive_audit.create_binding` | `result/archive_binding.json` |
| Stage3 start | `stage3_start` | protocol OK; quality gate allowed; count-only |
| Stage3 | running | 150 epochs |

## Completion

- Stage3 `Dec-12-2026_23-02-10`: 150 epochs, count-only, exit 0.
- Layer hits: L1 10,490; L2 2,937; L3 2,379; full 1,888.
- Stage2 frozen after Stage3: `changed=0`.
- Decision: **NEGATIVE; permanently stop edge-weight family**.
