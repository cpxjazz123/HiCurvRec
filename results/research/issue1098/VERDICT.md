# Issue #1098 verdict - COMPLETED (negative experiment)

| requirement | actual | evidence | status |
|---|---|---|---|
| Stage2 summary gate/K/W/target + stage2_metrics | gate 1; K 4.44e-13..0.9485; W 7,156; digest `6a3cb1f2...` | `STAGE2_EVIDENCE.json` | PASS |
| export differing_items | 0 | `STAGE2_EVIDENCE.json` | PASS |
| Stage3 count-only layer_hits | `stage3_count_only=true`; n_eval 24,772 | `STAGE3_EVIDENCE.json` | PASS |
| evidence in issue dir | yes | `results/research/issue1098/` | PASS |
| no runtime/assets/Stage3 entry change | yes | git status | PASS |
| no Stage4/R2/replay/multi-seed | none | `RUN_LOG.md` | PASS |
| pre-registered outcome | full 1,888 <= 2,136; L1 loss 1,114 >100 | `STAGE3_COMPARISON.json` | **NEGATIVE** |

Decision: permanently stop the curvature edge-weight family.  Node-factor
weights did not preserve L1; they produced the largest prefix loss in the family.
No parameter/structure variants.
