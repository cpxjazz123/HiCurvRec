# Issue #1090 verdict - COMPLETED (negative experiment)

| requirement | actual | evidence | status |
|---|---|---|---|
| Stage2 item_sids + summary gate/l1/l3_target + stage2_metrics | present | `STAGE2_EVIDENCE.json` | PASS |
| gate=1; L1 0.05; residual nonzero; digest; differing_items | 1.0; 0.05; active; `76589bf8...`; 0 | `STAGE2_EVIDENCE.json` | PASS |
| Stage3 layer_hits (n_eval, L1/L2/L3/full, first-loss, ratios) | present | `STAGE3_EVIDENCE.json` | PASS |
| count-only accepted | `stage3_count_only=true` | owner issue text | PASS |
| evidence in issue dir | yes | `results/research/issue1090/` | PASS |
| no runtime/assets/Stage3 entry changes | no code changed by this issue | git status | PASS |
| no Stage4/R2/replay/multi-seed | none | `RUN_LOG.md` | PASS |
| pre-registered outcome | full 1,957 <= 2,021 | `STAGE3_COMPARISON.json` | **NEGATIVE** |

Decision: stop m4; no wedge/ffl/m3.  The residual improved the conditional
L3|L2 vs v1 but not enough to exceed Phase 1 full.
