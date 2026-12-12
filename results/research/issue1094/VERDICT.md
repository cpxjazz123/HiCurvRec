# Issue #1094 verdict - COMPLETED (negative experiment)

| requirement | actual | evidence | status |
|---|---|---|---|
| Stage2 item_sids + summary gate/W1/W2/W/target_digest + metrics | present | `STAGE2_EVIDENCE.json` | PASS |
| gate=1; W2 long-range increase; W' positive/bounded/symmetric/zero diag/max=1 | 1; +101,352; max 1; min 0.0164; symmetric; diag 0 | `STAGE2_EVIDENCE.json` | PASS |
| export differing_items | 0 | `STAGE2_EVIDENCE.json` | PASS |
| Stage3 count-only layer_hits | `stage3_count_only=true`; layer_hits present | `STAGE3_EVIDENCE.json` | PASS |
| evidence in issue dir | yes | `results/research/issue1094/` | PASS |
| no runtime/assets/Stage3 entry changes | no code changed by this issue | git status | PASS |
| no Stage4/R2/replay/multi-seed | none | `RUN_LOG.md` | PASS |
| pre-registered outcome | full 2,096 <= 2,136 | `STAGE3_COMPARISON.json` | **NEGATIVE** |

Decision: stop the two-hop family; no parameter variants.  Two-hop edges were
active but all layer hits fell; the mechanism is not beneficial on recip.
