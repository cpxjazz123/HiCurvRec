# Issue #1087 verdict - COMPLETED (negative experiment)

| requirement | actual | evidence | status |
|---|---|---|---|
| Stage2 item_sids + summary gate/l1/l3 + stage2_metrics | present | `STAGE2_EVIDENCE.json`; `stage2_metrics/069719...json` | PASS |
| gate=1, L1 0.1, L3 0.1, context fingerprint, export differing | gate 1; 0.1/0.1; `781820...`; 0 | `STAGE2_EVIDENCE.json` | PASS |
| Stage3 layer_hits, n_eval | `L1=11,667`, `L2=3,615`, `L3=2,473`, `full=1,970`, n_eval=24,772 | `STAGE3_EVIDENCE.json` | PASS |
| owner-updated count-only acceptance | `stage3_count_only=true`; no trace required | issue comment 2026-12-12T05:56Z | PASS |
| evidence in issue dir | yes | `results/research/issue1087/` | PASS |
| no public runtime/assets/Stage3 entry changes | no code changed by this issue | git status of issue paths | PASS |
| no Stage4/R2/replay/multi-seed | none | `RUN_LOG.md` | PASS |
| pre-registered outcome | `full 1,970 <= 2,021` | `STAGE3_COMPARISON.json` | **NEGATIVE** |

## Decision

Negative.  Stop m4; do not implement wedge/ffl/m3.  Layer diagnosis: the L1
prior transfers positively (L1 +1,307, L2 +270), but the L3 bias lowers
L3|L2 by 0.0714 and removes 51 full hits.  No Stage4/R2/replay/second seed.
