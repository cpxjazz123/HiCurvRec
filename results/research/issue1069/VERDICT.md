# Issue #1069 verdict - NEGATIVE (v29 discriminative L3 calibration)

| metric | Phase 1 | v26 | v28 | v29 | v29 - Phase 1 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 1,775 | **1808** | **-328** |
| R@10 | 0.0862264 | 0.0836428 | 0.0716535 | **0.0729856** | -0.0132408 |
| L1 survived | 11,604 | 12,290 | 11,328 | 10746 | -858 |
| L2 survived | 3,732 | 4,235 | 3,561 | 3403 | -329 |
| L3 survived | 2,788 | 2,729 | 2,887 | 2332 | -456 |
| L3\|L2 | 0.7471 | 0.6444 | 0.8107 | 0.6853 | -0.0618 |

## Decision

**NEGATIVE; stop the v29 recip pilot.** `full=1808` is below v26 (2,072) and Phase 1
(2,136). Collision was held at the v26 value and only 55 L3 tokens changed, but
L1/L2 beam survival fell further (L1 10,746 vs v26 12,290; L2 3,403 vs 4,235);
the L3|L2 rate (0.6853) also remains below Phase 1 (0.7471).

The discriminative budget prevented the v28 collision blow-up but did not buy
full-SID recall: changing L3 tokens still changes the joint beam likelihood,
and the small number of recalibrated tokens is not aligned with the beam's
prefix survival. No Stage4/R2/replay/second seed was run.
