# Issue #1067 verdict - NEGATIVE (v28 post-hoc L3 calibration)

| metric | Phase 1 | v26 | v27 | v28 | v28 - Phase 1 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 1,904 | **1775** | **-361** |
| R@10 | 0.0862264 | 0.0836428 | 0.0768610 | **0.0716535** | -0.0145729 |
| L1 survived | 11,604 | 12,290 | 11,717 | 11328 | -276 |
| L2 survived | 3,732 | 4,235 | 3,904 | 3561 | -171 |
| L3 survived | 2,788 | 2,729 | 2,538 | 2887 | +99 |
| L3\|L2 | 0.7471 | 0.6444 | 0.6501 | **0.8107** | +0.0636 |

## Decision

**NEGATIVE; stop the recip pilot.** `full=1,775` is below v26 (2,072) and Phase 1 (2,136), and L1/L2 both fall.

## What the diagnosis says

Stage2 L1/L2 prefixes are **bitwise v26** (`l1_equal=1.0`, `l2_prefix_equal=1.0`), so the
Stage3 L1/L2 loss is not caused by a different Stage2 L1/L2 table. The only changed
input is 264 L3 tokens; the calibration raises L3 collision from 0.0459 to 0.0667
and improves L3|L2 (0.6444 -> 0.8107) while collapsing L1/L2 beam survival.
The L3 remap changes the joint SID token likelihood used by the T5 beam, so a
better conditional L3 rate is not sufficient when the L3 code space becomes
less discriminative.

No Stage4/R2/replay/second seed was run. The post-hoc L3 target-centroid path
is closed for recip.
