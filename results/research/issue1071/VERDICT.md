# Issue #1071 verdict - NEGATIVE (v30 stop-gradient L3 usage)

| metric | Phase 1 | v26 | v28 | v29 | v30 | v30 - Phase 1 |
|---|---:|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 1,775 | 1,808 | **1913** | **-223** |
| R@10 | 0.0862264 | 0.0836428 | 0.0716535 | 0.0729856 | **0.0772243** | -0.0090021 |
| L1 survived | 11,604 | 12,290 | 11,328 | 10,746 | 11607 | +3 |
| L2 survived | 3,732 | 4,235 | 3,561 | 3,403 | 3921 | +189 |
| L3 survived | 2,788 | 2,729 | 2,887 | 2,332 | 2584 | -204 |
| L3\|L2 | 0.7471 | 0.6444 | 0.8107 | 0.6853 | 0.6590 | -0.0881 |

## Decision

**NEGATIVE; stop the v30 recip pilot.** `full=1913` is below v26 (2,072) and
Phase 1 (2,136), so the negative stop condition is met. v30 is the best of the
three post-v26 L3 attempts (v28 1,775, v29 1,808, v30 1,913), and its Stage2
diagnostics are healthier: L3 max bucket 97 -> 64, L3 collision 0.04586 ->
0.04334, L1 11,607 (about Phase 1) and L2 3,921 (above Phase 1). But full-SID
recall still does not clear v26.

No Stage4/R2/replay/second seed was run.
