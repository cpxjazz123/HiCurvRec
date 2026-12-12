# Issue #1076 verdict - NEGATIVE (v33 L3 curvature target)

| metric | Phase 1 | v26 | v28 | v29 | v30 | v32 | v33 | v33 - Phase 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 1,775 | 1,808 | 1,913 | 1,881 | **2021** | **-115** |
| R@10 | 0.0862264 | 0.0836428 | 0.0716535 | 0.0729856 | 0.0772243 | 0.0759325 | **0.0815840** | -0.0046424 |
| L1 survived | 11,604 | 12,290 | 11,328 | 10,746 | 11,607 | 11,922 | 11622 | +18 |
| L2 survived | 3,732 | 4,235 | 3,561 | 3,403 | 3,921 | 3,788 | 3725 | -7 |
| L3 survived | 2,788 | 2,729 | 2,887 | 2,332 | 2,584 | 2,683 | 2653 | -135 |
| L3\|L2 | 0.7471 | 0.6444 | 0.8107 | 0.6853 | 0.6590 | 0.7083 | 0.7122 | -0.0349 |

## Decision

**NEGATIVE; stop the recip v33 target line.** `full=2021` is the best post-v26 result, but is still below v26 (2,072) and Phase 1 (2,136); L2 (3,725) is also slightly below Phase 1 (3,732). The negative stop condition is met.

Stage2 collision rose 0.04586 -> 0.04918 and L3 max bucket fell 97 -> 88; the target residual changed the codebook but did not lift full recall. No Stage4/R2/replay/second seed.
