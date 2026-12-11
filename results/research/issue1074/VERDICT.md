# Issue #1074 verdict - NEGATIVE (v32 full-SID trigram regularizer)

| metric | Phase 1 | v26 | v28 | v29 | v30 | v32 | v32 - Phase 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,072 | 1,775 | 1,808 | 1,913 | **1881** | **-255** |
| R@10 | 0.0862264 | 0.0836428 | 0.0716535 | 0.0729856 | 0.0772243 | **0.0759325** | -0.0102939 |
| L1 survived | 11,604 | 12,290 | 11,328 | 10,746 | 11,607 | 11922 | +318 |
| L2 survived | 3,732 | 4,235 | 3,561 | 3,403 | 3,921 | 3788 | +56 |
| L3 survived | 2,788 | 2,729 | 2,887 | 2,332 | 2,584 | 2683 | -105 |
| L3\|L2 | 0.7471 | 0.6444 | 0.8107 | 0.6853 | 0.6590 | 0.7083 | -0.0388 |

## Decision

**NEGATIVE; stop the v32 trigram-regularizer family.** `full=1881` is below v26 (2,072)
and Phase 1 (2,136), so the negative stop condition is met.

Stage2 trigram max bucket improved 13 -> 11, but global trigram collision rose
0.04586 -> 0.04979 and prefix count rose 5,945 -> 6,090; the Stage3 L1/L2/L3
survival did not recover enough. No Stage4/R2/replay/second seed was run.
