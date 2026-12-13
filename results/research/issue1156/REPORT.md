# Issue #1156 report - v60g single-card run

## Result

| metric | Phase 1 | v60g | delta |
|---|---:|---:|---:|
| L1 | 11,604 | **10,410** | -1,194 |
| L2 | 3,732 | 2,982 | -750 |
| L3 | 2,788 | 2,375 | -413 |
| full | 2,136 | **1,857** | **-279** |
| L2\|L1 | 0.321613 | 0.286455 | -0.035158 |
| L3\|L2 | 0.747053 | 0.796445 | +0.049393 |
| R@10 | 0.086226 | 0.074964 | -0.011263 |

## Verdict

**INVALID_PREFIX_COUNT_FREEZE.** Stage2 export is exact (`0/9,922` L1 mismatch,
`stage2_changed=0`), so the failure is not an export rewrite. Stage3's L1 hit
count under the new SID is 10,410, not the gate's 11,604; gate 1 applies.
`full=1,857 <= 2,136` also misses the positive gate. This is not a valid negative
because the L1 prefix-count gate did not pass. No second run, no Stage4/R2.

`COUNT_ONLY` has no per-query predictions; pure-query half-split is
`ATTRIBUTION_UNDERPOWERED`/not available, so only the merged gate is reported.
