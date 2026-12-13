# Issue #1141 verdict - UNSTABLE

Pre-registered gate:

| condition | value | pass |
|---|---:|---|
| support items >= 100 | 2,052 | yes |
| support edges >= 100 | 3,578 | yes |
| `0.03 <= reassigned_fraction <= 0.10` | 0.515107 | **no** |
| cut reduction >= 0.05 | 0.558508 | yes |
| advantage over controls >= 0.02 | 0.026020 | yes |
| Jaccard(global shuffle) <= 0.8 | 0.763423 | yes |
| Jaccard(degree-matched) <= 0.8 | 0.859279 | **no** |

Two independent gates fail: reassignment is five times the upper bound and the
moved set is not distinguishable from the degree-matched control. The correct
conclusion is **UNSTABLE**, not a pilot: do not run Stage2/SID/Stage3, do not
tune `eta`, `clip`, capacity or the gate thresholds, and do not retry the same
mechanism with another seed. A future issue may test a genuinely different
assignment mechanism.
