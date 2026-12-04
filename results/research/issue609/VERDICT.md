# Issue #609 verdict - CurvThomsonOrthoRQ

## Result: gate A PASS, gate B FAIL

| gate | candidate | reference | gate |
|---|---:|---:|---:|
| A `graphwedge` | 2,490 | #604 2,611 / #579 2,610 | >= 2,481 PASS |
| B `graphm3` | 2,166 | #604 2,348 / #488 2,468 | >= 2,468 FAIL |

- Stage2 A collision `0.040415`, occupancy `215/255/256`; B collision `0.109655`, occupancy `198/241/256`; both SID gates pass.
- Stage4: A `audit_20261204T060325Z` PASS; B `audit_20261204T061624Z` PASS.
- R2: A `r2:genrec/309/`; B `r2:genrec/310/`.
- Thomson pressure is scale-covariant and gradient-isolated, but on graphm3 it
  trades a better L1 for a much worse L2/L3 chain (-450 vs #604).
