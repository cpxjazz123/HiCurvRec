# Issue #606 verdict - StagedOrthoGeoSpecRQ

## Result: gate A PASS, gate B FAIL

| gate | candidate | reference | gate |
|---|---:|---:|---:|
| A `graphwedge` | 2,528 | #604 2,611 / #579 2,610 | >= 2,481 PASS |
| B `graphm3` | 2,316 | #604 2,348 / #488 2,468 | >= 2,468 FAIL |

- Stage2 A: collision `0.035477`, occupancy `247/256/256`, SID gate pass.
- Stage2 B: collision `0.077404`, occupancy `237/256/256`, SID gate pass.
- Stage4: A `audit_20261204T042730Z` PASS; B `audit_20261204T044331Z` PASS.
- R2: A `r2:genrec/304/`; B `r2:genrec/305/`.
- A clears the gate but does not beat #604; B fails by 152 hits. Delaying the
  orthogonal injection and using all 32 dimensions is therefore insufficient for
  the graphm3 L2/L3 bottleneck.

## Knowledge increment
The full-32 complement is not the missing L2 fix; the next mechanism must alter
the graphm3 L2/L3 assignment structure itself rather than only the readout target.
