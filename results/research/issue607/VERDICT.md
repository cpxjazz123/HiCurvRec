# Issue #607 verdict - SepRicciKernelRQ

## Result: gate A PASS, gate B FAIL

| gate | candidate | reference | gate |
|---|---:|---:|---:|
| A `graphwedge` | 2,498 | #579 2,610 / #604 2,611 | >= 2,481 PASS |
| B `graphm3` | 2,272 | #579 2,366 / #488 2,468 | >= 2,468 FAIL |

- Stage2 A: collision `0.036888`, occupancy `249/256/256`, SID gate pass.
- Stage2 B: collision `0.071961`, occupancy `237/256/256`, SID gate pass.
- Stage4: A `audit_20261204T050650Z` PASS; B `audit_20261204T052424Z` PASS.
- R2: A `r2:genrec/307/`; B `r2:genrec/308/`.
- The strict product-kernel separation is implemented without crosstalk, but it
  does not improve recommendation and loses 94 hits vs #579 on graphm3.

## Knowledge increment
Removing `d_+` from the hyperbolic factor is not the missing graphm3 fix. The
remaining gap is in the code partition / L1-L3 balance, not in the kernel
cross-term.
