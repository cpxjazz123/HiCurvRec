# Issue #604 verdict - OrthoGeoSpecRQ

## Result: gate A PASS, gate B FAIL

| gate | candidate | reference | gate |
|---|---:|---:|---:|
| A `graphwedge` | 2,611 | #579 2,610 | >= 2,481 PASS |
| B `graphm3` | 2,348 | #579 2,366 / #488 2,468 | >= 2,468 FAIL |

- Stage2 A: collision `0.038097`, occupancy `246/255/256`, SID gate pass.
- Stage2 B: collision `0.065813`, occupancy `237/255/256`, SID gate pass.
- Both Stage4 audits: `PASS`, `archive_ready=true`, `issues=[]`.
- R2: gate A `r2:genrec/301/`; gate B `r2:genrec/303/`.
- A is effectively #579-level on `graphwedge` (+1 hit); B loses 18 hits vs #579
  and 120 vs the #488 reference, so the orthogonal complement does not rescue
  the `graphm3` L3 bottleneck.

## Knowledge increment
The dual-head full-weight spec path is safe and live (no #589 dead gradient), but
the orthogonal manifold complement is not sufficient to pass gate B. The next
iteration must target the `graphm3` L3 partition directly rather than adding a
second global readout.
