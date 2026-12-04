# Issue #607 diagnosis

## Gate A
- `graphwedge` Stage2 collision `0.036888`, SID gate pass.
- Stage3 `2,498` hits (`R@10=0.100840`), above gate A `2,481` but below #579 `2,610`.
- Strict `d_-`/`d_+` separation is valid and does not collapse; it changes the
  graph target relative to #579 but does not improve the main metric.

## Gate B
- `graphm3` Stage2 collision `0.071961`, SID gate pass.
- Stage3 `2,272` hits (`R@10=0.091716`), below gate B `2,468`; vs #579 graphm3
  `2,366` it loses `94` hits.
- First loss: L1 `12,301`; L2 `8,037`; L3 `1,387`; full SID `775`. The L2 count
  is not the limiting factor here; L1/L3 dominate the regression.

## Conclusion
The mathematically pure separated kernel is implemented and archived, but it is
not a recommendation win on either motif; gate B remains failed.
