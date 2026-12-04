# Issue #604 diagnosis

## Gate A
- `graphwedge` Stage2 collision `0.038097`, SID gate passed; Stage3 `2,611` hits
  (`R@10=0.105401`), above gate A `2,481` and +1 vs #579 `2,610`.
- The spec head alone reproduces the #579 L1/L2 skeleton; the orthogonal-head
  addition does not degrade the main metric on this motif.

## Gate B
- `graphm3` Stage2 collision `0.065813`, SID gate passed with warnings
  (quant_error `0.064`, effective_rank `4.48`).
- Stage3 `2,348` hits (`R@10=0.094784`), below gate B `2,468`; vs #579 graphm3
  `2,366` it loses `18` hits and vs #488 `2,468` it loses `120`.
- The orthogonal manifold complement enlarges the encoder rank only modestly
  in the Stage2 diagnostics and does not translate into L3 rescue; the
  `graphm3` L3 bottleneck remains.

## Conclusion
Gate A is positive but gate B is negative. Per the frozen A→B rule the mechanism
cannot be accepted on both motifs; no ablation or seed was run.
