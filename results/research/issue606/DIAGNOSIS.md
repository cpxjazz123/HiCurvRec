# Issue #606 diagnosis

## Gate A
- `graphwedge` Stage2 collision `0.035477`, SID gate pass; Stage3 `2,528` hits
  (`R@10=0.102051`), above gate A `2,481` but below #604 `2,611` and #579 `2,610`.
- The 32-d orthogonal complement plus delayed start gives a valid SID and keeps
  the main spectral path, but does not beat the #604 baseline.

## Gate B
- `graphm3` Stage2 collision `0.077404`, SID gate pass.
- Stage3 `2,316` hits (`R@10=0.093493`), below gate B `2,468`; vs #604 `2,348`
  it loses `32` hits, and vs #579 graphm3 `2,366` it loses `50`.
- First-loss profile: L1 `11,759` (better than #604), L2 `8,686` (worse than
  #604 `8,732`? comparable), L3 `1,263`, full SID `748`; the L2/L3 combination
  remains the bottleneck.

## Conclusion
The 32-d orthogonal complement and delayed injection do not close gate B; the
`graphm3` L2/L3 partition remains the failing surface. No ablation or seed was
run.
