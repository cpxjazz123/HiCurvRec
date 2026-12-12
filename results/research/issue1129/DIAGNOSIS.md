# Issue #1129 diagnosis - v53

## Confirmed

- v53 full `1,725` < v52 `1,957` < Phase 1 `2,136`.
- L1 `8,589` vs v52 `10,024` vs Phase 1 `11,604`; the L1 coarsening is the
  largest loss.
- L2 `2,521` vs v52 `2,889` vs Phase 1 `3,732`; restoring L2 target to `Z`
  did not recover L2.
- L3 `2,159`; `L3|L2=0.8564`, higher than v52 `0.8529` and Phase 1 `0.7471`.
- Stage2 L2 max bucket `361` (v52 `341`), collision `0.06188` (v52 `0.05765`).
- First losses worsen to L1 `16,183`, L2 `22,251`, L3 `22,613`.

## Ruled out

- "v52 L2=GZ was the primary cause of L2 concentration": v53 restored L2=Z
  and L2 got worse, not better.
- "L1-only coarsening preserves baseline L1": false; L1 lost 3,015 vs Phase1.

## Open question

Why does the smoother L1 target reduce L1 hits? The target is smoother and
still has 235 components and 1,563 beta rows, but the trained code usage is
more concentrated (L1 max bucket 208, L2 361). The next design should avoid
repeating L1=G^2 and should not retune beta/t/top-k/gain/weights.
