# Issue #609 diagnosis

## Gate A
- `graphwedge` Stage2 collision `0.040415`, SID gate pass.
- Stage3 `2,490` hits (`R@10=0.100517`), passes gate A `2,481` but is 121 below #604.
- First loss: L1 `11,625` (better), L2 `8,794` (worse), L3 `1,062` (better),
  full `801`; the anti-crowding term helps L1/L3 but does not improve overall.

## Gate B
- `graphm3` Stage2 collision `0.109655`, SID gate pass.
- Stage3 `2,166` hits (`R@10=0.087437`), far below gate B `2,468`.
- L1 first loss improves to `10,616`, but L2 explodes to `9,460` and L3 to
  `1,681`; the Thomson pressure on L1/L2 codebooks shifts the code partition
  away from the L2/L3 tree and loses 450 hits vs #604.
- The formula is scale-covariant and gradient-isolated as specified; the failure
  is mechanism-level, not an implementation crash.

## Conclusion
The positive-curvature Thomson anti-crowding potential does not rescue graphm3
and degrades the L2/L3 chain. Gate B is failed; no ablation or seed was run.
