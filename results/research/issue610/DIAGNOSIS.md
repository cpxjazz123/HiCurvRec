# Issue #610 diagnosis (R3, alpha = 0.50)

## Result
- `graphwedge` Stage2 collision `0.037190`, SID gate pass.
- Stage3 `2,509 / 24,772` hits (`R@10=0.101284`), above gate A `2,481`.
- Relative to R1 (#607, alpha=0) `2,498`: +11 hits (+0.044 pp).
- Relative to R5 (#579, alpha=1) `2,610`: -101 hits (-0.408 pp).
- Relative to #604 `2,611`: -102 hits.

## Interpretation
The decay-kernel alpha curve is monotone on this pair of anchors:
`2,498 (alpha=0) -> 2,509 (alpha=0.5) -> 2,610 (alpha=1.0)`.
R3 is therefore a valid midpoint but the useful direction is toward the full
mixed distance, not away from it. First loss: L1 `12,293`, L2 `7,729`,
L3 `1,485`, full SID `756`; the gain over R1 comes with better L2 but worse
L3, so the midpoint does not dominate either endpoint.

No `graphm3` run: all its curvature blocks are positive, so `beta_minus=0` and
alpha has no effect (per issue design).
