# Issue #612 diagnosis (R4, alpha = 0.75)

## Result
- `graphwedge` Stage2 collision `0.039508`; SID gate pass.
- Stage3 `2,511 / 24,772` hits (`R@10=0.101364`), above gate A `2,481`.
- vs R3 (alpha=0.50) `2,509`: +2 hits (+0.008 pp).
- vs R1 (alpha=0) `2,498`: +13 hits.
- vs R5 (alpha=1) `2,610`: -99 hits.
- vs #604 `2,611`: -100 hits.

## Branch
R4 < 2,540, so this is **Branch C (high-threshold jump)**: almost all of the
`+112` gain from R1 to R5 is concentrated in `(0.75, 1.00]`.
Observed curve: `2498 -> 2509 -> 2511 -> 2610`; alpha is flat between 0.5 and
0.75 and jumps at the full mixed distance. First loss L1 `11,859`, L2 `8,195`,
L3 `1,383`, full SID `824`.

No graphm3 run: all-positive curvature makes alpha mathematically inactive.
