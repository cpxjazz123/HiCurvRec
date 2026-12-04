# Issue #619 diagnosis (CurvMag w_k = 1 + |c_k|)

## Result
- `graphwedge` Stage2 collision `0.037996`; SID gate pass.
- Stage3 `2,602 / 24,772` hits (`R@10=0.105038`), above gate A `2,481`.
- vs #579 full product geodesic `2,610`: **-8 hits** (-0.032 pp).
- vs #604 `2,611`: -9 hits.

## Interpretation
Block weights `[1.319, 1.622, 1.661, 1.645]` raise the positive-subspace energy
share only modestly; the result is near-neutral but slightly below the
unweighted full product metric. Magnitude weighting does not improve over the
natural `w_k = 1` distance.
First loss: L1 `11,774`, L2 `8,163`, L3 `1,370`, full SID `863`.
