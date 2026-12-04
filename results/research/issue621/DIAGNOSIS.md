# Issue #621 diagnosis (pair-adaptive alpha)

## Result
- `graphwedge` Stage2 collision `0.035275`; SID gate pass.
- Stage3 `2,512 / 24,772` hits (`R@10=0.101405`), above gate A `2,481`.
- vs #579 alpha=1 `2,610`: **-98 hits**.
- vs #619 static magnitude weighting `2,602`: -90.
- vs #604 `2,611`: -99.

## Interpretation
`alpha_pair` is well behaved (mean `0.9429`, q50 `0.9510`, range `0.0023..1.9815`)
and occupies the intended [0,2] range, but adaptive blending does not improve
the natural full product metric. The local reweighting perturbs the global
spectral structure more than it sharpens cross-cluster edges.
First loss: L1 `11,818`, L2 `8,321`, L3 `1,300`, full SID `821`.
