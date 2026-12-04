# Issue #621 verdict - pair-adaptive alpha

## Result: gate A PASS; adaptive fusion rejected

| candidate | alpha | hits | R@10 |
|---|---|---:|---:|
| #579 | global 1 | 2,610 | 0.105361 |
| #619 | static w=1+|c| | 2,602 | 0.105038 |
| #621 | pair-adaptive | 2,512 | 0.101405 |

- Stage2 collision `0.035275`; Stage4 `audit_20261204T092113Z` PASS;
  R2 `r2:genrec/322/`.
- `alpha_pair` mean `0.9429`, q50 `0.9510`, bounded [0.0023,1.9815]; despite a
  well-behaved gate, the local reweighting loses 98 hits vs the natural global
  full product metric. The edge-level adaptive fusion does not improve retrieval.
