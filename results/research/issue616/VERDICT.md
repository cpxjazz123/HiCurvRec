# Issue #616 verdict - A1 decay-only

## Result: gate A FAIL; enhancement dominates

| config | kernels | hits | R@10 |
|---|---|---:|---:|
| #501 | none | 2,451 | 0.098942 |
| A1 #616 | hyp only | 2,441 | 0.098539 |
| #579 | hyp + sph | 2,610 | 0.105361 |

- Stage2 collision `0.037795`; Stage4 `audit_20261204T081250Z` PASS;
  R2 `r2:genrec/318/`.
- Decay-only is 10 hits below the Euclidean no-kernel baseline; the spherical
  enhancement supplies +169 marginal hits. The 2x2 decomposition is
  super-additive: -10 + 169 = +159 total over #501.
