# Issue #615 verdict - E5 gamma = 1.00

## Result: gate A PASS; H_asym supported

| candidate | enhance distance | hits | R@10 |
|---|---|---:|---:|
| E1 #579 gamma=0 | pure `D_+` | 2,610 | 0.105361 |
| E5 #615 gamma=1 | `D_full` | 2,520 | 0.101728 |

- Stage2 collision `0.040415`; Stage4 `audit_20261204T075024Z` PASS;
  R2 `r2:genrec/316/`.
- Injecting negative-curvature distance into the enhancement kernel costs
  90 hits: the spherical kernel must remain on `D_+`; the asymmetric
  decay=full / enhance=positive geometry is confirmed.
- No graphm3 run (gamma inactive).
