# Issue #613 verdict - R6 alpha = 2.00

## Result: gate A FAIL; H2 supported

| candidate | alpha | hits | R@10 |
|---|---:|---:|---:|
| R1 #607 | 0.00 | 2,498 | 0.100840 |
| R4 #612 | 0.75 | 2,511 | 0.101364 |
| R5 #579 | 1.00 | 2,610 | 0.105361 |
| R6 #613 | 2.00 | 2,418 | 0.097610 |

- Stage2 collision `0.039811`; Stage4 `audit_20261204T072712Z` PASS;
  R2 `r2:genrec/315/`.
- `alpha=2` raises `alpha D_+^2` share to `9.79%` but **lowers** R@10 below R1;
  the R5 peak is tied to the exact full product geodesic, not an energy
  threshold. Further scaling away from alpha=1 is not supported.
