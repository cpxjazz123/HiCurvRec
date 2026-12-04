# Issue #619 verdict - CurvMag

## Result: gate A PASS; weighting slightly negative

| candidate | block weights | hits | R@10 |
|---|---|---:|---:|
| #579 | 1 (unweighted) | 2,610 | 0.105361 |
| #619 | `1 + abs(c)` | 2,602 | 0.105038 |

- Stage2 collision `0.037996`; Stage4 `audit_20261204T085905Z` PASS;
  R2 `r2:genrec/321/`.
- `w = [1.3187, 1.6222, 1.6609, 1.6451]` raises positive-subspace share only
  mildly; the result is -8 hits vs the unweighted full metric. Magnitude
  weighting is rejected as a gain source.
