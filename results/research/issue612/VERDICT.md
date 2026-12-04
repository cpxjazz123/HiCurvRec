# Issue #612 verdict - R4 alpha = 0.75

## Result: gate A PASS; Branch C

| candidate | hits | R@10 | vs R3 | vs R5 |
|---|---:|---:|---:|---:|
| R1 #607 alpha=0 | 2,498 | 0.100840 | -11 | -112 |
| R3 #610 alpha=0.5 | 2,509 | 0.101284 | 0 | -101 |
| R4 #612 alpha=0.75 | 2,511 | 0.101364 | +2 | -99 |
| R5 #579 alpha=1 | 2,610 | 0.105361 | +101 | 0 |

- Stage2 collision `0.039508`; Stage4 `audit_20261204T070116Z` PASS,
  `archive_ready=true`; R2 `r2:genrec/313/`.
- R4 < 2,540 => Branch C: the `+112` gain is concentrated in `(0.75, 1.00]`,
  not a smooth interpolation.
- No graphm3 run (alpha inactive when `beta_minus=0`).
