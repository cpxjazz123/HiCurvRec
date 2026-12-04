# Issue #610 verdict - R3 alpha = 0.50

## Result: gate A PASS

| candidate | hits | R@10 | delta vs R1 | delta vs R5 |
|---|---:|---:|---:|---:|
| R3 alpha=0.50 | 2,509 | 0.101284 | +11 | -101 |
| R1 #607 alpha=0 | 2,498 | 0.100840 | 0 | -112 |
| R5 #579 alpha=1 | 2,610 | 0.105361 | +112 | 0 |

- Stage2 collision `0.037190`; SID gate `allow=true`.
- Stage3 same-run trace; Stage4 `audit_20261204T063450Z` PASS,
  `archive_ready=true`.
- R2 `r2:genrec/312/`.
- The observed alpha response is monotone over these anchors; R3 is an
  intermediate point, not a new optimum. No `graphm3` run is applicable because
  its negative-curvature mass is zero.

## Knowledge increment
For `graphwedge`, positive-curvature participation in the decay kernel is
monotonically beneficial up to the full mixed distance; the 0.5 midpoint does
not beat R5. The bisection direction should continue toward alpha=1, not 0.
