# Issue #528 closed — GeoAlignRQ sets the prefix-survival record but loses the 4th code

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_geoalign`** | **2,218** | — | — |
| `graphm3` | 2,468 | **−250** | −1.009 |
| #527 `graphm3_isocurv` | 2,224 | −6 | −0.024 |
| `base_rq` | 2,093 | +125 | +0.505 |
| R2 163 / R2 123 | 2,550 / 2,566 | −332 / −348 | −1.340 / −1.405 |

`test_R@10 = 0.08953657355078314`; `test_R@5 = 0.0712901663168093`.

## Layer decomposition
| stage | graphm3 | #527 | GeoAlignRQ |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 11,669 | **13,957** |
| L2 survivors | 4,397 | 4,365 | **5,591** |
| L3 survivors | 3,236 | 3,022 | **3,715** |
| final hits | 2,468 | 2,224 | 2,218 |
| L2\|L1 | 0.3517 | 0.3741 | **0.4006** |
| L3\|L2 | 0.7360 | 0.6923 | 0.6645 |
| 4th-level collision loss | 768 | 798 | **1,497** |

First failures 10,815 / 8,366 / 1,876 / 1,497; `er = 17.666`.

## What the clean backbone proved
- **L1 +1,456, L2 +1,194, L3 +479 vs `graphm3`**, with the encoder / RQLayer (incl. L3
  Sinkhorn) / decoder byte-identical to the Euclidean baseline. Zero backbone change is
  therefore the right recipe for prefix survival; the earlier regressions really did come
  from editing the backbone.
- Collision 0.058859 and occupancy 241/256/256 are the cleanest SID in the line; the
  trained curvature is a mild hyperbolic correction (`c = [−0.0110,−0.0073,−0.0036,−0.0039]`).
- The entire deficit is the **4th code**: 3,715 rows reach it and 1,497 fail (graphm3 768).
  The prefix gains are spent resolving three-code collisions.

## Verification and decision
- 54 tests, four-rank smoke (`head_diff=0`, `curv_diff=0`), Stage2 exit 0 at 1,000 epochs,
  SID `203ee99b...`, gate `allow=true` with **no warnings** (collision 0.0587,
  quant_error 0.07199, effective rank 5.590), Stage4 `verdict=PASS`,
  `archive_ready=true`, `issues=[]`.
- Because the verified run is ≤ 2,468, generation eight closes. The next mechanism must
  target 4th-code capacity/assignment or three-code collision reduction.
