# Issue #528 verdict — clean-backbone geometry sets a prefix-survival record, then loses on the 4th code

## Final numbers (single formal run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_geoalign`** | **2,218** | — | — |
| `graphm3` (core reference) | 2,468 | **−250** | −1.009 |
| #527 `graphm3_isocurv` | 2,224 | −6 | −0.024 |
| `base_rq` | 2,093 | +125 | +0.505 |
| R2 163 `graphcoord` | 2,550 | −332 | −1.340 |
| R2 123 `beh_rq` | 2,566 | −348 | −1.405 |

`test_R@10 = 0.08953657355078314`, `test_R@5 = 0.0712901663168093`.
No phase-1 gain; the eighth-generation GeoAlignRQ line closes.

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

First failures 10,815 / 8,366 / 1,876 / 1,497; `er = 0.135879 / 0.007691 = 17.666`.
The untouched Euclidean backbone plus the dual-scale Riemannian readout produces the
strongest prefix survival in the whole line: **L1 +1,456, L2 +1,194, L3 +479 versus
`graphm3`**, with collision 0.058859 and occupancy 241/256/256 — the cleanest SID of any
curvature arm. The loss is entirely in the last code: with 3,715 rows reaching the 4th
code, 1,497 fail there (graphm3 768), so the prefix gain is spent on collision
resolution. The trained curvature stays mild and hyperbolic
(`c = [−0.0110,−0.0073,−0.0036,−0.0039]`; diameter ratio 0.9967–0.9944), i.e. the
optimiser uses the geometry as a small correction, not a large bend.

## Hypothesis outcome
- H1 REFUTED: verified clean-backbone run, 2,218 ≤ 2,468.
- H2 SUPPORTED: code capacity decides the final hit count.
- H3 SUPPORTED: the sign probe learns both signs (angular → c>0.3, radial → c<−0.3).
- H4 SUPPORTED: `c=0` reproduces the Euclidean block distance (1e-6) and the small-error
  Huber loss; the 1/√8 block scale is exact.
- New H5 (untested): the binding constraint has moved to the 4th-code/collision slot.

## Decision
- Verified: zero backbone change, `head_max_rank_diff = 0.0`,
  `curv_max_rank_diff = 0.0`, Stage4 PASS, archive-ready.
- Because the verified run is ≤ 2,468, generation eight closes. The next mechanism must
  attack the 4th-code capacity/assignment (or reduce three-code collisions) — every
  prefix level is now ahead of the Euclidean baseline.
