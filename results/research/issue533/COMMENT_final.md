# Issue #533 closed — readout wired, curvature real, L3 chain still loses

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvspec2`** | **2,166** | — | — |
| `graphm3` | 2,468 | **−302** | −1.219 |
| #528 `graphm3_geoalign` | 2,218 | −52 | −0.210 |
| #529 `graphm3_geosplit` | 2,009 | +157 | +0.634 |
| `base_rq` | 2,093 | +73 | +0.295 |
| R2 163 / R2 123 | 2,550 / 2,566 | −384 / −400 | −1.550 / −1.615 |

`test_R@10 = 0.08743742935572421`; `test_R@5 = 0.06935249475213952`.

## Layer decomposition
| stage | graphm3 | #528 | #533 fixed |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 13,957 | 13,747 |
| L2 survivors | 4,397 | 5,591 | 4,973 |
| L3 survivors | 3,236 | 3,715 | 3,090 |
| final hits | 2,468 | 2,218 | 2,166 |
| L2\|L1 | 0.3517 | 0.4006 | 0.3618 |
| L3\|L2 | 0.7360 | 0.6645 | 0.6214 |
| 4th-code loss | 768 | 1,497 | **924** |

First failures 11,025 / 8,774 / 1,883 / 924; `er = 17.293`.

## What the fix verified
- `self.head` is now called inside `band_losses`; head gradients are non-zero, the
  weights move in the four-rank smoke, and the C=0 test matches
  `graph_coordinate_loss(head.head, codes, target)` to 1e-5.
- The dual edge audit is real: `euc ≈ [1.0188,0.1131,0.1239,0.0999]`,
  `curv ≈ [1.0162,0.1131,0.1239,0.0999]`, ratio `[0.9974,0.9998,0.99995,0.9995]`;
  `c0 = −0.2849`, other bands mildly negative.
- Stage2 is the cleanest SID of the line: collision **0.057952**, occupancy
  241/255/256, audit loss 0.027908, block0-prefix 0.020955 < high-full 0.030352,
  `max_collision_bucket = 21`, rank diffs 0.0.
- The 4th-code loss falls 1,497 → 924, but L3|L2 collapses to 0.6214; net −302.

## Decision
- H1 REFUTED, H2–H4 SUPPORTED. Verified run ≤ 2,468 → generation ten CurvSpecRQ
  closes. #532's defective tree/SID/Stage3 are superseded by this corrected run.
