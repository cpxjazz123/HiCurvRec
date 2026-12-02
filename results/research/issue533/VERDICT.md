# Issue #533 verdict — the readout is wired and the curvature is real, but the L3 chain collapses

## Final numbers (single formal run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvspec2`** | **2,166** | — | — |
| `graphm3` (core reference) | 2,468 | **−302** | −1.219 |
| #528 `graphm3_geoalign` | 2,218 | −52 | −0.210 |
| #529 `graphm3_geosplit` | 2,009 | +157 | +0.634 |
| `base_rq` | 2,093 | +73 | +0.295 |
| R2 163 `graphcoord` | 2,550 | −384 | −1.550 |
| R2 123 `beh_rq` | 2,566 | −400 | −1.615 |

`test_R@10 = 0.08743742935572421`, `test_R@5 = 0.06935249475213952`.
The verified run is ≤ 2,468: generation ten **CurvSpecRQ** closes.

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

## What the fixes proved
- The readout is now exercised: head gradients are non-zero, the weights move in the
  smoke, and every C=0 test passes through `graph_coordinate_loss(head.head, ...)`.
- The dual edge audit is real: `euc [1.01879,0.11315,0.12390,0.09991]`,
  `curv [1.01615,0.11312,0.12390,0.09987]`, ratio `[0.99741,0.99982,0.99995,0.99953]`,
  with `c0 = −0.2849` and the other bands mildly negative.
- Stage2 has the healthiest SID in the line: collision **0.057952**,
  occupancy 241/255/256, audit loss 0.027908, block0-prefix 0.020955 < high-full
  0.030352, `max_collision_bucket = 21`, rank diffs 0.0.
- The 4th-code loss does fall (1,497 → 924), but L3|L2 collapses to 0.6214 and the
  final hits land below graphm3. The mechanism is verified and loses.

## Hypothesis outcome
- H1 REFUTED: 2,166 ≤ 2,468.
- H2 SUPPORTED: the readout fix does not rescue the mechanism.
- H3 SUPPORTED: head gradients/movement/rank identity confirmed.
- H4 SUPPORTED: the dual edge audit distinguishes learned curvature from c=0.

## Decision
Generation ten closes. The line's remaining evidence: the prefix capacity is not the
binding constraint any more; the L3 chain and the 4th-code disambiguation are.
