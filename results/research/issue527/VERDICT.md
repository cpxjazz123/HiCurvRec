# Issue #527 verdict — the drift is fixed and the L3 pullback works, but the moving chart costs L1

## Final numbers (single formal run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_isocurv`** | **2,224** | — | — |
| `graphm3` (core reference) | 2,468 | **−244** | −0.985 |
| #525 `graphm3_curvchart2` | 2,281 | −57 | −0.230 |
| `base_rq` | 2,093 | +131 | +0.529 |
| R2 163 `graphcoord` | 2,550 | −326 | −1.316 |
| R2 123 `beh_rq` | 2,566 | −342 | −1.381 |

`test_R@10 = 0.08977878249636687`, `test_R@5 = 0.07375262393024383`.
No phase-1 gain; the seventh-generation IsoCurvRQ line closes.

## Layer decomposition
| stage | graphm3 | #525 | IsoCurvRQ |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,555 | **11,669** |
| L2 survivors | 4,397 | 4,728 | 4,365 |
| L3 survivors | 3,236 | 3,408 | 3,022 |
| final hits | 2,468 | 2,281 | 2,224 |
| L2\|L1 | 0.3517 | 0.3766 | 0.3741 |
| L3\|L2 | 0.7360 | 0.7208 | 0.6923 |
| 4th-level collision loss | 768 | 1,127 | **798** |

First failures 13,103 / 7,304 / 1,343 / 798; `er = 0.087518 / 0.007246 = 12.077`.
Both intended physics changes are present: the endpoint energy ratio is locked
(`actual_energy_ratio_h 1.01045`, `y 1.00085` vs #525 `2.4221 / 1.0869`) and the L3
pullback cuts the collision slot loss from 1,127 to 798, close to the Euclidean 768
(collision 0.084862, occupancy 237/255/256 vs #525 230/237/256).
The net loss comes one level earlier: **L1 survival falls by 832 vs graphm3 and 886
vs #525**, far more than the 329 collision rows recovered. L2 also gives back the
#525 gain (4,365 vs 4,728); L3 falls to 3,022.

## What the evidence rules out
- H1 refuted: verified implementation, correct energy, collision improved, still −244
  vs graphm3.
- H2 supported: capacity/prefix survival dominates the outcome.
- H3 refuted: moving L3 out of the chart is not neutral — the 4th-level loss falls to
  the Euclidean level, so the pullback itself works.
- H4 (new, UNTESTED): recalibrating the latent scale every 25 epochs stabilizes the
  energy ratio but forces the L1/L2 codebooks to track a moving chart; the L1 collapse
  is consistent with that, but the single-run rule forbids an isolated frozen-scale arm.

## Decision
- Verified: energy-drift lock, exact prefix-curved/leaf-Euclidean quantization, Stage4
  PASS, archive-ready. The mechanism is not the bottleneck: prefix survival is.
- Because the verified run is ≤ 2,468, the seventh-generation IsoCurvRQ line closes.
  The next paradigm must attack **L1 code capacity / assignment stability under a
  changing representation**, not the readout curvature or the energy scale.
