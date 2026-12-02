# Issue #525 verdict — the scale fix moves the failure from L2 to SID collisions

## Final numbers (single formal run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvchart2` (fixed)** | **2,281** | — | — |
| `graphm3` (trigger) | 2,468 | **-187** | -0.755 |
| #524 (defective) | 2,265 | +16 | +0.065 |
| #523 | 2,316 | -35 | -0.141 |
| #517 | 2,380 | -99 | -0.400 |
| `base_rq` | 2,093 | +188 | +0.759 |
| R2 163 / R2 123 | 2,550 / 2,566 | -269 / -285 | -1.086 / -1.151 |

R@10 = `0.09207976747941224`; no phase-2 migration, the sixth-generation line closes.

## Layer decomposition
| stage | graphm3 | #524 | fixed |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 13,280 | 12,555 |
| L2 survivors | 4,397 | 4,144 | **4,728** |
| L3 survivors | 3,236 | 3,035 | **3,408** |
| final hits | 2,468 | 2,265 | 2,281 |
| L2\|L1 | 0.3517 | 0.3120 | **0.3766** |
| L3\|L2 | 0.7360 | 0.7324 | 0.7208 |
| 4th-level collision loss | 768 | 770 | **1,127** |

First failures 12,217 / 7,827 / 1,320 / 1,127; `er = 11.166`. The fixed-point scale
actually improves L2 (+331 survivors over graphm3) and L3 (+172), but the SID raw
collision rises to 0.0869 (occupancy 230/237/256) and the 4th-level collision loses
1,127 rows versus 768; the net is -187.

## Fix verification
- `apply_radial` now uses `rho=||v||/r_*` and returns `r_* psi(rho)`; forward/inverse/
  target use the correct gamma placement (inverse gamma inside the radial argument).
- Non-unit-scale energy (`0.12*randn`, `3*randn`): measured forward/output energy ratio
  1±0.02 for all c in the grid; inverse error <1e-5 including 10x outliers; the
  missing-radius mutation leaves the band and is caught; dropout-0.5 calibration is
  deterministic and restores `train()`.
- 59 tests pass; four-rank different-shard smoke `chart_max_rank_diff=0.0`,
  `head_max_rank_diff=0.0`; formal run records the same zeros.
- Measured endpoint energy ratios: h 2.422 (encoder drifted after the epoch-500 freeze;
  the reference distribution is frozen by spec), y 1.087; `audit_loss 0.043760`,
  swap `5.67e-5`; fixed-point radii h `[0.0697,0.0690,0.0744,0.0718]`,
  y `[0.4137,0.2287,0.1582,0.1417]`; c `[0.4684,0.4437,0.4531,0.4637]`,
  gamma h `[1.1347,1.1361,1.1349,1.1110]`.
- Exported raw-token collision equals `final_collision` (0.08687764563596045) exactly.

## Decision and knowledge
- H1 refuted (no gain over graphm3), H2 supported, H3 untested (no isolated median-only
  arm; the no-ablation rule forbids it).
- The corrected scale is not the remedy by itself: CurvChart now beats graphm3 on L1/L2/L3
  survival but pays at the SID collision level. The next paradigm must attack code
  capacity/assignment/collision rather than readout curvature.
- Verified implementation, still <= 2,468: close the sixth-generation CurvChart line.
