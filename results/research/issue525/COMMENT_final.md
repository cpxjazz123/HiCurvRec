# Issue #525 closed — fixed-point scale verified; L2/L3 now beat graphm3 but collisions cost 187 hits

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvchart2`** | **2,281** | — | — |
| `graphm3` (trigger) | 2,468 | **-187** | -0.755 |
| #524 (defective) | 2,265 | +16 | +0.065 |
| #523 | 2,316 | -35 | -0.141 |
| #517 | 2,380 | -99 | -0.400 |
| `base_rq` | 2,093 | +188 | +0.759 |
| R2 163 / R2 123 | 2,550 / 2,566 | -269 / -285 | -1.086 / -1.151 |

`test_R@10 = 0.09207976747941224`.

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

First failures 12,217 / 7,827 / 1,320 / 1,127; `er = 0.091878 / 0.008229 = 11.166`.
The repaired scale makes CurvChart beat graphm3 on every prefix level (L1 12,555,
L2 4,728, L3 3,408) but the raw SID collision rises (0.0869, occupancy 230/237/256) and
the 4th-level collision loses 1,127 rows versus 768; net -187.

## Fix verification
- `apply_radial(v,c,r_*) = r_* psi(||v||/r_*)` now matches `energy_ratio`; the inverse
  applies gamma inside the radial argument; float64 single-rounding path.
- Non-unit-scale energy: 1±0.02 for `0.12*randn` and `3*randn` over c ∈
  {-0.5,-0.3,-0.1,0,0.1,0.3,0.5}; inverse <1e-5 with 10x outliers; the missing-radius
  mutation leaves the band and is detected; dropout-0.5 calibration is deterministic and
  restores `train()`.
- 59 tests, 4-rank different-shard smoke: `chart_max_rank_diff=0.0`,
  `head_max_rank_diff=0.0` (formal run same).
- Median radii h `[0.0697,0.0690,0.0744,0.0718]`, y
  `[0.4137,0.2287,0.1582,0.1417]`; c `[0.4684,0.4437,0.4531,0.4637]`;
  gamma h `[1.1347,1.1361,1.1349,1.1110]`; measured energy h 2.422 (the encoder drifts
  after the epoch-500 frozen reference), y 1.087; `audit_loss 0.043760`.
- Exported collision equals `final_collision` exactly (0.08687764563596045); SID gate
  collision 0.10129, quant_error 0.05703, effective rank 6.007, `allow=true`.
- Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/226/` (52 files).

## Decision
Verified implementation, still <= 2,468: close the sixth-generation CurvChart line per the
issue rule. H1 refuted, H2 supported, H3 untested (no isolated median-only arm; the
no-ablation rule forbids it). Knowledge: after the scale repair the mechanism genuinely
improves prefix survival (L2 +331, L3 +172 over graphm3), so the remaining loss is a SID
collision/capacity problem, not readout geometry. The next paradigm should attack code
capacity/assignment/collision.

Artifacts: `results/research/issue525/`; Stage2 run
`stage2_fcc703953934444ba23c730e5b13fff2`; Stage3 `Dec-03-2026_06-40-43`; R2 226.
