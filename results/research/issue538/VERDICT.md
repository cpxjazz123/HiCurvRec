# Issue #538 verdict — the iso-energy fix repairs the output norm but not the L1 loss

## Answers
- **Root cause resolved?** The `#537` output-norm defect is resolved: quant_error
  0.0926 → 0.0598, collision 0.0828 → 0.0723, fourth-code failures 972 → 853,
  `energy_ratio = 1.0`, `radius_rms = 1.0`, `part_norm_max = 1.374`, `angle_max = 0.21`.
- **Mechanism effective?** No, in the frozen protocol: 2,383 vs graphm3 2,468 (−85).
- **Recommended metric?** +7 vs `#537`, +3 vs `#517`, but still below the baseline.

## Valid formal run
| quantity | value |
|---|---|
| curvatures c0..c3 | -0.0368 / -0.0159 / -0.0232 / +0.0147 |
| radius RMS mean / max | 1.0 / 1.0000001 |
| part norm max | 1.374 |
| angle max | 0.2032 rad |
| energy ratio (min/max) | 1.0 (0.99999982/1.00000012) |
| Stage2 collision | 0.072465 |
| quant_error / effective rank | 0.0598 / 4.06 |
| audit_loss / swap delta | 0.044944 / 6.34e-05 |
| l1_hard_er | 13.2636 |
| Stage3 hits | 2,383 |
| test R@10 / R@5 | 0.09619732 / 0.07750686 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #537 | #538 |
|---|---:|---:|---:|
| hits | 2,468 | 2,376 | 2,383 |
| L1 first failure | 11,747 | 12,487 | 12,610 |
| L2 first failure | 8,343 | 7,963 | 7,794 |
| L3 first failure | 1,038 | 974 | 1,132 |
| 4th-code failure | 768 | 972 | 853 |
| L2\|L1 | 0.3490 | 0.3518 | 0.3592 |
| L3\|L2 | 0.7612 | 0.7746 | 0.7408 |

Paired: vs graphm3 -85, vs gyrocurv2 +3, vs #537 +7, vs r2_163 -167, vs r2_123 -183.

## Knowledge increment
- The `#537` diagnosis was correct: its entire excess was the uncontrolled output norm.
  The iso projection removes it exactly (`energy_ratio = 1`, `radius_rms = 1`) and
  recovers 119 fourth-code rows and the collision/quant_error.
- With the norm fixed, the curvature itself winds down (|c| <= 0.037) and the fine-level
  profile changes: L2 improves (7,794) but L3 regresses (1,132) relative to #537.
- The remaining deficit is coarse L1 (+863 vs graphm3) and the fourth code (+85); the
  iso-normalised curvature map still does not convert into a baseline win.
- H1 refuted; H2/H3/H4 supported. Generation 14 closed; no rerun.

## Status
Stage2 `stage2_d48559133c554bfebd047bc611203c59`; Stage3 `Dec-03-2026_13-14-54`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/237/`.
