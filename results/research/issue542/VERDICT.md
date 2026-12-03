# Issue #542 verdict — non-commutative composition is real but too weak to transfer

## Answers
- **Root cause resolved?** The composition axiom was replaced and is functional: the
  learned curvature moved to `[+0.0542, +0.0463, +0.0668, +0.0136]`, the non-commutative
  deviation is non-zero (mean 0.0165, max 0.1065), and energy is exactly conserved.
- **Mechanism effective?** No, in the frozen protocol: 2,312 vs graphm3 2,468 (−156).
- **Recommended metric?** Worse than #538 (−71) and #539 (−3).

## Valid formal run
| quantity | value |
|---|---|
| curvatures | +0.0542 / +0.0463 / +0.0668 / +0.0136 |
| energy ratio mean (min/max) | 1.0 (~1/1) |
| Möbius denominator min | 0.9398 |
| non-commutative deviation mean / max | 0.01645 / 0.1065 |
| normalized radius mean / max | 0.9858 / 1.5884 |
| Stage2 collision | 0.077303 |
| quant_error / effective rank | 0.0599 / 4.14 |
| audit_loss / swap delta | 0.044783 / 6.41e-05 |
| l1_hard_er | 12.7126 |
| Stage3 hits | 2,312 |
| test R@10 / R@5 | 0.09333118 / 0.07548845 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #538 | #542 |
|---|---:|---:|---:|
| hits | 2,468 | 2,383 | 2,312 |
| L1 first failure | 11,747 | 12,610 | 11,920 |
| L2 first failure | 8,343 | 7,794 | 8,581 |
| L3 first failure | 1,038 | 1,132 | 1,185 |
| 4th-code failure | 768 | 853 | 774 |
| L2\|L1 | 0.3490 | 0.3592 | 0.3323 |
| L3\|L2 | 0.7612 | 0.7408 | 0.7225 |

Paired: vs graphm3 -156, vs #538 -71, vs #539 -3, vs gyrocurv2 -68,
vs r2_163 -238, vs r2_123 -254.

## Knowledge increment
- The composition does reach training (alpha leaves zero, positive sign, non-zero
  non-commutative deviation), and the exact norm projection keeps quant_error at 0.0599
  and the 4th-code loss at 774 (close to graphm3's 768).
- But the learned curvature is small (≈0.05) and weakly affects the composed vector
  (mean deviation 1.6%); the effect on the discrete codes is therefore marginal, and
  L2/L3 regress relative to graphm3. The composition alone is not a sufficient channel.
- H1 refuted; H2/H3/H4 supported. Generation 16 closed; no rerun.

## Status
Stage2 `stage2_7e6956ea75c9423f8fb15842b81ab9cf`; Stage3 `Dec-03-2026_14-55-14`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/240/`.
