# Issue #539 verdict — the dual-end fix keeps only the decoder curvature and loses L2

## Answers
- **Root cause resolved?** Only partially. The dual end removes the norm risk and
  keeps a live decoder curvature group (`|c_dec|` up to 0.110), but the **encoder**
  group still collapses (`|c_enc| <= 0.037`), so the single-ended mismatch hypothesis
  is not sufficient.
- **Mechanism effective?** No, in the frozen protocol: 2,315 vs graphm3 2,468 (−153).
- **Recommended metric?** Worse than #538 (−68) and #517 (−3).

## Valid formal run
| quantity | value |
|---|---|
| c_enc | 0.0132 / -0.0147 / -0.0365 / -0.0315 |
| c_dec | 0.1102 / -0.0998 / -0.0559 / 0.0091 |
| energy ratio enc/dec | 1.0 / 1.0 |
| radius rms enc/dec | 1.0 / 1.0 |
| decoder part norm max | 1.578 |
| Stage2 collision | 0.076295 |
| quant_error / effective rank | 0.0598 / 4.14 |
| audit_loss / swap delta | 0.044817 / 6.35e-05 |
| l1_hard_er | 12.0283 |
| Stage3 hits | 2,315 |
| test R@10 / R@5 | 0.09345228 / 0.07573066 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #538 | #539 |
|---|---:|---:|---:|
| hits | 2,468 | 2,383 | 2,315 |
| L1 first failure | 11,747 | 12,610 | 11,828 |
| L2 first failure | 8,343 | 7,794 | 8,828 |
| L3 first failure | 1,038 | 1,132 | 1,056 |
| 4th-code failure | 768 | 853 | 745 |
| L2\|L1 | 0.3490 | 0.3592 | 0.3180 |
| L3\|L2 | 0.7612 | 0.7408 | 0.7434 |

Paired: vs graphm3 -153, vs #538 -68, vs gyrocurv2 -3, vs r2_163 -235, vs r2_123 -251.

## Knowledge increment
- The dual end is a real structural change: it produced the **best fourth-code result
  of any arm (745, below graphm3's 768)** and kept a live decoder curvature group,
  while both energy ratios stayed exactly 1 and quant_error stayed 0.0598.
- But the encoder group still collapses, and the cost moved to L2 (8,828, +485 vs
  graphm3; L2|L1 0.318, the worst of the recent arms). Net −153.
- Conclusion: the flat-decoder mismatch is not the only suppressor of encoder
  curvature; the recon loss still prefers a near-Euclidean latent. H1/H2 refuted;
  H3/H4 supported. Generation 15 closed; no rerun.

## Status
Stage2 `stage2_55321b1e67904a9db7752f2019ea794a`; Stage3 `Dec-03-2026_14-07-43`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/239/`.
