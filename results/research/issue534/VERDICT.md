# Issue #534 verdict — the pure Gyro-Linear readout does not transfer

## Answers
- **Root cause resolved?** No. The decoder hypothesis was the only remaining suspect
  explaining #517's collision loss; the clean-decoder run removes that loss (4th-code
  failures 776 vs 857) but also removes the recall gain.
- **Mechanism effective?** No, in the frozen protocol.
- **Recommended metric?** Worse.

## Single formal run
| quantity | value |
|---|---|
| Stage2 collision | 0.072062 |
| audit_loss / swap delta | 0.043460 / 6.44e-05 |
| tau (parts 1–4) | 0.0775 / 0.0805 / 0.0870 / 0.0852 |
| curvatures | -0.363 / -0.411 / -0.405 / -0.409 |
| Stage3 hits | 2,251 |
| test R@10 / R@5 | 0.09086872 / 0.07338931 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #517 | #534 |
|---|---:|---:|---:|
| hits | 2,468 | 2,380 | 2,251 |
| L1 first failure | 11,747 | — | 11,837 |
| L2 first failure | 8,343 | — | 8,652 |
| L3 first failure | 1,038 | — | 1,256 |
| 4th-code failure | 768 | 857 | 776 |
| L2\|L1 | 0.3490 | 0.3618 | 0.3311 |
| L3\|L2 | 0.7612 | 0.6214 | 0.7067 |

Paired: vs graphm3 -217, vs gyrocurv2 -129, vs r2_163 -299, vs r2_123 -315.

## Knowledge increment
- The clean decoder removes the only structural cost of #517 (collision 0.0713 → 0.0721,
  4th-code loss -52), confirming the decoder was the damage.
- A better geometric fit (audit_loss 0.04346 < #517 0.04421) with dimensionless radii ~1
  still loses at **every** level; the readout fit is not the transfer channel.
- #517's prefix gains therefore depended on its four-supervision-sum construction, not on
  the signed readout alone. The pure-readout geometry line is closed.
- H1 and H2 refuted; H3 (frozen tau, radii ~1) and H4 (exact linear cold/c=0) supported.

## Status
Stage2 `stage2_84d5a5f6ceb24e1398a0fbad7109d3d7`; Stage3 `Dec-03-2026_10-31-14`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/233/`.
