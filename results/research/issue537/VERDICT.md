# Issue #537 verdict — the curvature encoder wins on L2/L3 but loses L1 and the 4th code

## Answers
- **Root cause resolved?** Partially: putting curvature in the latent generator is the
  best curvature placement so far (2,376 vs 2,380 for the bent-decoder #517), but it
  does not beat the Euclidean baseline.
- **Mechanism effective?** No, in the frozen protocol.
- **Recommended metric?** Worse.

## Valid formal run (after the export-path defect was fixed and re-admitted)
| quantity | value |
|---|---|
| curvatures c0..c3 | -0.2470 / -0.2018 / -0.2281 / -0.2484 |
| tau (frozen at epoch 500) | 0.2521 / 0.2544 / 0.2792 / 0.2348 |
| Stage2 collision | 0.082342 |
| audit_loss / swap delta | 0.045028 / 6.40e-05 |
| l1_hard_er | 14.0782 |
| quant_error / effective rank | 0.0926 / 4.06 |
| Stage3 hits | 2,376 |
| test R@10 / R@5 | 0.09591474 / 0.07742613 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #517 | #537 |
|---|---:|---:|---:|
| hits | 2,468 | 2,380 | 2,376 |
| L1 first failure | 11,747 | 11,806 | 12,487 |
| L2 first failure | 8,343 | 8,168 | 7,963 |
| L3 first failure | 1,038 | 1,037 | 974 |
| 4th-code failure | 768 | 857 | 972 |
| L2\|L1 | 0.3490 | 0.3618 | 0.3518 |
| L3\|L2 | 0.7612 | 0.6214 | 0.7746 |

Paired: vs graphm3 -92, vs gyrocurv2 -4, vs r2_163 -174, vs r2_123 -190.

## Knowledge increment
- Placing the signed curvature on the latent generator recovers the fine-level signal
  (`L2` +380, `L3` +64) and gives the **best L3|L2 of any arm** (0.7746), confirming
  the encoder is the right *site* for curvature.
- The cost moves to the coarse level and the final slot: `L1` +740 first failures and
  4th-code 768 → 972. Net −92.
- The cold start / `c=0` path is bitwise linear with the #488 RNG stream; the frozen
  `export_check` re-export matches the trainer's warm SID after the
  `saved_curvatures` buffer binds the checkpoint to its curvature state.
- H1/H2 refuted; H3/H4 supported. Generation 13 is closed; no rerun.

## Status
Stage2 `stage2_13f43a2211474d9faaa2ee1f87dbd60a`; Stage3 `Dec-03-2026_12-33-46`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/236/`.
