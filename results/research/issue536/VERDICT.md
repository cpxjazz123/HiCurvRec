# Issue #536 verdict — the Ricci-flow target does not beat the Euclidean motif target

## Answers
- **Root cause resolved?** No. The source-geometry hypothesis was the last untested
  source; reweighting it does not recover graphm3.
- **Mechanism effective?** No, in the frozen protocol.
- **Recommended metric?** Worse.

## Single formal run
| quantity | value |
|---|---|
| gamma_raw / gamma* | -0.646870 / **-0.609544** (data-decided sign) |
| kappa median (min / max) | -1.5482 (-1.9459 / +1.5) |
| positive / negative edge share | 0.00455 / 0.99492 |
| multiplier range | e^-0.914 … e^+1.187 (bound e^±3) |
| Stage2 collision | 0.078815 |
| audit_loss / swap delta | 0.040647 / 6.51e-05 |
| l1_hard_er | 13.5116 |
| Stage3 hits | 2,279 |
| test R@10 / R@5 | 0.09199903 / 0.07391410 |

## Decomposition on the same 24,772 rows
| level | graphm3 | #536 |
|---|---:|---:|
| hits | 2,468 | 2,279 |
| L1 first failure | 11,747 | 12,892 |
| L2 first failure | 8,343 | 7,830 |
| L3 first failure | 1,038 | 985 |
| 4th-code failure | 768 | 786 |
| L2\|L1 | 0.3490 | 0.3409 |
| L3\|L2 | 0.7612 | 0.7568 |

Paired: vs graphm3 -189, vs gyrocurv2 -101, vs r2_163 -271, vs r2_123 -287.

## Knowledge increment
- A **lower audit loss** (0.04065 vs graphm3 0.04151) again does not transfer; the
  coordinate fit is not the ranking channel.
- The flow sign comes out **negative** on the real triangle motif: high-weight dense
  edges also carry large degree, so `Cov(log A, kappa) < 0`. The reweighting therefore
  emphasises high-degree low-closure edges and costs **1,145 L1 first failures**.
- L2/L3 survival improves (L2 failures 8,343 → 7,830, L3 1,038 → 985), but that cannot
  compensate the L1 loss. The Euclidean `S + 0.5 S^2` operator is the better coarse
  quantiser.
- H1/H3 refuted, H2 refuted, H4/H5 supported. Generation 12 is closed; no rerun, no
  ablation, per the frozen protocol.

## Status
Stage2 `stage2_cd7d982db6be409fb8584a022c8c8fdf`; Stage3 `Dec-03-2026_11-26-54`;
Stage4 PASS `archive_ready=true`; R2 `r2:genrec/234/`.
