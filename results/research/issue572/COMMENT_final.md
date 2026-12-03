## #572 completed — both defects fixed; gate A passes, gate B still fails

The two audited defects are fixed and verified:

1. positive-block distance now uses `sqrt(sum_k d_k^2)`; graphm3
   `positive_sigma_fine == sigma_fine == 0.658132313433`;
2. `K_sph` now uses unit-scale exponents with `beta_plus` outside; graphm3
   `K_sph ∈ [1.0000631361, 1.0940654095]`, restoring the designed range.

| item | graphwedge v2 (A) | graphm3 v2 (B) |
|---|---:|---:|
| Stage2 gate | `allow=true` | `allow=true` |
| collision | `0.0324531344` | `0.0714573675` |
| Stage3 hits | **`2,573`** | **`2,287`** |
| Recall@10 | `0.1038672695` | `0.0923219764` |
| baseline | #501 2,451 (**+122**) | #488 2,468 (**−181**) |
| vs #570 | **+10** | **+114** |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/261/` | `r2:genrec/262/` |

Gate A passes at 2,573 (also `+23` over R2 163 and `+7` over R2 123). Gate B
fails at 2,287: the fix repairs the mathematical defect and improves graphm3 by
114 hits versus #570, but it remains 181 below the #488 baseline. No retry,
seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue572/VERDICT.md`,
`results/research/issue572/stage3_analysis.json`,
`results/research/issue572/stage3_analysis_m3.json`.
