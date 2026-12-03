## #574 completed — rank gate passes A, graphm3 still fails B

The rank-fidelity gate is implemented and verified. It activates 90.8% of the
Signed Ricci kernel on graphwedge and zero on graphm3:

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 gate | `allow=true` | `allow=true` |
| collision | `0.0337633542` | `0.0766982463` |
| Stage3 hits | **`2,489`** | **`2,285`** |
| Recall@10 | `0.1004763443` | `0.0922412401` |
| baseline | #501 2,451 (**+38**) | #488 2,468 (**−183**) |
| vs #572 | **−84** | **−2** |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/264/` | `r2:genrec/265/` |

Gate A passes at 2,489 (8 above the line). Gate B still fails: even with
`g_rank=0` and `c_eff=0`, graphm3 reaches only 2,285, 183 below #488 and 2
below #572. No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue574/VERDICT.md`,
`results/research/issue574/stage3_analysis.json`,
`results/research/issue574/stage3_analysis_m3.json`.
