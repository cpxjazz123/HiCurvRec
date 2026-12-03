## #570 completed — signed Ricci kernel passes gate A, fails graphm3 gate B

The signed Ricci double kernel resolves the #565 L3 regression on `graphwedge`
and clears phase-A gate A, but the unchanged graphm3 transfer regresses.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 gate | `allow=true` | `allow=true` |
| collision | `0.0364845797` | `0.0750856682` |
| Stage3 hits | **`2,563`** | **`2,173`** |
| Recall@10 | `0.1034635879` | `0.0877200065` |
| baseline reference | #501 2,451 (**+112**) | #488 2,468 (**−295**) |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/258/` | `r2:genrec/259/` |

Gate A passes and is the strongest graphwedge result so far (`+63` over #567).
Gate B fails: graphm3's signed kernel has no negative pruning (`beta_minus=0`)
but its positive-cohesion target still loses 295 hits versus #488. H37 is
supported; H38 is refuted. No retry, seed, ablation, or reference retraining was
performed.

Evidence: `results/research/issue570/VERDICT.md`,
`results/research/issue570/stage3_analysis.json`,
`results/research/issue570/stage3_analysis_m3.json`.
