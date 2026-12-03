## #582 completed — gate A FAIL, gate B not run

The bounded Cauchy positive kernel works as designed but hurts graphwedge.

| item | graphwedge (A) |
|---|---:|
| Stage2 collision | `0.0380971578` |
| alpha_+ / K_sph | `1.113617` / `[1.2437, 3.0286]` |
| Stage3 hits | **`2,472`** |
| Recall@10 | `0.0997900856` |
| gate line | 2,481 (**−9**) |
| vs #501 / #579 / #580 | +21 / **−138** / **−96** |
| Stage4 | `PASS` |
| R2 | `r2:genrec/276/` |

Gate A fails at 2,472.  Per the issue's explicit execution order, gate B was
not run: the graphm3 Cauchy target (`alpha_+=1.025543`, `K_sph [1.0621,
2.7211]`, diagonal 0) was built and unit-tested but not trained.

The mechanism expands positive contrast exactly as specified, yet the same
contrast reduces graphwedge by 138 hits versus #579.  A retry/seed/ablation was
not performed.

Evidence: `results/research/issue582/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `PROVENANCE.json`.
