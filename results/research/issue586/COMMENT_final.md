## #586 completed — gate A FAIL, gate B not run

Isotropic spectrum preservation is algebraically exact but breaks the recall
pipeline on graphwedge.

| item | graphwedge (A) |
|---|---:|
| Stage2 collision | `0.0854666398` |
| s_iso | `0.0280912987` |
| Stage3 hits | **`2,340`** |
| Recall@10 | `0.0944614888` |
| gate line | 2,481 (**−141**) |
| vs #501 / #579 / #584 | −111 / **−270** / **−259** |
| Stage4 | `PASS` |
| R2 | `r2:genrec/280/` |

The target preserves the singular-value weights (`sd` all equal, global RMS 1,
distance ratio `1/s_iso`) and changes the collision rate from 0.0366 to 0.0855,
but recall collapses.  Gate A fails, so gate B was not run; the graphm3 iso
target was built and unit-tested but not trained.

The issue's premise that column z-score is a pure algebraic loss is refuted by
this run: preserving the spectrum without rebalancing columns harms the
quantizer/recall tradeoff.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue586/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `PROVENANCE.json`.
