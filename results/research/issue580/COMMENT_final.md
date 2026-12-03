## #580 completed — gate A PASS, gate B FAIL

The rank/distortion efficiency gate behaves exactly as specified: graphwedge
`eta=1` (full curvature), graphm3 `eta=0` (zero-curvature zero-diagonal target).

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0349727877` | `0.0772021770` |
| Stage3 hits | **`2,568`** | **`2,362`** |
| Recall@10 | `0.1036654287` | `0.0953495882` |
| gate line | 2,481 (**+87**) | 2,468 (**−106**) |
| vs #572 / #576 / #579 | −5 / +37 / −42 | +75 / −5 / −4 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/273/` | `r2:genrec/274/` |

Gate A passes.  Gate B still fails: the zero-curvature graphm3 branch reaches
2,362, only 4 below #579's full-kernel 2,366 and 106 below #488.  Thus the
positive-curvature perturbation is not the remaining gate-B cause.

The wedge loss of 42 vs #579 comes from the added `g.sum_duplicates()`
canonicalization changing the target bytes; the gate remains comfortably above
2,481.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue580/VERDICT.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
