## #579 completed — diagonal defect confirmed, gate A PASS, gate B FAIL

The SciPy 1.13.1 defect is real: the real graphm3 diffusion matrix keeps
**7,841** diagonal entries (max `0.25`) after `GC.diffusion_matrix`, and
`has_canonical_format == False`.  Explicit subtraction leaves diagonal `0.0`.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0365853659` | `0.0780084660` |
| Stage3 hits | **`2,610`** | **`2,366`** |
| Recall@10 | `0.1053608913` | `0.0955110609` |
| gate line | 2,481 (**+129**) | 2,468 (**−102**) |
| vs #572 / #576 | +37 / +79 | +79 / −1 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/270/` | `r2:genrec/271/` |

The repair strongly improves graphwedge but does not recover the #488
graphm3 spectrum: repaired top-5 is `1.482250, 1.256015, 1.25, 1.25, 1.25`;
#488 is `1.486512, 1.256488, 1.25, 1.25, 1.25` (max diff `0.00426`).
Graphm3 lands at 2,366, one hit below #576 and 102 below the frozen line.
The issue's claim that zero-diagonal repair alone recovers 2,468 is therefore
not supported by this run.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue579/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
