## #584 completed — gate A PASS, gate B FAIL

The Bonnet-Myers heat operator is exact, but higher-order diffusion hurts graphm3.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0351743600` | `0.0812336223` |
| kappa | `0.0` | `0.3813362122` |
| Stage3 hits | **`2,599`** | **`2,346`** |
| Recall@10 | `0.1049168416` | `0.0947036977` |
| gate line | 2,481 (**+118**) | 2,468 (**−122**) |
| vs #579 / #580 | −11 / +31 | −20 / −16 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/277/` | `r2:genrec/279/` |

Gate A passes at 2,599.  Gate B fails: the heat target
(`kappa=0.381336`, top `1.770883, 1.452636, …`, diagonal 0) reaches 2,346,
which is 16 below the zero-curvature branch (2,362) and 122 below #488.

The operator matches the dense `S+0.5S²+κ(0.5S³+0.25S⁴)` matrix to `<1e-12`
with zero diagonal, and kappa=0 reproduces the #579 target exactly.  The
failure is therefore scientific: higher-order diffusion does not improve the
graphm3 recommendation geometry.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue584/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
