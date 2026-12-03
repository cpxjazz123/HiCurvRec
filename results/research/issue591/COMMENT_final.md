## #591 completed — gate A PASS, gate B FAIL

CompScaledRicciRQ scales the zero-diagonal diffusion by component volume, then applies the
`#579` signed-Ricci kernel.  The dead `#589` dual head is removed.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.03668615` | `0.07065108` |
| Stage3 hits | **`2,504`** | **`2,357`** |
| Recall@10 | `0.1010818666` | `0.0951477475` |
| gate line | 2,481 (**+23**) | 2,468 (**−111**) |
| vs #589 / #579 | −8 / −106 | −39 / −9 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/286/` | `r2:genrec/288/` |

Gate A passes.  Gate B fails at 2,357.  The component scaling removed the small-component
Perron spikes (`7,843` spectral-valid nodes, no fragment top-10), but L2 conditional survival
fell to `0.3415` and L2 first failure rose to `8,475`; H1 is refuted.  The binding defect is
assignment/decoder, not the target spectrum.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue591/VERDICT.md`, `DIAGNOSIS.md`, `HYPOTHESES.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
