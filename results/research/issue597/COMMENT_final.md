## #597 completed — gate A PASS (+3), gate B FAIL

ConformalPTRQ adds bounded learnable curvatures and volume-preserving parallel transport to the
L2/L3 residual path, while reusing the `#579` signed-Ricci target.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0369885` | `0.0794195` |
| Stage3 hits | **`2,484`** | **`2,303`** |
| Recall@10 | `0.1002745035` | `0.0929678669` |
| gate line | 2,481 (**+3**) | 2,468 (**−165**) |
| vs #595 / #593 / #579 | −61 / −53 / −126 | +15 / −42 / −63 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/295/` | `r2:genrec/296/` |

The transport is exact at zero curvature, conserves volume (`mean(hat(lambda)^2)=1`), and passes
the full-chain gradient and batch-invariance tests. It improves L2 first-failure on both motifs
(A `7,865` vs `8,202`; B `8,210` vs `9,131`) but does not recover the composite score. H1 is
therefore inconclusive; the assignment/decoder bottleneck remains.

Tests: 49+56 passed (1 skipped), two four-rank DDP smokes with bitwise parameter equality.
No retry, seed, ablation or reference retraining.

Evidence: `results/research/issue597/VERDICT.md`, `DIAGNOSIS.md`, `HYPOTHESES.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
