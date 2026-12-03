## #589 completed — gate A PASS, gate B FAIL

DualGeoSpecRQ adds a manifold local readout to the #579 spectral target.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0397097359` | `0.0792178996` |
| w_spec / w_local | `0.8348 / 0.1652` | `0.8521 / 0.1479` |
| Stage3 hits | **`2,512`** | **`2,396`** |
| Recall@10 | `0.1014048119` | `0.0967221056` |
| gate line | 2,481 (**+31**) | 2,468 (**−72**) |
| vs #579 / #584 | −98 / −87 | **+30** / **+50** |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/283/` | `r2:genrec/284/` |

Gate A passes.  Gate B fails at 2,396, though it improves graphm3 by 30 over
#579.  Important limitation: the frozen VQ STE gives the local loss zero
gradient to every codebook and the encoder, so it trains `head_local` only;
`test_dual_head.py` records this.  The requested L3-codebook gradient is not
realisable without changing the frozen quantizer.  The +30 is therefore a
readout/target effect, not L3 codebook learning.

No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue589/VERDICT.md`, `DIAGNOSIS.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
