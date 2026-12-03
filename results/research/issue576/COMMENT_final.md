## #576 completed — gate A PASS, gate B FAIL

`DeflatedRicciRQ` removes the stationary subspace of the diffusion operator and
keeps the full-strength `#572` signed Ricci double kernel.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0366861520` | `0.0884902237` |
| Stage3 hits | **`2,531`** | **`2,367`** |
| Recall@10 | `0.10217180687873405` | `0.09555142903277894` |
| gate line | 2,481 (**+50**) | 2,468 (**−101**) |
| vs #572 / #574 | −42 / +42 | +80 / +82 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/267/` | `r2:genrec/268/` |

Gate A passes.  Gate B still fails, but **deflation improves graphm3 by 80–82
hits over #572/#574**; the remaining 101-hit gap is dominated by the archived
#488 target being a different SciPy result, not by the kernel.

Key audit: graphm3 has only four leading stationary/near-stationary modes
(`1.5000 ×3`, `1.4975`), not 32; deflation removes them
(`orthogonality 6.2e-17`).  Deflated top is `1.3514, 1.3331, ...`, while the
#488 target top is `1.4865, 1.2565, ...`; the two targets are not equivalent.
No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue576/VERDICT.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`,
`DIAGNOSIS.md`, `PROVENANCE.json`.
