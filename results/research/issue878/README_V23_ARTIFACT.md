# K_geo v23 — Artifact README

Single curvature-driven kernel for five behavioural motifs on Amazon-2018 Instruments under the
frozen Stage3 protocol (24,772 evaluation rows, 150 epochs; beam 20, seed 42). All numbers below
are read from the frozen evidence files in this repository.

## Quick verification (1 command)

```bash
python3 results/research/issue877/ae_verify_all.py
```

Expected: `11 suites / 41 passed`, `AE_READY = true` (about 11 s). The entry runs the read-only suites of issue855..876 and re-verifies the `287`-file / 3,028,086-byte SHA-256 manifest in `results/research/issue876/ARTIFACT_CHECKLIST_V23.json`.

## Paper materials map

| material | path |
|---|---|
| Six-page paper (PDF) | `results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` |
| Paper source (LaTeX) | `results/research/issue875/PAPER_EXPERIMENTS_WITH_FIGURES.tex` |
| Six-table appendix source | `results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex` |
| Figures: 4 x PDF + 300-dpi PNG + captions | `results/research/issue873/` (`FIGURES_CAPTIONS.tex`, `FIGURE_DATA.json`) |
| Plot data and executive summary | `results/research/issue872/PLOT_DATA_V23.json`, `results/research/issue872/EXECUTIVE_SUMMARY_V23.md` |
| External comparison (27 rows) | `results/research/issue869/BASELINE_COMPARISON_V23.json` |
| Reference provenance (60 refs) | `results/research/issue868/REFERENCE_PROVENANCE_V23.json` |
| Overhead and zero-inference-parameter tables | `results/research/issue865/OVERHEAD_TABLE.json`, `results/research/issue865/LATEX_OVERHEAD_TABLE.tex` |
| Complete 29-item refutations | `results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex` |
| Calibration audit | `results/research/issue861/CALIBRATION_AUDIT.json` |
| Reproduction guide | `results/research/issue860/REPRODUCE_GUIDE_V23.md` |
| SHA-256 manifest (all artifacts) | `results/research/issue876/ARTIFACT_CHECKLIST_V23.json` |

## Five-motif frozen arms and R2 archive

| motif | arm | git SHA | hits@10 | R@10 | R2 |
|---|---|---|---:|---:|---|
| wedge | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq` | `5ba9ae1218` | 2497 | 0.1008 | `r2:genrec/428/` |
| m4 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq` | `94caa70ce9` | 2372 | 0.0958 | `r2:genrec/425/` |
| m3 | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq` | `a628e57d0d` | 2414 | 0.0974 | `r2:genrec/431/` |
| recip | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq` | `967e3b6238` | 2289 | 0.0924 | `r2:genrec/432/` |
| ffl | `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq` | `a29c6a4015` | 2292 | 0.0925 | `r2:genrec/433/` |

Five-arm mean hits@10 2,372.80, best 2,497 (wedge). The tables were verified in
`results/research/issue876/ARTIFACT_CHECKLIST_V23.json`; the AE entry above re-runs every read-only
suite and restores the tracked paper PDF after the LaTeX test so the SHA-256 manifest stays valid.
