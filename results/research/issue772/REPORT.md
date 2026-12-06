# Issue #772 report — graphrecip K_geo v9 full run

## Verdict
**PASS.** Stage3 reaches **2,266 / 24,772** (R@10 **0.0914742450**), **+31.67** over the graphrecip threshold 2,234.33, **+102** over v7 (2,164), **+103** over v8 (2,163), **+39** over #734 (2,227), and **−16** vs #729 (2,282). The v9 tanh amplitude restores the missing dynamic range and clears the gate.

## Locked implementation
- Git SHA `9d4e757ae3`; candidate `TIGER_2018_graphrecip_geokernel_v9_rq`; `model/*.py` byte-identical.
- Signed curvature ordering from v8, amplitude map `f=tanh(z)`:
  `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `K=exp(g f)`.
- Issue729 calibration: `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- Target `2eb51c61…`; 2,052 valid; kernel `0.626079–1.596720`, mean `1.070624`, enhanced `47.7921%` / damped `52.2079%`.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `f1b7fd84bce8f65736ee4659f887c6b7903fc9b18cf48fcc1219f295cc4c1e5c` |
| L1 hard ER | 19.01300782 |
| L3 collision | 0.0461600484 |
| Stage3 hits | **2,266 / 24,772** |
| R@10 | **0.0914742450** |
| R@5 | 0.0727434200 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `154b193f7ce40583cea8c96346c9d11fff2b2047d0b0c82099bc4b7ecd26c9e7` |

First loss: L1 12,855 / L2 7,525 / L3 1,352 / full 774; conditional L2|L1 0.368549, L3|L2 0.692168.

## Paired comparison
| reference | hits | delta |
|---|---:|---:|
| threshold #719 mean | 2,234.33 | **+31.67** |
| v7 #766 | 2,164 | +102 |
| v8 #768 | 2,163 | +103 |
| #500 single | 2,132 | +134 |
| #734 | 2,227 | +39 |
| #729 expert | 2,282 | **−16** |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/400/`**.

## Decision
Graphrecip gate cleared. The four-motif K_geo route is now complete for wedge/m4/m3/recip at the issue thresholds; v9 is the current recip best after v7/v8 (2,266 vs 2,164/2,163). Prepare the graphffl directed-extension evaluation; do not retune recip on this split.
