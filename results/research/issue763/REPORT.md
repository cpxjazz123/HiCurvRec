# Issue #763 report — graphm3 K_geo v7 full run

## Verdict
**PASS.** Stage3 reaches **2,377 / 24,772** (R@10 **0.0959551106**), **+75.67** over the graphm3 threshold 2,301.33, **+81** over v5 (#756, 2,296), **+104** over v6 (#759, 2,273), and **+11** over the graphm3 expert #579 (2,366). The balanced continuous kernel clears the gate.

## Locked implementation
- Git SHA `26b7cc6543`; candidate `TIGER_2018_graphm3_geokernel_v7_rq`; `model/*.py` byte-identical.
- Analytic balanced kernel, no amplitude-map lookup:
  `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Target `7a56959f…`; 7,852 valid; kernel `0.855169–1.123861`, mean `0.990809`, enhanced `47.6058%` / damped `52.3942%`.
- Zero curvature bit-identical to `graphm3.build_arrays`; stable SVD retained.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `f70e563c7b80706f8a7280b8e82564f7c84a7d5246d16ebd7d2682d9ae96603a` |
| L1 hard ER | 13.04208629 |
| L3 collision | 0.0780084660 |
| Stage3 hits | **2,377 / 24,772** |
| R@10 | **0.0959551106** |
| R@5 | 0.0776683352 |
| protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `7286b8c5d46b0a0a4d9d7dd60ae91eda98805a56453ffa006262859a53be3038` |

First loss: L1 11,749 / L2 8,644 / L3 1,164 / full 838; conditional L2|L1 0.336251, L3|L2 0.734186; zero-hit L1 0.474285, L2 0.823228, L3 0.870216, full 0.904045.

## Paired comparison
| reference | hits | delta | gained / lost |
|---|---:|---:|---:|
| threshold #653 mean | 2,301.33 | **+75.67** | — |
| v5 #756 | 2,296 | +81 | 442 / 361 |
| v6 #759 | 2,273 | +104 | 481 / 377 |
| graphm3 expert #579 | 2,366 | **+11** | 386 / 375 |
| #488 single baseline | 2,468 | −91 | 385 / 476 |
| R2 163 | 2,550 | −173 | 402 / 575 |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/396/`**.

## Decision
graphm3 gate cleared and the graphm3 expert is exceeded by 11 hits. Proceed to the `graphrecip` v7 first-stage implementation issue (no training); do not continue retuning graphm3 on this split.
