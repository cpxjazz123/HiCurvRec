# Issue #749 report — rank–amplitude decoupled K_geo v4

## Verdict
**Target not met, but the hypothesis is falsified cleanly.** v4 matches the #579 edge marginal almost exactly, yet reaches only **2,474 / 24,772** (R@10 **0.0998708219**): **+8** over v3 (#748, 2,466), **−4** vs v1 (#741, 2,478), **−136** vs #579 (2,610). Marginal amplitude is not the missing 144 hits.

## Pre-flight diagnostics
| statistic | v3 | v4 | #579 |
|---|---:|---:|---:|
| Q05 | 0.2501 | 0.1892 | 0.1892 |
| Q25 | 0.3512 | 0.4528 | 0.4528 |
| Q50 | 0.6142 | 0.7426 | 0.7426 |
| Q75 | 1.0068 | 0.8992 | 0.8992 |
| Q95 | 1.1482 | 1.0183 | 1.0181 |
| mean | 0.6643 | 0.6719 | 0.6719 |
| enhanced share | 25.34% | **7.2943%** | 7.2943% |
| strong decay (<0.5) | 40.00% | 28.01% | 28.01% |

Edge Spearman v4 vs #579: **0.999825**; max abs edge-weight difference **0.04076**. The target-build modules are byte-identical (`zero_diag.py 7bced25e…`, `graphcoord.py 78fae731…`). So the remaining gap is not the marginal map or a different `build_arrays` implementation.

## v4 mechanism
- Score: `S=2(1−(D_full/q25(D))²)+0.5(1−mean r²)+0.2Σw(1−r²)` (same rank layer as v3).
- Fixed 257-knot monotone quantile map `M(S)` fitted to `log(K_579)/g`; `K=exp(g·M(S))`.
- Single scalar map; no two-kernel product, no `+1` residual head, no motif branch.
- Zero curvature `g=0` returns exactly 1.
- Target `7faf4c3e…`; 9,913 valid; kernel `0.160643–1.227049`, mean `0.671899`.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `e89824ec145e1991bc8d8d2155e8e2fb29c1350541193e783bbcb692c310e824` |
| L1 hard ER | 17.95232813 |
| L3 collision | 0.0378955856 |
| Stage3 hits | **2,474 / 24,772** |
| R@10 | 0.0998708219 |
| R@5 | 0.0793234297 |
| Stage3 protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |

First loss: L1 12,012 / L2 8,124 / L3 1,362 / full 800; conditional L2|L1 0.363323, L3|L2 0.706212.
Paired: baseline +23 (474/451), #739 +15, v1 −4 (444/448), v3 +8 (437/429), #579 −136 (382/518), #604 −137, R2 163 −76, R2 123 −92.

## Why matching the marginal did not recover #579
v4's edge weights are almost pointwise equal to #579, but its diffusion target coordinates still differ: mean absolute coordinate difference `0.309` (sign-aligned `0.281`), pairwise-distance correlation `0.99518`, mean pairwise-distance difference `0.264`. The target SVD/diffusion amplifies the remaining tiny edge-weight differences into a different Stage2 target geometry; the 136-hit gap therefore survives.

## Decision
Do not migrate v4. The next iteration must stop treating the edge marginal as the free variable and audit **target geometry stability**: deterministic SVD sign/rotation handling and the effect of tiny edge perturbations on `zero_diag.build_arrays`; the exact #579 target geometry is the upper-bound diagnostic. The issue's target (>2,479) is not met, so this is archived as a negative result, not a migration basis.
