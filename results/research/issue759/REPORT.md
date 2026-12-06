# Issue #759 report — graphm3 K_geo v6 full run

## Verdict
**Target missed.** Stage3 is **2,273 / 24,772** (R@10 **0.0917568222**): **−28.33** vs the graphm3 threshold 2,301.33 and **−23** vs the v5 run (#756, 2,296). Removing the binary decay switch made the mechanism mathematically continuous but did not improve retrieval; the graphm3 gap remains.

## Locked implementation
- Git SHA `4c33fd6de0`; candidate `TIGER_2018_graphm3_geokernel_v6_rq`; `model/*.py` byte-identical.
- Analytic kernel, no amplitude-map lookup:
  `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`,
  `p=max(softplus(z)−ln2,0)`, `n=softplus(−z)−ln2`,
  `f=0.5 tanh(p/0.5)−4.5 tanh(n/4.5)`, `K=exp(g f)`.
- Continuous and sign-independent; target `2a87d27a…`; 7,852 valid; kernel `0.484738–1.197542`, mean `0.965176`, enhanced `47.6058%` / damped `52.3942%`.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `bb4a47684bb9c2396ea110fd133ccd1ad402d24f4cafa2299310d3dd84c330a9` |
| L1 hard ER | 13.49322516 |
| L3 collision | 0.0740778069 |
| Stage3 hits | **2,273 / 24,772** |
| R@10 | 0.0917568222 |
| R@5 | 0.0731874697 |
| protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `83669ebbb64fbb094fb4e5c6ddbf0d87ba6a1eae61243344c7e0e0a519fec5f9` |

First loss: L1 11,938 / L2 8,412 / L3 1,339 / full 787 (same audit structure as v5); conditional L2|L1 0.344554, L3|L2 0.697196.

## Paired comparison
| reference | hits | delta | gained / lost |
|---|---:|---:|---:|
| threshold #653 mean | 2,301.33 | **−28.33** | — |
| v5 #756 | 2,296 | **−23** | 370 / 393 |
| #488 single baseline | 2,468 | **−195** | 321 / 516 |
| graphm3 expert #579 | 2,366 | **−93** | 357 / 450 |
| base_rq | 2,093 | +180 | 829 / 649 |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/395/`**.

## Decision
Do not start graphrecip. The continuous v6 decay branch is not the missing graphm3 mechanism: even with 52.4% damped (not v5's 90.1%) the score drops by 23. graphm3's target needs a separate structural fix; the v6 result is archived negative evidence.
