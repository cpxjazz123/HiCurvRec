# Issue #754 report — graphm4 K_geo v5 full run

## Verdict
**PASS on the issue gate.** Stage3 reaches **2,368 / 24,772** (R@10 **0.0955917972**), strictly above the graphm4 frozen baseline **2,306** by **+62** hits. It is **−36** below the phase-one graphm4 expert reference #663 (2,404) and **+4** above the old #740 route (2,364). The same v5 kernel is transferred unchanged; no graphm4 refit or Jaccard damping.

## Locked implementation
- Git SHA `1c153f8760`; candidate `TIGER_2018_graphm4_geokernel_v5_rq`; `model/*.py` byte-identical.
- Frozen amplitude map `b44576b0…`; `ABS_WEIGHT=2`, `NORM_WEIGHT=0.5`, `LOCAL_WEIGHT=0.2`; stable-SVD builder unchanged.
- Calibration #553: `c=[0.060445,0.308802,0.069431,0.515110]`, `g=0.116375`.
- Target `22e57ea4…`; 9,754 valid; kernel `0.765273–1.060543`, mean `0.946915`, enhanced `14.4497%` / damped `85.5503%`.

## Stage2
| item | value |
|---|---:|
| SID SHA-256 | `3779f857a2dfcbee96710c288cab0e7a9d29575da12fd73d8e50abd56d3be796` |
| L1 hard ER | 13.16331680 |
| L3 collision | 0.0362830075 |
| SID gate | `allow=true`; quant error 0.0858, effective rank 7.94 |

## Stage3
| item | value |
|---|---:|
| hits | **2,368 / 24,772** |
| R@10 | **0.0955917972** |
| R@5 | 0.0766994994 |
| protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `4a86f1d6823acc7383c890920f8b959e8c8bea706f2cf44d1986641c1b3530da` |

First loss: L1 11,936 / L2 8,534 / L3 1,221 / full 713; conditional L2|L1 0.335151, L3|L2 0.716179.

## Paired comparison
| reference | hits | delta | gained / lost |
|---|---:|---:|---:|
| graphm4 baseline #495 | 2,306 | **+62** | 475 / 413 |
| #740 old route | 2,364 | **+4** | — |
| graphm4 expert #663 | 2,404 | −36 | 414 / 450 |
| R2 163 | 2,550 | −182 | 428 / 610 |
| R2 123 | 2,566 | −198 | 646 / 844 |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/392/`**.

## Decision
The graphm4 gate is cleared, so the next motif `graphm3` can enter the first-stage implementation issue (no training). Do not tune graphm4 further against the same test split; #663 remains the stronger graphm4 expert reference, but the required transfer has passed the issue threshold.
