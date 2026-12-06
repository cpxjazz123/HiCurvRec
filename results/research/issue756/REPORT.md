# Issue #756 report — graphm3 K_geo v5 full run

## Verdict
**Target missed by 6 hits.** Stage3 is **2,296 / 24,772** (R@10 **0.0926852898**), below the graphm3 threshold **2,301.33** and below the disclosed #488 single-run baseline **2,468**; it is **−70** vs graphm3 expert #579 (2,366). The graphm4 transfer success does not carry to graphm3.

## Locked implementation
- Git SHA `efecebcc5`; candidate `TIGER_2018_graphm3_geokernel_v5_rq`; `model/*.py` byte-identical.
- Frozen amplitude map `b44576b0…`; `ABS_WEIGHT=2`, `NORM_WEIGHT=0.5`, `LOCAL_WEIGHT=0.2`; stable-SVD builder unchanged.
- Calibration #572: `c=[0.591746,0.543259,0.510909,0.381336]`, `g=0.160922`.
- Target `0d2325fb…`; 7,852 valid; kernel `0.483652–1.084676`, mean `0.891206`, enhanced `9.8942%` / damped `90.1058%`.

## Stage2
| item | value |
|---|---:|
| SID SHA-256 | `2c3c0d976691748f88b8ecfded54b2c4ca1566b3873035b172d8fad1d734b899` |
| L1 hard ER | 15.53024793 |
| L3 collision | 0.0790163274 |
| SID gate | `allow=true`; quant error 0.0593, effective rank 4.43 |

## Stage3
| item | value |
|---|---:|
| hits | **2,296 / 24,772** |
| R@10 | **0.0926852898** |
| R@5 | 0.0747618279 |
| protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `9d7cd72e78c6715cf86e731697bde8187bdc6a50fd3058e9e0134e0c0651a999` |

First loss: L1 11,938 / L2 8,412 / L3 1,339 / full 787; conditional L2|L1 0.344554, L3|L2 0.697196; zero-hit L1 0.481915, L2 0.821492, L3 0.875545, full 0.907315.

## Paired comparison
| reference | hits | delta | gained / lost |
|---|---:|---:|---:|
| graphm3 threshold #653 mean | 2,301.33 | **−5.33** | — |
| #488 single baseline | 2,468 | **−172** | 327 / 499 |
| graphm3 expert #579 | 2,366 | **−70** | 351 / 421 |
| base_rq | 2,093 | +203 | 836 / 633 |
| R2 163 | 2,550 | −254 | 353 / 607 |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/394/`**.

## Decision
Do not start graphrecip migration. graphm3 v5 is archived as a negative result: the universal v5 rank-amplitude/stable-SVD construction does not clear the graphm3 mean threshold, so the remaining gap must be diagnosed in the graphm3 target geometry/kernel interaction before any further motif transfer.
