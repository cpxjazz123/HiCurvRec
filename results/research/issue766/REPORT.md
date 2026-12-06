# Issue #766 report — graphrecip K_geo v7 full run

## Verdict
**Target missed.** Stage3 is **2,164 / 24,772** (R@10 **0.0873566930**), **−70.33** vs the graphrecip threshold 2,234.33, **−118** vs #729 (2,282) and **−63** vs #734 (2,227); it is only **+32** over the single #500 run (2,132). The fourth motif is not cleared.

## Locked implementation
- Git SHA `233963d2c6`; candidate `TIGER_2018_graphrecip_geokernel_v7_rq`; `model/*.py` byte-identical.
- Frozen #761 balanced continuous kernel: `z=2(1−(D/q50)²)+0.5(1−mean r²)+0.2Σw(1−r²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Mixed-sign issue729 calibration: `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- Target `99ff7b9f…`; 2,052 valid; kernel `0.650967–1.405704`, mean `0.947582`, enhanced `41.3918%` / damped `58.6082%`.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `bfa428a972df1727ec4295b82e3c00665a747be18a82629c5b478484ffb71c61` |
| L1 hard ER | 18.85058862 |
| L3 collision | 0.0457569039 |
| Stage3 hits | **2,164 / 24,772** |
| R@10 | **0.0873566930** |
| R@5 | 0.0695947037 |
| protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `4422d5e2e925ed12c905f31c8080e3618296bbae541c5dcc920d567d8d7f4f83` |

First loss: L1 13,301 / L2 7,460 / L3 1,227 / full 620; conditional L2|L1 0.349664, L3|L2 0.694091; zero-hit L1 0.536937, L2 0.838083, L3 0.887615, full 0.912643.

## Paired comparison
| reference | hits | delta |
|---|---:|---:|
| threshold #719 mean | 2,234.33 | **−70.33** |
| #500 single | 2,132 | +32 |
| #734 | 2,227 | −63 |
| #729 expert | 2,282 | **−118** |
| base_rq | 2,093 | +71 |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/397/`**.

## Decision
The fourth motif does **not** clear its gate; do not declare the four-motif K_geo route complete and do not proceed to graphffl. The balanced kernel transfers to m3 but not to reciprocal mixed-sign structure; graphrecip needs a separate structural diagnosis (kernel vs reciprocal target geometry) before a v8.
