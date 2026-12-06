# Issue #768 report — graphrecip K_geo v8 full run

## Verdict
**Target missed, and the v7→v8 edge-correlation fix did not translate to retrieval.** Stage3 is **2,163 / 24,772** (R@10 **0.0873163249**): **−71.33** vs the 2,234.33 threshold, **−119** vs #729, and **−1** vs v7 (2,164). The signed-curvature ranking now correlates with #729 but the score is unchanged.

## Locked implementation
- Git SHA `c213a25105`; candidate `TIGER_2018_graphrecip_geokernel_v8_rq`; `model/*.py` byte-identical.
- Signed curvature kernel: `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `f=z/(1+|z|)`, `K=exp(g f)`.
- Calibration issue729: `c=[−0.994333,−0.994150,+0.497443,+0.185471]`, `g=0.468278`.
- Target `6ab2305a…`; 2,052 valid; kernel `0.658724–1.453885`, mean `1.040317`, enhanced `47.7921%` / damped `52.2079%`.

## Edge diagnostic
| metric | v7 vs #729 | v8 vs #729 |
|---|---:|---:|
| Pearson | −0.6029 | **0.9489** |
| sign agreement | 29.57% | **89.35%** |

Despite the corrected edge ordering, Stage3 moved from 2,164 to 2,163. The residual gap is therefore not the sign of the edge ordering; it lies in target geometry/amplitude or another Stage2/3 interaction.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `4e4e32f5ccf498b1cd5f0c0e5b7cc7f9436358df3db605ae923ef35632e0dd1e` |
| L1 hard ER | 17.98462219 |
| L3 collision | 0.0449506148 |
| Stage3 hits | **2,163 / 24,772** |
| R@10 | **0.0873163249** |
| R@5 | 0.0710075892 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `b426ae49ce6312e62f27d71aba9e235d483d89d815209a37b8f68803d268698a` |

First loss: L1 13,093 / L2 7,572 / L3 1,198 / full 746; conditional L2|L1 0.351657, L3|L2 0.708303.

## Paired comparison
| reference | hits | delta |
|---|---:|---:|
| threshold #719 mean | 2,234.33 | **−71.33** |
| v7 #766 | 2,164 | **−1** |
| #500 single | 2,132 | +31 |
| #734 | 2,227 | −64 |
| #729 expert | 2,282 | **−119** |

## Stage4 / archive
Stage4 **PASS**, `archive_ready=true`, `issues=[]`; R2 **`r2:genrec/399/`**.

## Decision
Do not declare the four-motif route complete and do not start graphffl. v8 disproves the "edge sign reversal" hypothesis as the main cause; the next graphrecip investigation must target the reciprocal target geometry/amplitude (not the edge-order sign) with a fresh structural hypothesis.
