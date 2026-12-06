# Issue #730 — UnifiedCurvKernelRecipRQ v2 (radial envelope)

## Mechanism
Target-only v2 of #729 with a joint radial envelope.

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`); `model/*.py` byte-identical.
- Mixed calibration reused from #729: 2 hyperbolic + 2 spherical blocks, `c=[-0.994333,-0.994150,+0.497443,+0.185471]`, block scales `[0.840536,0.687083,0.993526,0.991718]`, `g=0.987817`.
- `σ_-=3.86511`, `σ_+=0.703633`.
- `K=exp(g·0.5·tanh((D̃_-²−D̃_+²) − 0.25(D̃_-²+D̃_+²−2)))`.
- `K` min/Q25/Q50/Q75/max/mean = `0.61024 / 0.71428 / 1.00405 / 1.42855 / 1.63836 / 1.06688`; enhanced 50.363%, damped 49.637%.
- Target SHA-256 `15535808…`, digest `ae919855…`; median `(1,1)` is exactly 1; `g=0`/zero curvature restores the frozen target.

## Checks
- 46 tests passed; new radial tests cover median neutrality, `(0.2,0.2)` enhancement, `(3,3)` damping, and `g=0` neutrality; all #729 checks retained.
- 4-rank gloo DDP `DDP_OK world=4`.
- Stage2 smoke PASS; 4 ranks, global 4096, 1000 epochs; final collision `0.0423302`.

## Stage2 SID
| item | value |
|---|---:|
| SID SHA-256 | `63c49d51…` |
| `l1_hard_er` | 19.8960 |
| L3 collision | 0.0423302 |
| L3 refinement gain | 0.78569 bits |
| distinct L2 prefixes | 6,504 |
| distinct trigrams | 9,502 |
| entropy L1/L2/L3 | 7.6373 / 12.3947 / 13.1804 bits |
| occupancy L1/L2/L3 | 246 / 255 / 256 |

## Stage3 result
Generation `Dec-06-2026_14-27-14`, 150/150 epochs, four ranks, seed 42, beam 20; 24,772 rows.

| metric | value |
|---|---:|
| Recall@10 | **2,231** (0.090061) |
| Recall@5 | 1,753 (0.070765) |
| baseline_ref(recip) r3b | 2,372 |
| delta vs baseline_ref | **−141 hits (−0.569 pp)** |
| S(recip) | 2,402 |
| delta vs S | **−171 hits (−0.690 pp)** |

### Paired comparison
| reference | hits | delta candidate−ref | gained | lost |
|---|---:|---:|---:|---:|
| #719 r3b baseline_ref | 2,372 | −141 | 329 | 470 |
| #500 raw | 2,132 | +99 | 443 | 344 |
| #710 | 2,105 | +126 | 453 | 327 |
| #716 | 2,115 | +116 | 430 | 314 |
| #725 | 2,093 | +138 | 490 | 352 |
| #727 | 2,183 | +48 | 392 | 344 |
| #729 | 2,282 | −51 | 326 | 377 |
| `base_rq` | 2,093 | +138 | 786 | 648 |
| R2 163 | 2,550 | −319 | 344 | 663 |
| R2 123 | 2,566 | −335 | 533 | 868 |

Layout: candidate, #719 r3b, #500, #710, #716, #725, #727, #729 and R2 163 are four-rank; `base_rq` and R2 123 are single-card frozen records. No reference was re-run.

### Layer decomposition
| first loss | rows | share |
|---|---:|---:|
| L1 | 13,218 | 53.36% |
| L2 | 7,317 | 29.54% |
| L3 | 1,117 | 4.51% |
| full SID | 889 | 3.59% |
| hit | 2,231 | 9.01% |

Conditional: L2|L1 = 0.36671, L3|L2 = 0.73637, full|L3 = 0.71506. Zero-hit shares: L1 0.53359, L2 0.82896, L3 0.87405, full 0.90994. `er = l1_hard_er = 19.8960`.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision 0.0423302 < 0.40, quantisation error 0.07494 (0.035–0.100 band), effective rank 6.6231 (<8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T033620Z.json`). R2: `r2:genrec/382/`, 51 files.

## Verdict
**Valid negative result.** The radial envelope is active and breaks the diagonal blind spot, but Stage3 is 2,231: **51 below #729** (2,282), 141 below `baseline_ref` (2,372), and 171 below `S(recip)` (2,402). The v2 envelope therefore hurts the reciprocal target relative to the v1 unified kernel. No tuning, second seed, ablation, or replay.
