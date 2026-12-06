# Issue #732 — UnifiedCurvKernelRecipRQ v3 (two-scale Q25/Q50)

## Mechanism
Target-only two-scale version of #729; no radial envelope.

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`); `model/*.py` byte-identical.
- Mixed calibration reused from #729: `c=[-0.994333,-0.994150,+0.497443,+0.185471]`, `g=0.987817`.
- Quantile bandwidths: `σ_-f=3.284268`, `σ_-c=3.865111`, `σ_+f=0.530257`, `σ_+c=0.703633`.
- `K=exp(g·0.5·0.5[tanh(D_-²/σ_-f²−D_+²/σ_+f²)+tanh(D_-²/σ_-c²−D_+²/σ_+c²)])`.
- `K` min/Q25/Q50/Q75/max/mean = `0.61024 / 0.67802 / 0.90282 / 1.44204 / 1.63867 / 1.03588`; enhanced 44.075%, damped 55.925%.
- Target SHA-256 `b0ad1149…`, digest `0b155775…`; equal fine/coarse reduces exactly to #729 v1; `g=0`/zero curvature restores the frozen target.

## Checks
- 46 tests passed; new equal-scale v1 reduction test; all zero-curvature, end-to-end, bound, self-loop, topology, gradcheck, target activation and 4-rank DDP checks.
- Stage2 smoke PASS; four ranks, global 4096, 1000 epochs; final collision `0.0410200`.

## Stage2 SID
| item | value |
|---|---:|
| SID SHA-256 | `21dae88f…` |
| `l1_hard_er` | 19.1785 |
| L3 collision | 0.0410200 |
| L3 refinement gain | 0.80969 bits |
| distinct L2 prefixes | 6,483 |
| distinct trigrams | 9,515 |
| entropy L1/L2/L3 | 7.6098 / 12.3749 / 13.1846 bits |
| occupancy L1/L2/L3 | 246 / 255 / 256 |

## Stage3 result
Generation `Dec-06-2026_14-49-50`, 150/150 epochs, four ranks, seed 42, beam 20; 24,772 rows.

| metric | value |
|---|---:|
| Recall@10 | **2,198** (0.088729) |
| Recall@5 | 1,766 (0.071290) |
| baseline_ref(recip) r3b | 2,372 |
| delta vs baseline_ref | **−174 hits (−0.702 pp)** |
| S(recip) | 2,402 |
| delta vs S | **−204 hits (−0.824 pp)** |

### Paired comparison
| reference | hits | delta candidate−ref | gained | lost |
|---|---:|---:|---:|---:|
| #719 r3b baseline_ref | 2,372 | −174 | 335 | 509 |
| #500 raw | 2,132 | +66 | 447 | 381 |
| #710 | 2,105 | +93 | 441 | 348 |
| #716 | 2,115 | +83 | 421 | 338 |
| #725 | 2,093 | +105 | 467 | 362 |
| #727 | 2,183 | +15 | 359 | 344 |
| #729 | 2,282 | −84 | 322 | 406 |
| #730 | 2,231 | −33 | 335 | 368 |
| `base_rq` | 2,093 | +105 | 764 | 659 |
| R2 163 | 2,550 | −352 | 311 | 663 |
| R2 123 | 2,566 | −368 | 523 | 891 |

Layout: candidate, #719 r3b, #500, #710, #716, #725, #727, #729, #730 and R2 163 are four-rank; `base_rq` and R2 123 are single-card frozen records. No reference was re-run.

### Layer decomposition
| first loss | rows | share |
|---|---:|---:|
| L1 | 12,926 | 52.18% |
| L2 | 7,598 | 30.67% |
| L3 | 1,259 | 5.08% |
| full SID | 791 | 3.19% |
| hit | 2,198 | 8.87% |

Conditional: L2|L1 = 0.35860, L3|L2 = 0.70363, full|L3 = 0.73536. Zero-hit shares: L1 0.52180, L2 0.82852, L3 0.87934, full 0.91127. `er = l1_hard_er = 19.1785`.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision 0.0410200 < 0.40, quantisation error 0.07691 (0.035–0.100 band), effective rank 6.8910 (<8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T035826Z.json`). R2: `r2:genrec/383/`, 51 files.

## Verdict
**Valid negative result.** The two-scale kernel is active but Stage3 is 2,198: below #729 (2,282) by 84, #730 (2,231) by 33, `baseline_ref` (2,372) by 174, and `S(recip)` (2,402) by 204. No tuning, second seed, ablation, or replay.
