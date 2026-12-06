# Issue #734 — per-block signed-curvature weighted unified kernel (v4)

## Mechanism
Target-only v4 using the free-sign 4-block calibration.

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`); `model/*.py` byte-identical.
- Free-sign calibration from issue #600: `curvatures=[0.578157,0.423478,0.673045,0.504241]`, block scales from `motif_recip_curvdiff_coords.npz`; held-out SVD32-relative gain `g=0.974400`.
- Per-block median bandwidths: `sigmas=[0.443335,0.572467,0.518627,0.558200]`.
- `E=Σ_k (−c_k)(d_k²/σ_k²−1)`, `K=exp(g·tanh(E))`, `A'=A⊙K`.
- `K` min/Q25/Q50/Q75/max/mean = `0.37742 / 0.45781 / 0.88411 / 1.56615 / 2.57999 / 1.04948`; enhanced 45.472%, damped 54.528%.
- Target SHA-256 `1e97977f…`, digest `6701aab4…`.
- The active free-sign diffusion matrix did not converge under the frozen ARPACK path; target construction uses deterministic PROPACK SVD, while the `c=0` path retains the frozen SVD and remains bit-identical to `graphrecip.build_arrays`.

## Checks
- 46 tests passed; new tests cover zero curvature/g=0, positive/negative block energy signs, bound, edge symmetry, self-loop removal, same-degree topology, free-curvature gradcheck, and real target activation.
- 4-rank gloo DDP `DDP_OK world=4`.
- Stage2 smoke PASS; four ranks, 1024/rank, global 4096, 1000 epochs; final collision `0.0494860`.

## Stage2 SID
| item | value |
|---|---:|
| SID SHA-256 | `03493775…` |
| `l1_hard_er` | 19.0466 |
| L3 collision | 0.0494860 |
| L3 refinement gain | 0.92782 bits |
| distinct L2 prefixes | 6,075 |
| distinct trigrams | 9,431 |
| entropy L1/L2/L3 | 7.5674 / 12.2363 / 13.1641 bits |
| occupancy L1/L2/L3 | 246 / 255 / 256 |

## Stage3 result
Generation `Dec-06-2026_15-54-00`, 150/150 epochs, four ranks, batch 1024/rank (global 4096), seed 42, beam 20; 24,772 rows.

| metric | value |
|---|---:|
| Recall@10 | **2,227** (0.089900) |
| Recall@5 | 1,750 (0.070644) |
| baseline_ref(recip) r3b | 2,372 |
| delta vs baseline_ref | **−145 hits (−0.585 pp)** |
| S(recip) | 2,402 |
| delta vs S | **−175 hits (−0.706 pp)** |

### Paired comparison
| reference | hits | delta candidate−ref | gained | lost |
|---|---:|---:|---:|---:|
| #719 r3b baseline_ref | 2,372 | −145 | 338 | 483 |
| #500 raw | 2,132 | +95 | 438 | 343 |
| #710 | 2,105 | +122 | 448 | 326 |
| #716 | 2,115 | +112 | 432 | 320 |
| #725 | 2,093 | +134 | 465 | 331 |
| #727 | 2,183 | +44 | 378 | 334 |
| #729 | 2,282 | −55 | 370 | 425 |
| #730 | 2,231 | −4 | 354 | 358 |
| #732 | 2,198 | +29 | 385 | 356 |
| `base_rq` | 2,093 | +134 | 775 | 641 |
| R2 163 | 2,550 | −323 | 336 | 659 |
| R2 123 | 2,566 | −339 | 523 | 862 |

Layout: all comparison runs use four ranks and batch 1024/rank except `base_rq` and R2 123, which are single-card frozen records. No reference was re-run.

### Layer decomposition
| first loss | rows | share |
|---|---:|---:|
| L1 | 13,041 | 52.64% |
| L2 | 7,368 | 29.74% |
| L3 | 1,184 | 4.78% |
| full SID | 952 | 3.84% |
| hit | 2,227 | 8.99% |

Conditional: L2|L1 = 0.37192, L3|L2 = 0.72863, full|L3 = 0.70053. Zero-hit shares: L1 0.52644, L2 0.82387, L3 0.87167, full 0.91010. `er = l1_hard_er = 19.0466`.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision 0.0494860 < 0.40, quantisation error 0.06864 (0.035–0.100 band), effective rank 5.6412 (<8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T050236Z.json`). R2: `r2:genrec/384/`, 51 files.

## Protocol note
An initial Stage3 launch inherited a transient global `BATCH_SIZE=4096` change; it is excluded from the formal result and discarded as protocol-invalid (batch 4096). The formal run above uses the frozen 1024/rank, global 4096 protocol and is the one audited and archived.

## Verdict
**Valid negative result.** The per-block signed-curvature kernel is active and improves over #732 (+29), but is 4 below #730, 55 below #729, 145 below `baseline_ref` (2,372), and 175 below `S(recip)` (2,402). No tuning, additional seed, ablation, or replay of the formal run.
