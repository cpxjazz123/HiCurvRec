# Issue #727 — OverlapDampedCurvKernelRQ v2 on reciprocal dyad edges

## Mechanism
Target-only migration of the #647/#663 v2 curvature kernel to `graphrecip`:

- start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (tree `HEAD:a351a565…`), copied file-for-file;
- `model/*.py` byte-identical; no readout-loss change, no behaviour supervision;
- reciprocal adjacency `A = B ⊙ Bᵀ` (zero diagonal, 7,156 directed nonzeros, 2,052 valid items);
- four-block product-manifold calibration from `curvdiff` on `graphrecip` (issue #600):
  `c = [0.57816, 0.42348, 0.67305, 0.50424]`;
- SVD32-relative held-out distortion gain `g = (0.254862 − 0.006524)/0.254862 = 0.974400`;
- `β₋ = 0` (all fitted block curvatures positive), `β₊ = 0.655815`;
- spherical kernel `1 + β₊(1−φ)·g_two_scale`, Jaccard `φ` after removing self-loops;
- kernel weight mean `1.32517`, range `1.03103…1.57893`; `φ` Q10/Q50/Q90 = `0/0/0.15319`, mean `0.04551`;
- target SHA-256 `4ee34e26…`, digest `79d4e57c…`; target is not bit-identical to the frozen graphrecip target (active kernel).

The relative gain uses the calibration's Euclidean SVD32 reference, not its zero-curvature fit. For `graphrecip` the zero-curvature fit already beats the adaptive fit (0.005903 vs 0.006524 raw log distortion), so a zero-baseline gain would be exactly zero and the mechanism would be a no-op. This choice is explicit in the identity and tests; it is not a tuned value.

## Implementation and checks
- 44 tests passed (`tests/`, including nine new kernel tests).
- `c=0 => K≡1`, `c=0` end-to-end equals `graphrecip.build_arrays` for raw/coords/mu/sd/valid/item_ids.
- `φ=0` exactly restores the two-scale kernel; `φ>0` strictly damps; self-loops removed.
- `curvdiff` curvature parameter gradcheck passes; real graph kernel audit and target hash bound.
- Real 4-rank gloo DDP smoke: `DDP_OK world=4`.
- Stage2 `stage2_start`: smoke PASS, four ranks, global batch 4,096, 1,000 epochs, final collision **0.044648**.

## Stage2 SID
| item | value |
|---|---:|
| SID SHA-256 | `bd12d55e…` |
| `l1_hard_er` | 18.6239 |
| L3 collision | 0.044648 |
| L3 refinement gain | 0.83850 bits |
| distinct L2 prefixes | 6,347 |
| distinct trigrams | 9,479 |
| entropy L1/L2/L3 | 7.6073 / 12.3346 / 13.1731 bits |
| occupancy L1/L2/L3 | 252 / 255 / 256 |

## Stage3 result
Generation `Dec-06-2026_13-37-30`, 150/150 epochs, four ranks, seed 42, beam 20; 24,772 test rows.

| metric | value |
|---|---:|
| Recall@10 | **2,183** (0.088124) |
| Recall@5 | 1,759 (0.071008) |
| baseline_ref(recip) r3b | 2,372 |
| **delta vs baseline_ref** | **−189 hits (−0.763 pp)** |
| S(recip) | 2,402 |
| delta vs S | −219 hits (−0.884 pp) |

### Paired comparison
| reference | reference hits | delta candidate−ref | gained rows | lost rows |
|---|---:|---:|---:|---:|
| #719 r3b baseline_ref | 2,372 | −189 | 307 | 496 |
| #500 raw | 2,132 | +51 | 420 | 369 |
| #710 | 2,105 | +78 | 430 | 352 |
| #716 | 2,115 | +68 | 394 | 326 |
| #725 | 2,093 | +90 | 444 | 354 |
| `base_rq` | 2,093 | +90 | 744 | 654 |
| R2 163 | 2,550 | −367 | 301 | 668 |
| R2 123 | 2,566 | −383 | 501 | 884 |

Layout disclosure: candidate, #719 r3b, #500, #710, #716, #725, and R2 163 are four-rank; `base_rq` and R2 123 are single-card (world size 1) frozen records. No reference was re-run.

### Layer decomposition
| first loss | rows | share |
|---|---:|---:|
| L1 | 12,808 | 51.70% |
| L2 | 7,703 | 31.10% |
| L3 | 1,302 | 5.26% |
| full SID | 776 | 3.13% |
| hit | 2,183 | 8.81% |

Conditional: L2|L1 = 0.35615, L3|L2 = 0.69444, full|L3 = 0.73775. Zero-hit shares: L1 0.51704, L2 0.82799, L3 0.88055, full 0.91188.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision 0.044648 < 0.40, quantisation error 0.07234 (0.035–0.100 band), effective rank 5.5185 (<8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T024536Z.json`). R2: `r2:genrec/380/`, 50 files.

## Verdict
**Valid negative result.** The kernel is active and the implementation is clean, but Stage3 is 2183: below `baseline_ref` 2372 by 189 and below `S(recip)` 2402 by 219. The reciprocal graph's fitted curvature is entirely positive, so this v2 migration only adds a Jaccard-damped spherical cohesion factor; that factor does not improve the frozen rank-32 target. No tuning, second seed, ablation, or replay is performed.
