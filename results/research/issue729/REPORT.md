# Issue #729 — UnifiedCurvKernelRecipRQ

## Mechanism
Target-only unified adaptive kernel on the reciprocal graph.

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565…`), copied file-for-file; `model/*.py` byte-identical.
- Mixed product manifold: two hyperbolic blocks (8-d) and two spherical blocks (8-d), `c=-c_max·σ(θ)` / `c=+c_max·σ(θ)` with `c_max=1`, fitted by `curvdiff` on `graphrecip` for 3000 steps, seed 42.
- Fitted `c = [-0.994333, -0.994150, +0.497443, +0.185471]`; `block_scales=[0.840536,0.687083,0.993526,0.991718]`.
- Held-out SVD32-relative gain `g=(0.257652−0.003139)/0.257652=0.987817`.
- Per edge: `D_-` and `D_+` are the hyperbolic/spherical subspace geodesic norms; `σ_-=median(D_-)=3.86511`, `σ_+=median(D_+)=0.703633`; `K=exp(g·0.5·tanh((D_-/σ_-)^2−(D_+/σ_+)^2))`.
- `K` min/Q25/Q50/Q75/max/mean = `0.61024 / 0.72589 / 0.98279 / 1.41979 / 1.63863 / 1.06401`; enhanced edges 48.714%, damped 51.286%.
- Target SHA-256 `3b572c28…`, digest `8a417eff…`; `g=0`/zero curvature restores the frozen target bit-for-bit.

## Checks
- 45 tests passed; new tests cover `g=0`/zero-curvature unity, end-to-end equality with `graphrecip.build_arrays`, sign identity, bound/symmetry, entry self-loop removal, same-degree topology, mixed-curvature gradcheck, and real target activation.
- 4-rank gloo DDP `DDP_OK world=4`.
- Stage2 smoke PASS; 4 ranks, global batch 4096, 1000 epochs; final collision `0.0421286`.

## Stage2 SID
| item | value |
|---|---:|
| SID SHA-256 | `970f2448…` |
| `l1_hard_er` | 18.4377 |
| L3 collision | 0.0421286 |
| L3 refinement gain | 0.88175 bits |
| distinct L2 prefixes | 6,249 |
| distinct trigrams | 9,504 |
| entropy L1/L2/L3 | 7.5754 / 12.2972 / 13.1789 bits |
| occupancy L1/L2/L3 | 246 / 255 / 256 |

## Stage3 result
Generation `Dec-06-2026_14-03-34`, 150/150 epochs, four ranks, seed 42, beam 20; 24,772 rows.

| metric | value |
|---|---:|
| Recall@10 | **2,282** (0.092120) |
| Recall@5 | 1,790 (0.072259) |
| baseline_ref(recip) r3b | 2,372 |
| delta vs baseline_ref | **−90 hits (−0.363 pp)** |
| S(recip) | 2,402 |
| delta vs S | **−120 hits (−0.484 pp)** |

### Paired comparison
| reference | hits | delta candidate−ref | gained | lost |
|---|---:|---:|---:|---:|
| #719 r3b baseline_ref | 2,372 | −90 | 391 | 481 |
| #500 raw | 2,132 | +150 | 517 | 367 |
| #710 | 2,105 | +177 | 478 | 301 |
| #716 | 2,115 | +167 | 471 | 304 |
| #725 | 2,093 | +189 | 546 | 357 |
| #727 | 2,183 | +99 | 413 | 314 |
| `base_rq` | 2,093 | +189 | 826 | 637 |
| R2 163 | 2,550 | −268 | 349 | 617 |
| R2 123 | 2,566 | −284 | 565 | 849 |

Layout: candidate, #719 r3b, #500, #710, #716, #725, #727 and R2 163 are four-rank; `base_rq` and R2 123 are single-card frozen records. No reference was re-run.

### Layer decomposition
| first loss | rows | share |
|---|---:|---:|
| L1 | 12,605 | 50.88% |
| L2 | 7,706 | 31.11% |
| L3 | 1,380 | 5.57% |
| full SID | 799 | 3.23% |
| hit | 2,282 | 9.21% |

Conditional: L2|L1 = 0.36665, L3|L2 = 0.69065, full|L3 = 0.74067. Zero-hit shares: L1 0.50884, L2 0.81992, L3 0.87563, full 0.90788. `er = l1_hard_er = 18.4377`.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision 0.0421286 < 0.40, quantisation error 0.07817 (0.035–0.100 band), effective rank 6.9224 (<8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T031303Z.json`). R2: `r2:genrec/381/`, 51 files.

## Verdict
**Valid negative result.** Both curvature branches are active and the implementation is clean, but Stage3 is 2,282: below `baseline_ref` 2,372 by 90 and below `S(recip)` 2,402 by 120. The unified kernel improves over #727 (+99) and all earlier recip attempts, but not enough to pass. No tuning, second seed, ablation, or replay.
