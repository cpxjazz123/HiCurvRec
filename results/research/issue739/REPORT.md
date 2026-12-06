# Issue #739 — graphwedge unified-kernel validation

## Mechanism
- Copied from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` to `TIGER_2018_graphwedge_unified_rq`; `model/*.py` byte-identical.
- Reused the #738 template exactly: `K=exp(g·1.0·tanh(Σ c_k(1−r_k²)))`, `r_k=d_k/σ_k`, `σ_k=Q0.50(d_k)`.
- Calibration: free-sign wedge `c=[-0.318715,+0.622218,+0.660948,+0.645086]`, zero-curvature gain `g=0.405094`.
- Target: `results/research/issue739/graphwedge_unified_coords.npz`, 9,913 valid items; kernel range `0.666925–1.496852`, mean `1.028691`, 48.619% enhanced / 51.381% damped.
- No motif branch, no double-kernel product, no Jaccard damping, no #604 orth head.

## Checks
- 41 tests passed; zero-curvature end-to-end equals `graphwedge.build_arrays`, bounds/symmetry/zero-diagonal, real target activation, calibration, and byte-identical `model/*.py`.
- 4-rank gloo DDP smoke `DDP_OK world=4`.
- Stage2: 4 ranks, 1024/rank, global 4096, 1000 epochs; final collision `0.0302358`; SID SHA-256 `5847fc54…`; `l1_hard_er=17.1277`.

## Stage3 result
Generation `Dec-06-2026_16-41-28`, 150/150 epochs, four ranks, batch 1024/rank, seed 42, beam 20; decode trace present.

| metric | value |
|---|---:|
| Recall@10 | **2,459** (0.099265) |
| Recall@5 | 1,976 (0.079767) |
| frozen Euclidean baseline_ref | 2,451 |
| **delta** | **+8 hits (+0.033 pp)** |
| #604 | 2,611 (−152) |
| #579 | 2,610 (−151) |
| #647 | 2,578 (−119) |
| R2 163 | 2,550 (−91) |
| R2 123 | 2,566 (−107) |
| `base_rq` | 2,093 (+366) |

### Layer decomposition
| first loss | rows |
|---|---:|
| L1 | 12,860 |
| L2 | 7,738 |
| L3 | 1,012 |
| full SID | 703 |
| hit | 2,459 |

Conditional: L2|L1 = 0.35040, L3|L2 = 0.75755. Zero-hit shares: L1 0.51913, L2 0.83150, L3 0.87236, full 0.90073.

## Admission, Stage4, archive
Stage3 admission: `allow=true`, collision `0.0302358 < 0.4`; diagnostic warnings only: quantisation error `0.11306` (>0.100) and effective rank `9.0437` (>8.0). Stage4: `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261206T054928Z.json`). R2: `r2:genrec/385/`, 51 files.

## Decision
**PASS** against the required threshold `>2,451` by **+8 hits**. The unified template transfers to `graphwedge` without motif-specific tuning.

Next: `graphm4` with the same template, acceptance `>2,306`; the candidate/template wiring is ready (replace the motif adjacency/target adapter only, keep `alpha=1.0`, rank 32, seed 42, `sigma_k=Q50`, zero-diagonal diffusion).
