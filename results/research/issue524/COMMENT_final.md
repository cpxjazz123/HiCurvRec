# Issue #524 closed — CurvChart restores L3 but moves the L2 boundaries; 2,265 hits (-203)

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvchart`** | **2,265** | — | — |
| `graphm3` (trigger) | 2,468 | **-203** | -0.820 |
| #523 | 2,316 | -51 | -0.206 |
| #522 | 2,297 | -32 | -0.129 |
| #517 | 2,380 | -115 | -0.464 |
| `base_rq` | 2,093 | +172 | +0.694 |
| R2 163 / R2 123 | 2,550 / 2,566 | -285 / -301 | -1.150 / -1.215 |

`test_R@10 = 0.09143387695785564`.

## Layer decomposition
| stage | graphm3 | #523 | this arm |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 13,372 | 13,280 |
| L2 survivors | 4,397 | 4,451 | 4,144 |
| L3 survivors | 3,236 | 3,054 | 3,035 |
| final hits | 2,468 | 2,316 | 2,265 |
| L2\|L1 | 0.3517 | 0.3329 | **0.3120** |
| L3\|L2 | 0.7360 | 0.6861 | **0.7324** |
| 4th-level collision loss | 768 | 738 | 770 |

First failures 11,492 / 9,136 / 1,109 / 770; `er = 0.103383 / 0.007268 = 14.224`.
The involutive chart around the unchanged Euclidean RQ+decoder restores L3 (0.7324,
collision 770) but shifts the L2 code boundaries: L2|L1 collapses to 0.3120, costing more
than the L3 recovery. H1 refuted, H2 supported, H3 refuted (latent-only curvature keeps a
high L1, 13,280 > 12,560, without a bent decoder).

## Verification
- 55 tests: reference profile, bitwise zero curvature, exact inverse over the full branch
  grid (max error < 1e-5), energy ratio 1 ± 1e-5, C^1 at c=0, 20/20 sign probe, both
  losses reach alpha, batch-invariant chart-applied `get_indices`, mutations A-D.
- Four-rank different-shard smoke with cold + epoch-500 calibration broadcast + warm 2
  steps + `_rank0_rq_inference`: `chart_max_rank_diff=0.0`, `head_max_rank_diff=0.0`;
  the formal run records the same zeros.
- Curvature: c `[-0.4703,-0.4712,-0.4702,-0.4715]`, gamma h `[0.9830,0.9563,0.9689,0.9807]`,
  gamma Y `[0.9784,0.9583,0.9528,0.9293]`; frozen radii h `[0.1193,0.1192,0.1247,0.1181]`,
  y `[42.73,38.71,37.43,33.74]` (heavy-tailed); non-Euclidean `audit_loss 0.020625`,
  swap `4.21e-5`.
- SID gate: collision 0.0742, quant_error 0.0582, effective rank 4.635, `allow=true`.
- Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/224/` (51 files).

## Decision
Verified implementation, still <= 2,468: close the sixth-generation CurvChart line per
the issue rule; no `graphwedge`/`graphm4`/`graphffl` migration. Knowledge: preserving the
Euclidean decoder does fix the L3 collapse of the hierarchy, but pre-RQ latent bending
moves the L2 assignment geometry and loses more than it recovers. Future curvature work
must keep both the decoder and the L2 assignment intact, or change supervision/topology.

Artifacts: `results/research/issue524/`; Stage2 run
`stage2_7d027182fbef471db836a2898a42a7dc`; Stage3 `Dec-03-2026_06-10-45`; R2 224.
