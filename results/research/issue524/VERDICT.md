# Issue #524 verdict — the involutive chart restores L3 but breaks L2; net -203

## Final numbers (single frozen run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_curvchart`** | **2,265** | — | — |
| `graphm3` (Euclidean trigger) | 2,468 | **-203** | -0.820 |
| #523 `graphm3_hiercurv2` | 2,316 | -51 | -0.206 |
| #522 `graphm3_hiercurv` | 2,297 | -32 | -0.129 |
| #517 `graphm3_gyrocurv2` | 2,380 | -115 | -0.464 |
| `base_rq` | 2,093 | +172 | +0.694 |
| R2 163 | 2,550 | -285 | -1.150 |
| R2 123 | 2,566 | -301 | -1.215 |

R@10 = `0.09143387695785564`; the phase-2 trigger is not met and the sixth-generation
CurvChart line is closed.

## Layer decomposition
| stage | graphm3 | #523 | CurvChart |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 13,372 | 13,280 |
| L2 survivors | 4,397 | 4,451 | 4,144 |
| L3 survivors | 3,236 | 3,054 | 3,035 |
| final hits | 2,468 | 2,316 | 2,265 |
| L2\|L1 | 0.3517 | 0.3329 | **0.3120** |
| L3\|L2 | 0.7360 | 0.6861 | **0.7324** |
| 4th-level collision loss | 768 | 738 | 770 |

The native Euclidean decoder restores L3 (0.7324 vs #523's 0.6861; collision 770 vs 768),
but the charted latent feeding RQ moves the L2 code boundaries: L2|L1 drops to 0.3120,
a new failure mode that costs more than the L3 recovery gains. H1 refuted; H2 supported.
H3 refuted in the weak sense: latent-only curvature reproduces a high L1 (13,280 > 12,560)
without bending the decoder, so the coarse gain is not exclusively decoder-side.

## Implementation verification
- 55 tests pass: independent scalar profile, bitwise zero-curvature identity, exact
  inverse over the full branch grid (`|c|` in {0,1e-8,1e-6,1e-4,0.1,0.5}, rho up to 10,
  max error < 1e-5), energy ratio 1 ± 1e-5, C^1 at c=0, 20/20 sign probe, recon and graph
  losses both reach alpha, `get_indices` batch-invariant and chart-applied, mutations A-D.
- Four-rank different-shard smoke: cold + calibration broadcast + warm 2 steps +
  `_rank0_rq_inference`, `chart_max_rank_diff = 0.0`, `head_max_rank_diff = 0.0`.
- Formal run: chart max rank diff 0.0, head max rank diff 0.0; frozen radii
  h `[0.1193,0.1192,0.1247,0.1181]`, y `[42.729,38.711,37.432,33.740]` (heavy-tailed);
  c saturates `[-0.470, -0.471, -0.470, -0.471]`, gamma h `[0.9830,0.9563,0.9689,0.9807]`.

## Decision
- Verified implementation, still <= 2,468: close the sixth-generation CurvChart line per
  the issue rule, no cross-motif migration, record the L2 attribution.
- Knowledge increment: preserving the Euclidean decoder does fix the L3 collapse of the
  hierarchical gyro variants, but wrapping the latent before RQ shifts L2 assignments and
  loses more than it recovers. Future curvature work must leave both the decoder and the
  L2 assignment geometry intact, or change supervision/topology instead.
