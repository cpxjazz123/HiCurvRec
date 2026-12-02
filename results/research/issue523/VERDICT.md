# Issue #523 verdict — both defects are real; the corrected mechanism still loses

## Final numbers (single corrected run, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_hiercurv2` (fixed)** | **2,316** | — | — |
| `graphm3` (Euclidean, phase-2 trigger) | 2,468 | **-152** | -0.614 |
| #522 (defective implementation) | 2,297 | **+19** | +0.077 |
| #517 `graphm3_gyrocurv2` | 2,380 | -64 | -0.258 |
| `base_rq` | 2,093 | +223 | +0.900 |
| R2 163 | 2,550 | -234 | -0.945 |
| R2 123 | 2,566 | -250 | -1.009 |

R@10 = `0.0934926529953173`; the issue's phase-2 trigger is not met, so the fifth-generation
Forman-Ricci hierarchical Gyro-Linear line is formally closed and a new paradigm must open.

## Layer decomposition
| stage | graphm3 | #522 | fixed |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,954 | **13,372** |
| L2 survivors | 4,397 | 4,327 | 4,451 |
| L3 survivors | 3,236 | 3,153 | 3,054 |
| final hits | 2,468 | 2,297 | 2,316 |
| L2\|L1 | 0.3517 | 0.3340 | 0.3329 |
| L3\|L2 | 0.7360 | 0.7287 | 0.6861 |

First failures 11,400 / 8,921 / 1,397 / 738; `er = 13.435`. The fixes raise L1 and the
absolute L2 survivor count above graphm3 (4,451 vs 4,397) but the L3 conditional collapses
(0.686 vs 0.736), giving back the gain; the fourth-level collision is better
(738 vs 768), so the net remains -152.

## Fix verification
- `hier_graph_loss` has no default `cold_curvature`; all three warm call sites pass `False`.
  Aux-only backward gives finite non-zero gradients on `alpha0`, `w_kappa`, `alpha3`;
  `cold_curvature=True` drives all three to `None`.
- `sync_and_clip_external_grads` is used after every backward; its test observes every
  head/field gradient in `all_reduce` and the joint clip list. Endpoint
  `field_max_rank_diff = 0.0`; the field state is embedded in `graphcoord_head.pth`.
- Four-rank different-shard smoke: cold 1 step + warm 2 batches + `_rank0_rq_inference`,
  `field_max_rank_diff = 0.000000000000`.
- 71 tests pass; non-Euclidean audit loss `0.045119`, Ricci Pearson 0.350 / Spearman 0.321.

## Decision and knowledge
- Both reported defects were real; fixing them changes the result by only +19 hits.
  H1 (fixes recover a gain) is REFUTED; H2 (correct implementation still does not beat
  graphm3) is SUPPORTED; H3 is REFUTED as stated.
- Knowledge increment: the negative is a property of the mechanism, not of the
  implementation. Readout curvature is now demonstrably active on both ends, gradients
  are rank-consistent, and the hierarchy still fails on the L3 residual / 4th-level
  collision. Future curvature work must change supervision or topology.
- Stage4 PASS, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/223/`.
