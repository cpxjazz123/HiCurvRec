# Issue #523 closed — both defects confirmed and fixed; corrected mechanism still loses 152 hits to `graphm3`

## Verification of the two reported bugs
- **Readout cold flag**: `hier_graph_loss` defaulted `cold_curvature=True` and the warm
  training step, audit and swap omitted it, so the head was `F.linear` for all 1000
  epochs. Fixed: the keyword is now mandatory and all three warm sites pass `False`.
  Aux-only backward now gives finite non-zero `alpha0` / `w_kappa` / `alpha3` gradients;
  forcing `True` drives all three to `None` (regression + mutation tests).
- **Field gradient sync**: #522 all-reduced/clipped only `head.parameters()`. Fixed with
  `sync_and_clip_external_grads(model, head, field, world_size, clip_norm)`, covering every
  head and field tensor and the joint norm. The four-rank different-shard smoke ends with
  `field_max_rank_diff = 0.000000000000`; the real run records the same `0.0`. The field
  state is also embedded in `graphcoord_head.pth`.

## Corrected formal run (24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_hiercurv2`** | **2,316** | — | — |
| `graphm3` (trigger) | 2,468 | **-152** | -0.614 |
| #522 (defective) | 2,297 | +19 | +0.077 |
| #517 | 2,380 | -64 | -0.258 |
| `base_rq` | 2,093 | +223 | +0.900 |
| R2 163 / R2 123 | 2,550 / 2,566 | -234 / -250 | -0.945 / -1.009 |

`test_R@10 = 0.0934926529953173`.

## Layer decomposition
| stage | graphm3 | #522 | fixed |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,954 | **13,372** |
| L2 survivors | 4,397 | 4,327 | 4,451 |
| L3 survivors | 3,236 | 3,153 | 3,054 |
| final hits | 2,468 | 2,297 | 2,316 |
| L2\|L1 | 0.3517 | 0.3340 | 0.3329 |
| L3\|L2 | 0.7360 | 0.7287 | 0.6861 |

First failures 11,400 / 8,921 / 1,397 / 738; `er = 0.102898 / 0.007659 = 13.435`. The fixes
push L1 to the family best (13,372) and absolute L2 above graphm3 (4,451 vs 4,397), but
`L3|L2` falls to 0.686 and the 4th-level collision absorbs the rest (738 vs 768): net -152.

## Curvature / audit
- per-epoch snapshots (500 rows, epochs 501–1000): prefix mean 0.0249, 66.6% positive,
  `c3 = [0.00288, 0.01050, 0.03475, 0.01400]`; Ricci Pearson 0.3500 / Spearman 0.3205;
  non-Euclidean `audit_loss 0.0451188`, swap `6.37e-5`.
- SID gate: collision 0.0735, quant_error 0.0621, effective rank 4.179, `allow=true`;
  SID sha256 `699a24aa...bb483bd`.
- Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/223/` (57 files).
- 71 tests pass, including the new readout-activation, sync-coverage, mutation and
  different-shard four-rank smoke.

## Decision
- H1 REFUTED (fixes recover only +19 hits), H2 SUPPORTED (correct implementation still
  loses), H3 REFUTED. Per the issue's branching rule, the fifth-generation Forman-Ricci
  hierarchical Gyro-Linear line is formally closed; no migration to
  `graphwedge`/`graphm4`/`graphffl`; a new paradigm is required.
- Knowledge: the #522 negative is a mechanism property, not an implementation artifact.
  Both ends now provably use curvature and the field is rank-consistent; the residual
  failure sits in the L3 branch / 4th-level collision.

Artifacts: `results/research/issue523/` (contract, diagnosis, hypotheses, mutations,
run log, provenance, stage2/3/4 records, analysis, R2); Stage2 run
`stage2_b59c9f56be034ed8b038e9a20c6ebc68`; Stage3 `Dec-03-2026_05-26-27`; R2 223.
