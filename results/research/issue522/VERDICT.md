# Issue #522 verdict — hierarchical curvature is implemented correctly and does not help

## Final numbers (single frozen run, 24,772 test rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **this arm `graphm3_hiercurv`** | **2,297** | — | — |
| `graphm3` (Euclidean, phase-2 trigger) | 2,468 | **-171** | -0.690 |
| #517 `graphm3_gyrocurv2` | 2,380 | **-83** | -0.335 |
| `base_rq` (content only) | 2,093 | +204 | +0.824 |
| R2 163 `graphcoord` | 2,550 | -253 | -1.021 |
| R2 123 `beh_rq` | 2,566 | -269 | -1.086 |

R@10 = `0.09272565800096884`.

## Layer decomposition
| stage | graphm3 | #517 | hiercurv |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,560 | **12,954** |
| L2 survivors | 4,397 | 4,572 | 4,327 |
| L3 survivors | 3,236 | 3,237 | 3,153 |
| final hits | 2,468 | 2,380 | 2,297 |
| L2\|L1 | 0.3517 | 0.3640 | 0.3340 |
| L3\|L2 | 0.7360 | 0.7080 | 0.7287 |

The hierarchical field buys the best L1 survivor count of the whole family (+453 over
graphm3, +394 over #517) but gives it back at L2 (-70/-245) and L3 (-83/-84). H1 is
refuted: an independent L3 curvature and per-sample prefix curvature do not recover the
L3 loss. H4 is supported: no curvature readout beats graphm3.

## Implementation audit
- Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/222/`.
- 66 tests pass; sign probe 20/20; the L3 derivative at `c3=0` is exactly `W` under
  `c12=-0.45`, `||q1+q2||=1.5`; per-sample `c(B,4)` passes gradcheck; the Ricci anchor
  leaves encoder gradients `None`; warm multi-batch updates every field parameter;
  mutations A-D are caught; four-rank gloo smoke and the real four-rank run are clean.
- Two engineering faults were fixed before the formal run: the copied `ARM_NAME` still
  pointed at graphm3 (stopped during smoke, no artifact written) and a rank-0-only
  curvature forward entered a DDP `all_reduce` (deadlock after epoch 549; dispatch
  superseded, regression test `test_rank0_inference.py`).

## Curvature evidence
- endpoint all-train: prefix mean 0.0265, std 0.0720, 66.0% positive, range
  [-0.264, 0.359]; `c3 = [0.0280, 0.0262, 0.0397, 0.0351]`; Ricci target Pearson
  0.374 / Spearman 0.339.
- per-eval 4,096-item snapshots: positive share falls 0.78 -> 0.44 -> 0.60 while `c3`
  grows monotonically 0.0036 -> 0.0397; `ricci_loss` rises 1.76e-5 -> 1.59e-4 and the
  endpoint `audit_loss` is 0.044435 (swap delta 6.37e-5), i.e. the field is active and
  graph-fitting but far from saturating the anchor.

## Decision
- The issue's phase-2 trigger (clear positive gain over `graphm3`) is **not met**:
  no migration to `graphwedge`/`graphm4`/`graphffl`; the global/hierarchical Gyro-Linear
  readout line is closed. The next curvature attempt must change supervision or topology,
  not the output-layer curvature map.
- Hypothesis updates: H1 REFUTED; H2 UNTESTED (L1 gain did not carry to L2); H3 UNTESTED
  (anchor correlates but cannot be isolated from the readout); H4 SUPPORTED.
- Deviations from the issue text: curvature snapshots are per-eval, not per-epoch, and
  the field is a separate SHA-bound `hiercurv_field.pth` rather than embedded in
  `graphcoord_head.pth`.
