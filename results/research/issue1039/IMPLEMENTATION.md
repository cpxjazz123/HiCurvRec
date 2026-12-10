# Issue #1039 — U2 CALK first segment

## Mechanism
Frozen Phase 1 euclidean target, graph, model and SID export. Only the Stage2
graph-coordinate loss is reweighted per item:

`u_i,k = ||raw_i[k*8:(k+1)*8]|| / block_scales_k`,
`m_k = median_valid(u)`, `s_i = ||u_i - m||`,
`z_i = clip(robust_z(s_i), -Z, Z)`, `kappa = ||c|| / (||c|| + C0)`,
`w_i = clip(exp(kappa * gamma * z_i), W_MIN, W_MAX)`.

To satisfy both `w in [0.5, 2.0]` and `mean_valid(w) = 1`, the clipped kernel is
scaled by the unique `s` solving `mean_valid(clip(s*w, W_MIN, W_MAX)) = 1`
(200-step geometric bisection). The scale is deterministic and motif-independent.
Weights on invalid rows are 1.0 and unused.

Loss: per-row Huber mean, then `L = weight * sum_valid(w_i * row_i) / sum_valid(w_i)`.
Degenerate (`||c||_1 == 0` or `gamma == 0`): `row_weights=None` and the function
calls the frozen `graphcoord.graph_coordinate_loss` directly, bitwise.

Constants: `C0=1.0, gamma=0.5, Z=2.5, W_MIN=0.5, W_MAX=2.0`, rule id
`curvature_alignment.calk.v1`.

## Copy and wiring
Five trees copied from `stage2_RQ-VAE/graphcoord/TIGER_2018_graph<m>_rq`, only
`ARM_NAME`, `import calk`, `CALK_CALIBRATION`, the weight load in `main`, and the
graph-loss call site changed. Target path/identity, graph builders, `model/*.py`
and SID export are untouched; no new target NPZ exists.

## Diagnostics
| motif | kappa | w min / p50 / max | unique w | enhanced | damped |
|---|---:|---|---:|---:|---:|
| m3 | 0.5063 | 0.6715 / 0.8570 / 1.6138 | 6544 | 0.2979 | 0.7021 |
| ffl | 0.4935 | 0.6948 / 0.8637 / 1.6006 | 6212 | 0.2986 | 0.7014 |
| wedge | 0.5367 | 0.5655 / 0.8931 / 1.7467 | 9418 | 0.3628 | 0.6372 |
| m4 | 0.3780 | 0.7860 / 0.8821 / 1.4148 | 8070 | 0.3013 | 0.6987 |
| recip | 0.6005 | 0.6177 / 0.8294 / 1.6588 | 1776 | 0.4074 | 0.5926 |

All motifs are non-degenerate, finite, bounded, and mean one on valid rows.

## Verification
- tests: m3 51, ffl 46, wedge 46, m4 48, recip 45 passed.
- `calk.py` SHA-256 `fe235ab87297a783fb37732c574523de9a7d33b49a30cf0440f6487e18eaea77` in all five.
- degenerate path: bitwise equal to the frozen loss (tests).
- gradcheck passes with frozen calibration statistics; gradients in c and raw are non-zero.
- 1-step CPU and CUDA smokes: 10 weighted calls, 10 optimizer steps, graph loss > 0 on all five.
- DDP gloo `world_size=4` and single-card CUDA smoke: PASS all five.
- `model/*.py` 20/20 byte-identical (`model_zero_diff.json`).
- No Stage2/SID/Stage3/Stage4 or formal run.
