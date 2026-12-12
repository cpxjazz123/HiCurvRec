# Issue #1114 report - v46 node curvature adaptive diffusion time

## Implemented mechanism

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v46_curvtime_rq`, copied from
the frozen recip k64 baseline.  The reciprocal graph `A` is not changed:
no edge is added or removed and no original edge weight is multiplied.

1. Exact Ollivier-Ricci edge curvatures on the 7,156-edge reciprocal graph
   (3,578 upper-triangular edges; exact uniform-mass OT).
2. Node curvature `k_i = mean_j k_ij`; relative `r_i = k_i / mean|k|`.
3. Lazy row-stochastic operator
   `P_k = diag(alpha) P + diag(1-alpha)`, `alpha_i = exp(-|r_i|)`.
4. `A_k = sym(P_k)` with zero diagonal; `T_on = k64 diffusion(A_k)`.
5. Zero-curvature gate loads the frozen Phase 1 target bitwise.

Target identity:

- path `results/research/issue1114/target/motif_recip_curvtime_coords.npz`
- SHA `2870483b...`, digest `fbf4b6f1...`
- valid `2,052`, upper edges `3,578`
- mean absolute edge curvature `0.342877`
- alpha range `0.061518 – 1.0`
- gate `curvature_lazy_operator`

## Verification

- New v46 tests: 6 passed; full candidate suite: **70 passed**.
- Four-rank gloo: `DDP_OK world=4`.
- `model/*.py` **4/4 unchanged**; only trainer target wiring and the new
  `curvtime.py` differ.
- Original reciprocal graph bytes unchanged in the mutation test.
- `P_k` row sums 1; `A_k` symmetric, zero diagonal, positive; no NaN.
- Zero-curvature gate equals the Phase 1 target for every array key.
- Codebooks `(256,256,256)`; target SHA/digest recorded.
- No Stage2/SID/Stage3/Stage4/R2, no replay, no second seed.

## Boundary

First-stage implementation + unit/DDP evidence only.  Downstream criterion is
`full > 2,136` positive, `full <= 2,136` negative; this issue does not train.
