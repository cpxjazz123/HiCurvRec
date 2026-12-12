# Issue #1116 report - v47 curvature spectral low-pass

## Implemented mechanism

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v47_curvspec_rq`, copied from
the frozen recip k64 baseline.  The reciprocal graph `A` and the fixed
`G = S + 0.5 S^2` operator are unchanged.

1. Exact Ollivier-Ricci edge curvatures on the fixed reciprocal graph.
2. `kappa_mean = mean |kappa_ij|`.
3. Fixed-operator SVD `G = U Sigma V^T`; singular-value low-pass
   `g_k = exp(-kappa_mean * sigma_k / sigma_max)`.
4. `raw_filtered = U diag(g) Sigma`, followed by the frozen rank-32/seed-42
   standardization.
5. Zero-curvature gate loads the Phase 1 target bitwise.

Target identity:

- path `results/research/issue1116/target/motif_recip_curvspec_coords.npz`
- SHA `8e2e68ec...`, digest `6e78269d...`
- valid `2,052`, upper edges `3,578`
- `mean|kappa| = 0.342877`
- `sigma_max = 1.395897`; filter range `0.709725–0.778448`
- gate `curvature_spectral_lowpass`

## Verification

- New v47 tests: 7 passed; full candidate suite: **70 passed**.
- Four-rank gloo: `DDP_OK world=4`.
- `model/*.py` **4/4 unchanged**; only trainer target wiring and `curvspec.py`
  differ.
- Original adjacency bytes unchanged in the mutation test.
- Zero-curvature gate equals Phase 1 for every array key.
- Codebooks `(256,256,256)`; target SHA/digest and `GraphTarget` load recorded.
- No Stage2/SID/Stage3/Stage4/R2, no replay, no second seed.

## Boundary

First-stage implementation + unit/DDP evidence only.  Downstream criterion is
`full > 2,136` positive, `full <= 2,136` negative; this issue does not train.
