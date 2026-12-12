# Issue #1118 report - v48 signed per-mode curvature spectral filter

## Implemented mechanism

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v48_modesigned_rq`, copied from
the frozen recip k64 baseline.  The reciprocal graph `A` and fixed
`G = S + 0.5 S^2` are unchanged.

1. Exact Ollivier-Ricci edge curvatures on the fixed reciprocal graph.
2. Per singular mode, weighted mean of edge curvatures:
   `w_k(i,j) = |U_ik U_jk|`,
   `kappa_k = sum w_k kappa_ij / sum w_k`.
3. Signed mode gain:
   `g_k = exp(-kappa_k / mean|kappa_ij|)`;
   `raw_filtered = U diag(g) Sigma`.
4. Rank 32 / seed 42 / Phase1 standardization.
5. All-zero curvature loads the Phase 1 target bitwise.

Target identity:

- path `results/research/issue1118/target/motif_recip_modesigned_coords.npz`
- SHA `43fceea0...`, digest `12d3d630...`
- valid `2,052`, upper edges `3,578`
- `mean|kappa| = 0.342877`
- signed modes: `57` negative, `7` positive (of 64)
- gain range `0.232644–4.627508`
- gate `signed_per_mode_spectral_filter`

## Verification

- New v48 tests: 6 passed; full candidate suite: **70 passed**.
- Four-rank gloo: `DDP_OK world=4`.
- `model/*.py` **4/4 unchanged**; only trainer target wiring and `modesigned.py`
  differ.
- Original adjacency bytes unchanged in the mutation test.
- Zero-curvature gate equals Phase 1 for every array key.
- Codebooks `(256,256,256)`; target SHA/digest and `GraphTarget` load recorded.
- No Stage2/SID/Stage3/Stage4/R2, no replay, no second seed.

## Boundary

First-stage implementation + unit/DDP evidence only.  Downstream criterion is
`full > 2,136` positive, `full <= 2,136` negative; this issue does not train.
