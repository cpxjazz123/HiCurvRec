# Issue #1075 contract - v33 L3-only curvature target residual

## Frozen inputs

- Phase-1 target `results/research/issue956/graphrecip_k64_base_coords.npz` (sha `e0bb9189...`).
- Existing cumulative graph-coordinate loss and L1/L2 path unchanged.
- `model/*.py` 4/4 unchanged; no post-hoc SID remap.

## Residual

For the frozen 2018 undirected graph, take node Forman-Ricci curvature
`kappa_i = mean_j(2 - deg_i - deg_j)`, standardised and clipped to [-3,3].
On valid Phase-1 rows define the symmetric 32x32 operator

`C = sym(X^T diag(kappa) X) / n`, diagonal forced to zero, then scaled so
`max|C| = 1`. The L3 residual is `R_i = gain * (C X_i)`; `gain=0` returns zero.
`C` is symmetric, zero-diagonal, rank 32, bounded; its eigen range is
`[-1.8235, 1.3478]`. **A nonzero symmetric zero-diagonal matrix cannot be
positive semidefinite**; the contract records this mathematical inconsistency
instead of faking a diagonal.

## Training target

The Phase-1 arrays remain the L1/L2/cumulative target. A separate L3 codebook
target loss uses `embed_code(L3 index)` against `R_i` on valid items only, with
fixed strength `0.01`; its gradient reaches only the L3 codebook.
