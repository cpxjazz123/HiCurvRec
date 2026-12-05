# Issue #648 diagnosis

## Gate A state
#647 v2 fixed the `#646` kernel defect: two-scale sphere, `(1-phi)` damping, self-loop-free Jaccard. Gate A passed at 2,578 hits.

## Gate B risk
Historical m3 migrations (#631/#634/#637) were copied from closed candidates and were not zero-curvature equivalent to the frozen m3 baseline. Our first m3 target used `zero_diag.build_arrays`, which subtracts the diffusion diagonal explicitly; the frozen `#488` target was built by `graphm3.build_arrays`, whose `setdiag(0)` leaves the SciPy 1.13.1 diagonal in place. The β=0 arrays therefore differed (`raw/coords/mu/sd/content_digest`).

## Fix
`riccikernel_m3._build_arrays_baseline` mirrors `graphm3.build_arrays` exactly. With β=0 the kernel returns the triangle adjacency unchanged and the rebuilt target arrays are bit-identical to `graphm3.build_arrays` for `raw/coords/mu/sd/valid/item_ids/content_digest`. The nonzero diagonal is the baseline's, not a new defect.

## Mechanism
Same v2 math as #647, transplanted unchanged:
`K_sph = 1 + beta_+ (1-phi) (0.5 exp(-D_+^2/(2 sigma_c^2)) + 0.5 exp(-D_+^2/(2 sigma_f^2)))`.
`phi` from the triangle adjacency with self-loops cleared.

## Evidence before training
- Tests: 54 passed.
- grad_check: encoder/readout gradients nonzero; curvdiff gradcheck passes.
- 4-rank DDP smoke passes.
- Real target: `kernel_sph_min 1.000058 <= m3 base 1.034806`, `kernel_weight_mean 1.048225 <= base 1.050064` (compare identity).
- β=0 end-to-end: all arrays equal to frozen m3 builder.
