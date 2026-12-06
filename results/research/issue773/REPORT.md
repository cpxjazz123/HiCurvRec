# Issue #773 report — directed graphffl K_geo implementation (no training)

## Implementation
- Candidate `TIGER_2018_graphffl_geokernel_rq`, from the frozen baseline; `model/*.py` byte-identical.
- Directed FFL motif `w = B(B²+BBᵀ+BᵀB)` is weighted directly; **no 0.5(A+Aᵀ) symmetrisation**. `(A'-A'ᵀ).nnz = 135,118`.
- Kernel: signed-curvature v9 map `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `K=exp(g·tanh z)`.
- Target: asymmetric diffusion `s=D_out^{-1/2}w`, `g=s+0.5s²`, rank-32 left-singular coordinates with stable SVD. Zero curvature uses frozen `graphffl.build_arrays` bit-for-bit.
- Calibration issue600: `c=[0.600009,0.375235,0.601755,0.294187]`, `g=0.198030`.

## Target
- `results/research/issue773/graphffl_geokernel_coords.npz`
- SHA-256 `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`
- valid 6,883; asymmetric edges 135,118; kernel `0.820345–1.195005`, mean `0.965694`, enhanced `41.0629%`, damped `58.9370%`.

## Verification
- 43 tests passed.
- Zero curvature bit-identical to `graphffl.build_arrays`; directed asymmetry retained; crossing-zero continuity `<1e-5`.
- Target hash/readout recomputability; stable-SVD perturbation; model byte identity.
- Four-rank DDP kernel-target smoke: `DDP_OK world=4 loss=1.64677131 coord=0.02429334`.

No Stage2, SID export/admission, Stage3, or Stage4 was run.
