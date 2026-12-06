# Issue #773 contract — directed graphffl K_geo (implementation only)

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; candidate `TIGER_2018_graphffl_geokernel_rq`; `model/*.py` byte-identical.
- No Stage2/SID/Stage3/Stage4 is run by this issue.
- Directed FFL motif `w = B(B²+BBᵀ+BᵀB)` is weighted **without symmetrising**: `A'_{uv}=w_{uv}K(u,v)`; `(A'-A'ᵀ).nnz=135,118`.
- Kernel: signed-curvature v9 map `z=Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)`, `K=exp(g·tanh z)`.
- Target: asymmetric diffusion `s=D_out^{-1/2}w`, `g=s+0.5s²`, rank-32 left singular coordinates `UΣ` with stable SVD; no `0.5(A+Aᵀ)`.
- Zero curvature uses frozen `graphffl.build_arrays` bit-for-bit.
- Calibration issue600: `c=[0.600009,0.375235,0.601755,0.294187]`, `g=0.198030`.
- Target `e2db5b28…`; 6,883 valid; kernel `0.820345–1.195005`, mean `0.965694`, enhanced `41.0629%` / damped `58.9370%`.
