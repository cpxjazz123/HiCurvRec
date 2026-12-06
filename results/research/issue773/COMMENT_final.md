## #773 — directed graphffl K_geo implementation complete, no training

Directed FFL motif is weighted **without symmetrisation**: `A'_{uv}=w_{uv}K(u,v)`, with `(A'-A'ᵀ).nnz = 135,118`. Target uses asymmetric diffusion `s=D_out^{-1/2}w`, `g=s+0.5s²`, rank-32 left singular coordinates.

Kernel: signed-curvature v9 map `Σ(c_k/Σ|c|)(1−r_k²)+0.5(1−mean r²)` → `K=exp(g·tanh z)`. Zero curvature is bit-identical to `graphffl.build_arrays`.

- `model/*.py` zero diff.
- Target `e2db5b28…`; 6,883 valid; kernel `0.820345–1.195005`, mean `0.965694`, enhanced `41.0629%` / damped `58.9370%`.
- 43 tests passed; directed asymmetry, crossing-zero continuity `<1e-5`, target hash/readout, stable-SVD perturbation, model identity.
- 4-rank DDP kernel smoke: `DDP_OK world=4 loss=1.64677131 coord=0.02429334`.

No Stage2/SID/Stage3/Stage4 was run. Ready for re-audit.
