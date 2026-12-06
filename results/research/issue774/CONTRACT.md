# Issue #774 contract — locked directed graphffl K_geo, full run

## Frozen implementation (from issue #773, git `c61390c0de`)
- Candidate `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq`; source of copy
  `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; `model/*.py` byte-identical.
- Directed FFL motif `w = B(B² + BBᵀ + BᵀB)` is weighted directly, never symmetrised:
  `A'_{uv} = w_{uv} · K(u,v)`, `(A' − A'ᵀ).nnz = 135,118`.
- Kernel (signed-curvature v9, tanh amplitude):
  `z = Σ_k (c_k/Σ|c|)(1 − r_k²) + 0.5(1 − mean r²)`, `K = exp(g · tanh z)`.
- Target: asymmetric diffusion `s = D_out^{-1/2} w`, `g = s + 0.5 s²`, rank-32 left-singular
  coordinates with stable SVD; zero curvature delegates to frozen `graphffl.build_arrays`.
- Calibration: `c = [0.600009, 0.375235, 0.601755, 0.294187]`, `g = 0.198030`,
  `sigmas = [0.428743, 0.345889, 0.351897, 0.352390]`, `norm_weight = 0.5`.
- Frozen target: `results/research/issue773/graphffl_geokernel_coords.npz`,
  sha256 `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`,
  content digest `6ce3feee…`, valid 6,883, kernel `[0.820345, 1.195005]`, mean 0.965694,
  enhanced 41.0629% / damped 58.9370%.

## This issue changes
Nothing in the mechanism. Stage2 is the existing immutable run
`stage2_3e15705f89f74534b43ca5f4e30f0794` (source digest `7c0d7ee3…`, 4-rank, 1000 epochs,
seed 42). Stage3 uses the frozen trainer through `stage3_start`; Stage4 is the existing
read-only audit. No seed change, no parameter search, no ablation, no re-training of the
frozen baselines.

## Acceptance contract
C1–C6 exactly as frozen in `RUN_LOG.md`. Headline judgement: Stage3 hits on the complete
24,772-row test population must be **strictly greater than 2,279.00** (`#700` three-run mean
of graphffl). Comparisons against #683 (2,321), base_rq (2,093), R2 163 (2,550) and
R2 123 (2,566) are reported, not used to move the threshold.

## Failure semantics
Implementation/numeric failure → repair the implementation inside the authorized range and
re-run the affected stage. A correct implementation with hits ≤ 2,279 is a valid negative
result recorded in `VERDICT.md`; it does not authorize tuning, a second seed, or a re-run of
the same mechanism.
