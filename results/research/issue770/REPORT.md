# Issue #770 report — graphrecip v9 amplitude fix (implementation only)

## Diagnosis
- Stable SVD vs standard SVD on the v8 reciprocal target: mean absolute coordinate difference **7.1e-10**, pair-distance correlation ≈1. The SVD canonicalisation is not the geometry difference for recip.
- v8 vs #729 target coordinates: mean absolute difference `0.04364`, pair-distance correlation `0.92698`.
- Kernel amplitude was compressed in v8: q75/max `1.2409/1.4539` vs #729 `1.4198/1.6386`; q95 `1.4246` vs `1.6366`.

## v9 mechanism
- Candidate from frozen baseline; `model/*.py` byte-identical.
- Same signed ordering as v8, but amplitude map `f=tanh(z)` instead of `z/(1+|z|)`.
- This restores the upper dynamic range (q75≈1.384, max 1.597) while keeping the signed edge ordering.

## Target
- `results/research/issue770/graphrecip_geokernel_v9_coords.npz`
- SHA-256 `2eb51c612918e1bae21278a6519b349915079e1947061ec1fbc8b6ef1be156fa`
- valid 2,052; kernel `0.626079–1.596720`, mean `1.070624`, enhanced `47.7921%` / damped `52.2079%`.

## Verification
- 43 tests passed; zero-curvature bit identity to `graphrecip.build_arrays`.
- Crossing-zero continuity `<1e-5`; mixed-sign both branches; target hash; stable-SVD perturbation; model byte identity.
- Four-rank DDP kernel-target smoke: `DDP_OK world=4 loss=1.63221920 coord=0.00974115`.

No Stage2, SID export/admission, Stage3, or Stage4 was run.
