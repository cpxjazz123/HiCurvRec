# Issue #1137 implementation

## Tree

- `stage2_RQ-VAE/TIGER_2018_graphrecip_v57_formanstd_rq`
- Copied from the frozen Euclidean reciprocal base; `ARM_NAME` and target
  paths point at issue 1137.
- `formanstd.py` is the only mechanism module.

## Code

- `edge_curvatures`: `F = 4 - d_i - d_j + 3*T`; `s = mean|F|`; signed `Fhat`.
- `component_statistics`: signed component mean, `t_C` and `beta_C`.
- `component_heat`: symmetric eigendecomposition of `L_C`; clamps numerical
  negative eigenvalues to zero; permits underflowed weights.
- `compose_target`: per-component heat target and `P0` preservation.
- `build_target`: 235 components, Phase 1 valid mask, gate diagnostics,
  identity fields, and target arrays.

## Target

- Builder: `results/research/issue1137/build_target.py`
- Target: `results/research/issue1137/target/motif_recip_formanstd_coords.npz`
- Identity: `results/research/issue1137/TARGET_IDENTITY.json`
- Target SHA: `11131b3589df9ddcb6912ce894f3d66c406ed6837cbf7b5aece251e2f8789cab`
- Digest: `1a499b198ba3f89fda5fb3620be7a1ca6d9e64212c5ba41cc5e42ceb5a29e6a0`
- Build wall: `40.67 s`.

## Verification

- `pytest tests/test_formanstd.py`: **9 passed**.
- Full tree: **73 passed**.
- `model/*.py` 4/4 byte-identical.
- No training entry was called.
