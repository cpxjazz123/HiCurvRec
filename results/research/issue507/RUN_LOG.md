# Issue #507 run log

## Mode

`FROZEN`: repair of the four audited defects in #505. The candidate is a
file-for-file copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` with the
curvature modules re-implemented; the frozen #488 triangle target is reused.

## Fixes

1. `CurvRQLayer.init_codebook` keeps `prev` and subtracts the selected code once.
2. VQ loss detaches only tangent inputs / codebook entries, keeping `∂/∂c`.
3. Global pair ratio replaced by the per-sample Jacobi factor
   `s_iso²(R;c)=(1+(d−1)J⊥²)/d`.
4. Every norm is `safe_norm` (`sqrt((z·z).clamp_min(1e-24))`).

## Tests and smoke

- Full suite `58 passed` (`tests.txt`): zero-curvature equivalence (single
  level, residual stack, `init_codebook`, readout loss), Jacobi identities and
  1:1 local cancellation, isotropic local zero-drift (layer gradient
  `<1e-3`), radial→negative / tangential→positive curvature direction,
  coincident-point finite gradients, geodesic selection, cold-ramp and
  curvature-gradient tests, inherited graphm3 tests.
- Mutations: double subtraction, missing calibration and unsafe norm each fail
  (`MUTATIONS.md`).
- Two-step four-rank smoke: `DDP_OK world=4 loss=1.58283091 coord=0.01311740
  cold_grad=0 c=[-0.000499,-0.0005,-0.0005] cg=-0.000186 level_grad=1.38662
  graph_grad=0.0100289` (`ddp_smoke.txt`).
