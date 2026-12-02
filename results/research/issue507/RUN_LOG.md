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

## Stage2 formal run

- run `stage2_6fcbeae77a214310a0d11eb0692a3113`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `218/256/256`.
- SID sha256 `ab141d14822eae8853f71d0b24b4e23aaa0aac5fdeb2174da8a6c300ff7d3d5a`;
  exported collision `0.086475`.
- Curvature converged **negative**: c_levels `[-0.2186, -0.2088, -0.1946]`
  (sectional `[-0.8744, -0.8351, -0.7784]`), c_graph `-0.1486` (sectional
  `-0.5945`); s_iso_levels `[1.0141, 1.0019, 1.0012]`.
- Readout `s_iso_graph` metadata is `1.15e13` because the standardized #488
  target radii are heavy-tailed (mean 1.90, q99 31.4, max 53.7) and exceed the
  hyperbolic ball radius `(1-δ)/sqrt(|c|)≈2.6`; the Jacobi factor is therefore
  evaluated outside its valid domain for a few extreme rows. Reported as
  computed; the median s_iso is `1.028`. This is a residual modeling concern of
  the spec's uninterrupted Jacobi formula, not a code deviation.
- Audit: `audit_loss=0.004807`, `audit_swap_delta=-1.74e-06`, coverage
  `0.791373`.
- SID gate `allow=true` (collision `0.0865`, quant `0.0519`, rank `5.06`, no
  warnings).

## Stage3 and closure

- generation `Dec-03-2026_01-02-12`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07532698207653803`, `R@10=0.09357338931051187` (2,318 hits).
- paired: vs `base_rq` **+225 (+0.908 pp)**, vs `graphm3` **−150 (−0.606 pp)**,
  vs #505 +81, vs `graphwedge` −133, vs `graphm3w` −109, vs `graphm4` +12,
  vs `graphm34` −8, vs `graphffl` +14, vs `graphrecip` +186, vs R2 163 −232,
  vs R2 123 −248; first failures `11991/8587/1102/774`; conditional
  `L2|L1=0.3281`, `L3|L2=0.7372`; `l1_hard_er=10.653`.
- Curvature: c_levels `[-0.2186,-0.2088,-0.1946]`, c_graph `-0.1486`;
  s_iso_levels `[1.0156,1.0021,1.0013]`; readout s_iso metadata `1.15e13`
  (heavy-tail domain caveat; median 1.028).
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/214/` (52 files).
- Outcome: H45/H47 SUPPORTED, H46 REFUTED; see `VERDICT.md`.
