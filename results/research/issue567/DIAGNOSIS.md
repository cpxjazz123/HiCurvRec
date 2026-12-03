# Issue #567 diagnosis — MultiScaleCurvKernelRQ

## Observed failure chain

`#562 CurvQuantRQ` and `#564 GeoQuantRQ` both put the Möbius `exp -> mobius_add ->
log` residual inside the RQ-VAE quantizer.  Both were fault-free implementations
and both failed at the SID gate: #562 reached `0.960492` collision with one L1
code; #564 reached `0.853860` collision, `quant_error=458.55`,
`effective_rank=1.0000`, and a `151513.83` training loss.  In #564 the learned
curvature shortcut was removed, yet the internal residual/scales still formed a
positive-feedback avalanche.

## Competing explanations and chosen route

**H1 (SUPPORTED by #562/#564):** internal non-Euclidean residual recurrence is
unstable when coupled to `block_rms` scales, regardless of whether curvature is
learned or frozen.

**H2 (UNTESTED):** the loss of the #550 geometry is caused by feeding the raw
tangent-space `Y` into an Euclidean head; a geometry-aware diffusion kernel can
encode the same geometry into the Euclidean target without changing the model.

**H3 (UNTESTED):** collapse under #564 is caused by hard assignment/codebook
capacity rather than curvature ownership.

## Intervention

Keep the #501 RQ-VAE, `graphcoord.py`, and `graphwedge.py` byte-identical.  Only
replace the regression target by a geodesic-kernel diffusion target:

1. calibrate `c*` with `curvdiff.build_arrays` on the motif graph (no fixed
   curvature, scale-invariant Huber fit);
2. on the nonzero motif edges, compute `D_c*` and `sigma_coarse=Q50(D_c*), sigma_fine=Q25(D_c*)`;
3. reweight `W_motif` by
   `exp(-tau D_c*^2 / (2 sigma^2))`, `tau = max |c*|`;
4. build the rank-32 diffusion coordinates from the reweighted adjacency and
   bind them through `target_identity.json`.

The model never sees a curved residual.  At `c*=0`, `tau=0`, the kernel is
exactly one and the target rows are the #501 target.

## Falsifiable predictions

- **P1:** zero-curvature target rows equal #501 to `<1e-6` and the candidate
  trains stably.
- **P2:** the single Stage2 run exports a SID with three-level collision `<0.4`
  and the gate returns `allow=true`.
- **P3:** if the gate rejects, the external-kernel route is not sufficient and
  H3 remains the leading explanation; Stage3/4/R2 do not run.
- **P4:** conditional on P2, Stage3 `test_R@10 >= 2481` (at least +30 versus
  #501 graphwedge `2451`).

No retry, seed, ablation, or reference retraining is allowed.
