# Issue #591 contract — CompScaledRicciRQ

Mode `FROZEN`. Two candidates copy `stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_v3_rq` and
`stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_v3_rq`; only `ARM_NAME`, the kernel gate section, the
diffusion-target module import and the dedicated test are changed. The frozen quantizer, `tools/`, `assets/`,
the behaviour signal and the `#579` kernel gates stay untouched.

## Targeted root cause
1. Sparse higher-order motifs produce many tiny disconnected components whose Perron vectors put mass on
   `top-32` spectral coordinates (`#589` audit: `graphm3` token spectrum is hijacked by small fragments).
2. `#589` showed the dual-head branch cannot reach L3 codes under STE; this round removes the branch entirely
   and keeps the score path head-local.

## Causal path
`W = A + I` (zero diagonal, `g[b,c]=log(1-A[b,c])`) → component-volume scaling
`λ_c = (|C_c|/|C_max|)^(1/4)`, `G' = diag(λ) G diag(λ)` → rank-32 truncated SVD → z-score over
`degree>0 ∧ ‖raw‖>1e-10` → 32-d coordinates. Kernel gates from the same curvature distribution:
`β⁻ = 2c⁻`, `β⁺ = gain·c⁺`, `β_c = 2(c⁺-2c⁻)`, `τ = 1/(1+2c⁺)`;
`K = K_hyp(β⁻) · [τ+(1-τ)·exp_pair(β_c)] · [1+β⁺/2·exp_pair]`.

## Falsifiable predictions
- A (`graphwedge`): giant component share 99.91%, so `λ≈1`; A must stay within noise of `#579` (no
  regression beyond the `?门 A` band `+31`).
- B (`graphm3`): small-component Perron peaks are suppressed. If fragment hijacking was the binding defect,
  B improves over `#589` (`2,396`). If B stays at/below `#589`, component scaling is refuted as the cause and
  the residual gap is attributed to the training-time code assignment, not the target spectrum.
- Mechanism gain cannot be claimed if either branch fails; no seeds, repeats or ablations.
