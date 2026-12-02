# Issue #525 diagnosis — the chart was applied to the wrong radius scale

## Evidence (from the #524 formal snapshot)
- `energy_ratio` divided the grid by `radius_h`; `apply_radial` did not. Latent radii are
  ~0.12 while the target radii are heavy-tailed (`radius_y ~38`, nominal block norm ~2.8).
- Endpoint: all four curvatures `[-0.4703,-0.4712,-0.4702,-0.4715]`, `audit_loss 0.020625`
  (about half the historical ~0.045), target radii before/after `0.1257->0.1225` for the
  latent but a crushed heavy tail for the target; Stage3 `L2|L1 = 0.3120` with `L3|L2`
  restored to 0.7324.
- The #524 energy unit test recomputed `energy_ratio` by hand and never measured the
  actual `forward_latent` output, so the scale mismatch escaped.

## Competing hypotheses
H1: with `r_*` applied consistently, the energy preservation becomes real, the latent no
longer inflates after epoch 501, the L2 boundaries survive, and CurvChart gains over
`graphm3` (prediction > 2,468).
H2: even with the scale fixed, latent-chart curvature still loses (prediction <= 2,468).
H3: the heavy-tailed target estimator alone caused the saturation (prediction: switching
to the median + midpoint grid without the radius fix restores the audit loss but not the
result).

## Six questions
1. Root cause: `apply_radial` omitted the fixed-point radius and the inverse placed gamma
   outside `psi`; the energy normaliser and the map disagreed.
2. Why now: the #524 audit measured actual radii and curvature saturation, matching the
   omitted division.
3. Mechanism: dimensionless `rho`, float64 single-rounding forward/inverse, median scale,
   midpoint quantiles, eval-mode calibration, measured energy audit.
4. Prediction: energy ratios on real data stay within 1±0.02 and L2|L1 recovers.
5. Refutation: measured energy drift, rank divergence, or L2|L1 unchanged.
6. Knowledge: separates the scale bug from the mechanism's intrinsic behaviour.
