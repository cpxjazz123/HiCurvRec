# Issue #539 diagnosis — the single-ended curvature mismatch suppresses the curvature

## Evidence
- `#538 GyroIsoEncRQ` (2,383) is the best arm after the Euclidean baseline and proved the
  energy projection: quant_error 0.0926 → 0.0598, collision 0.0828 → 0.0723, fourth-code
  972 → 853 (+119 rows recovered).
- But `#538`'s curvatures collapsed to `[-0.0368, -0.0159, -0.0232, +0.0147]`
  (`|c| <= 0.037`, angle_max 0.203 rad, 0.6% away from Euclidean).
- The only structural difference from `#517` (which did keep curvature and won L1/L2) is
  that `#517` bent the decoder end too. With a flat Euclidean decoder and a single curved
  encoder, `recon_loss` pushes the encoder curvature back to zero: the decoder cannot
  invert the per-channel Riemannian angles.

## Competing explanations
- **A. Dual-end curvature with two independent iso projections removes the mismatch,
  keeps |c| alive, and combines #517's L1/L2 gains with #537's L3 gain.** Predicts
  non-zero `c_enc` and `c_dec` after training, energy ratios 1 at both ends, and a
  quant_error near 0.060.
- **B. Curvature does not help once energy is fixed at one end; the dual end changes
  nothing.** Falsifiable null.
- **C. The two ends must share or oppose their curvature exactly.** Rejected in design:
  the two groups are independent, so the optimiser is free to choose.

## Six pre-training questions
1. **Phenomenon:** the only curvature arm with a persistent |c| > 0.1 (`#517`) is also
   the only one that bent both ends; #537/#538 bend the encoder only and curvature dies.
2. **Most likely cause:** A.
3. **Discriminating evidence:** after training, `mean |c_enc|` and `mean |c_dec|` stay
   clearly non-zero, both ends keep energy ratio 1, and collision/quant_error stay at
   #538 level.
4. **Causal path:** `h -> GyroIso(c_enc) -> z -> RQLayer -> q -> GyroIso(c_dec) -> x_hat`
   with `recon_loss` now able to invert the geometry.
5. **Falsifiable prediction:** > 2,468 hits if A holds; otherwise generation 15 closes.
6. **Forbidden:** sweeps, seeds, ablations, hard-coded curvature signs. One run.

## Numeric safety
Both ends use per-sample block RMS with a 1e-12 floor and exact norm rescaling; `c=0`
and cold start are the exact `F.linear` path at both ends; per-channel curvature remains
bounded by the same signed geodesic as #517/#537/#538.
