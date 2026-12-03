# Issue #538 diagnosis — the #537 radial expansion is the only remaining loss

## Evidence
- `#537 GyroEncRQ` (2,376) is the second-best curvature arm and the best on the fine
  levels: L3 survivors 3,348 (+112 vs graphm3, +40 vs r2_163) and `L3|L2 = 0.7746`,
  the highest of any arm.
- Its damage is exactly at the output scale: `tau` frozen at epoch 500
  (0.252/0.254/0.279/0.235) while the encoder prefix grows the feature norm 2.5x by
  epoch 1000; `radius_mean` drifts to 2.26–2.53, `radius_max` 5.49, `angle_max`
  2.74 rad, and the hyperbolic branch amplifies radius superlinearly
  (`sinh(2.74)/2.74 = 2.82x`).
- Consequence: `quant_error` 0.0926 (+54%), collision 0.0713 → 0.0828,
  fourth-code failures 768 → 972 (+204). Those 204 rows are the entire deficit.

## Competing explanations
- **A. The curvature geometry is right but its output norm is not controlled.**
  Predicts an exact norm-preserving projection keeps the L2/L3 gains and returns the
  fourth-code failures and collision to the Euclidean level.
- **B. The three-code channel cannot convert curvature into a win.** Falsifiable null.
- **C. Per-sample normalisation destroys the relative block amplitudes.** Tested: the
  normaliser divides all four blocks by one scalar, so ratios are preserved; the
  energy projection is a single positive scalar per sample.

## Six pre-training questions
1. **Phenomenon:** #537 wins L2/L3 and loses only the fourth code and collision.
2. **Most likely cause:** A.
3. **Discriminating evidence:** `||z - b|| == ||u_euc||` for every curvature;
   `radius_rms == 1`, `part_norm <= 2`; collision back near 0.071 and fourth-code
   failures near 768 while the L2/L3 profile stays at #537 level.
4. **Causal path:** `h -> s_i -> h~ -> u_curv -> norm rescale -> z -> RQLayer -> q`.
5. **Falsifiable prediction:** > 2,468 hits if A holds; otherwise generation 14 closes.
6. **Forbidden:** sweeps, seeds, ablations, hand-set curvature signs. One run.

## Numeric safety
Per-sample RMS uses a 1e-12 floor; the norm ratio uses a tiny clamp; `c=0` and the cold
phase return `F.linear` bitwise; the curvature map cannot change the output norm.
