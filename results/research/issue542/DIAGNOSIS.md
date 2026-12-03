# Issue #542 diagnosis — the composition axiom was never tested

## Evidence across fifteen verified generations
- The Euclidean sum `q1 + q2 + q3` is the one RQ-VAE axiom no arm has touched. Every
  generation bent either side of it (encoder/decoder/readout/target), and the four
  surviving rules are consistent: keep the Euclidean RQLayer, keep the prefix
  unsupervised, keep the readout linear, and stop bending single projections.
- `graphm3`'s L1/L2 already beat the full-graph reference; its deficit is the closed
  triangle clique's fine-level resolution (`L3|L2 0.7360` vs 0.7612) and collisions.
- `#539` accidentally produced evidence in this direction: its decoder curvature (which
  changes how level codes combine before reconstruction) yielded the first fourth-code
  result below the baseline (745 vs 768) and the best L1 (11,828), while the encoder
  curvature stayed dead.

## Hypothesis
The level codes are combined by a commutative, curvature-free sum, so the hierarchy
(L1 coarse → L2 → L3 fine) has no geometric ordering. Composing them on a product
manifold with an order-dependent Möbius gyro-addition — while keeping the quantizer,
decoder and readout Euclidean — should:
- for `c < 0`, shrink child residuals under a large parent (tree-like hierarchy);
- for `c > 0`, amplify the child's relative angle (finer clique resolution);
- for `c = 0`, be exactly the Euclidean sum.
It never touches the RQLayer or the prefix, so it cannot repeat the four failed routes.

## Competing explanations
- **A. Non-commutative composition adds usable geometry.** Predicts non-zero learned
  curvature, a non-zero non-commutative deviation, energy ratio 1, and better
  L3|L2/4th-code than graphm3.
- **B. The composition is downstream of the SID tokens and cannot change them.**
  Correct: tokens are assigned from the encoder residual path. The mechanism can only
  act through the decoder/head gradients during training; if that is too weak, no gain.
  This is the falsifiable null of the round.
- **C. The composition destroys the energy scale.** Removed by the exact norm projection.

## Six pre-training questions
1. **Phenomenon:** all fifteen arms compose codes by `q1+q2+q3`, so hierarchy order is
   invisible to the decoder/readout.
2. **Most likely cause:** A.
3. **Discriminating evidence:** learned `|c| > 0.05`, non-commutative deviation > 0,
   energy ratio 1, and a better fine-level profile than graphm3.
4. **Causal path:** `q_l -> exp_c -> ordered Möbius (+) -> log_c -> norm projection ->
   decoder/head`.
5. **Falsifiable prediction:** > 2,468 hits if A holds; otherwise generation 16 closes.
6. **Forbidden:** sweeps, seeds, ablations, hard-coded curvature signs. One run.

## Numeric safety
Spherical radial compression with β=0.45 bounds the worst three-step angle below π/2;
the Möbius denominator is clamped at 1e-4; the log map caps atanh below 1; the final
projection makes `||q_gyro|| == ||q_euc||` exactly.
