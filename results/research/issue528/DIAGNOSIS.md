# Issue #528 diagnosis — the untouched Euclidean backbone is the only unspent variable

## Phenomenon (seven verified generations, same 24,772 rows)
Every curvature variant that changed the RQ-VAE backbone lost final hits versus
`graphm3` (2,468), while often *winning* at some prefix level:

| generation | backbone change | best layer gain | where it lost | hits |
|---|---|---|---:|---:|
| #507 curv2 | VQ selection distance | — | L1 occupancy, collision | 2,318 |
| #509 prodcurv | removed point-wise regression (pairwise distances) | L1 +409 | L2\|L1 0.3517 → 0.2666 | 2,101 |
| #511 mobiusprod | residual quantizer operator | — | exp0/log0 cancel | 2,315 |
| #517 gyrocurv2 | decoder first layer | L1 +59, L2 +175, L3 +1 | collision slot −89 | 2,380 |
| #523 hiercurv2 | decoder first layer | L1 +871 | L3\|L2 0.7360 → 0.6861 | 2,316 |
| #525 curvchart2 | RQ entry + exit | L1 +54, L2 +331, L3 +172 | collision slot 1,127 (2.42× drift) | 2,281 |
| #527 isocurv | RQ entry L1/L2 + 25-epoch recalibration | collision slot 1,127 → 798 | L1 −832 (11,669) | 2,224 |

## Competing explanations
- **A. The curvature mathematics is wrong.** REFUTED by #525/#527: inverse error
  < 1e-5, energy ratio verified, rank diffs 0.0, Stage4 PASS — and both still lose.
- **B. Any direct change to the Euclidean RQ-VAE backbone destroys codebook
  stability** (VQ distance, residual operator, decoder first layer, RQ entry scale).
  SUPPORTED by every row above: each loss is localised to the level whose mechanics
  were touched, not to the curvature target.
- **C. Readout-only curvature can inject geometry without touching the backbone.**
  UNTESTED; this is the issue's claim. It survives only if the geometry is applied
  to the readout (head) and flows back through the existing STE paths.
- **D. Moving the readout scale (energy) is unnecessary if the geometry is
  diameter-normalised and collapses to Euclidean at c=0.** UNTESTED; #527 showed
  that moving the *latent* scale costs L1, not that readout geometry does.
- **E. Curvature at the readout is neutral** (optimiser drives c→0 or the gain is
  noise); then the verified run equals graphm3. This is the honest null.

## Six pre-training questions
1. **What is the phenomenon?** Six verified curvature variants each lose final hits,
   and every loss co-locates with a backbone edit.
2. **Which candidate explains all rows?** B. It predicts: no backbone edit →
   no prefix/collision regression.
3. **What would falsify B?** A run with a byte-identical Euclidean encoder/decoder/
   RQ path that beats graphm3. That is exactly this issue.
4. **What is the mechanism's causal path?** `head(q)` and `head(q1+q2)` distances to
   the frozen motif target become Riemannian, with diameter-normalised curvature;
   gradients reach `encoder`/`vq_layers` only through the pre-existing STE paths.
5. **What is the falsifiable prediction?** If curvature helps where the backbone is
   clean, L1/L2/L3 readout survival and/or the collision slot improve over graphm3;
   if the verified run is ≤2,468, readout-only geometry is insufficient and the
   line closes.
6. **What is forbidden?** Parameter sweeps, multiple seeds, ablations, repeated
   runs. One frozen protocol, one formal run.

## Numeric hazards this design must kill
- `sinh`/`arcsin` overflow at large radius (the #527 NaN at epoch 522): the
  hyperbolic branch uses the all-negative-exponent identity, the sphere branch uses
  the 4th-order soft clamp with `s r < 1.35 < π/2`.
- `0/0` and U-shaped bias near `c=0`: a dedicated |c| ≤ 1e-6 branch with the exact
  first-order `−c w²/3` term.
- Cheating by shrinking the sphere: the reference-diameter ratio `D(0)/D(c)`.
