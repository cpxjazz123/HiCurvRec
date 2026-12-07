# Issue #861 VERDICT — calibration input audit: REFUTED, no v26 candidate

**No training; no candidate/model/tools/Stage3/assets edits.**

- Calibration fidelity is high: Spearman 0.956–0.981, log distortion ≤0.007, relative error 5–9%.
- Blocks are near-isotropic: variance 0.89–0.99 (wedge block 0 0.67; recip 0.70/0.47) and effective
  rank 7.7–8.0 of 8 (recip blocks 5.4–7.6); **no variance collapse**.
- The `block_scales` vs edge-q50 mismatch is **inert by construction**: the kernel normalises each
  block by the empirical q50, making `r=(b/sigma)^2` dimensionless. Substituting the calibration
  scales would change the kernel materially (Pearson 0.14–0.99) but is a retuned constant.
- Per-block z-scoring is an exact no-op (the coordinates are already per-dimension standardised).
- Low k-NN overlap with the motif adjacency is expected: the calibration target is graph distance
  (Spearman 0.956–0.981), and #849 showed target separability does not predict the Stage3 L1 loss.

**v23 remains unchanged; the input-side space is exhausted under the three constraints.**
