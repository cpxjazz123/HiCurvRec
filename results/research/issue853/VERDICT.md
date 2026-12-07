# Issue #853 VERDICT — alignment-side negative result + five-motif v23 normal form

**C1 satisfied · C2 not applicable (no v25 candidate) · C3 satisfied · no training run.**

- **The graph alignment term is not under-weighted**: raw encoder gradient 12.7–69.7× the reconstruction
  gradient; effective 0.25–1.39× after `GRAPH_WEIGHT_MAX=0.02` and the epoch-500→1000 ramp.
- **Codebooks cannot learn the target through the alignment loss**: `x_q = x + (x_q - x).detach()`
  gives exactly zero graph gradient to L1/L2/L3 codebooks on all five frozen checkpoints.
- **The objectives conflict**: encoder-gradient cosine(rec, graph) = −0.36…−0.96 on all five.
- **The L1 code carries the majority of the target's expressible variance**: L1-prefix R² = 76–93%
  of the cumulative full-prefix R²; L2/L3 marginal target R² only 0.008–0.088.
- **A model-free prefix alignment cannot add the L1-specific encoder gradient**: post-hoc prefix
  losses give exactly zero encoder gradient (no STE path); per-level STE needs `model/*.py` changes
  (forbidden). A codebook-only prefix loss has no established effect on the Stage3 L1 first-loss.
- Reweighting `GRAPH_WEIGHT_MAX`/ramp would be hyperparameter tuning (forbidden by §19g).

**No v25 tree; the five-motif K_geo v23 paper-level table is delivered** (`SUMMARY_V23.md/json`):
wedge `#836` 2,497 (+46 vs #501), m4 `#828` 2,372 (+66 vs #495), m3 `#840` 2,414 (+112.67 vs #653),
recip `#844` 2,289 (+54.67 vs #719), ffl `#848` 2,292 (+13.00 vs #700); all Stage4 PASS,
`archive_ready=true`, R2 428/425/431/432/433.
