## Issue #539 closed — DualGyroIsoRQ: dual-end energy-preserving curvature AE

Frozen protocol, one formal run, 24,772 test rows.

**Mechanism**: encoder tail `128→32` and decoder head `32→128` are independent
`GyroIsoLinear` maps; each end uses per-sample 4-block RMS normalisation and exact
Euclidean-norm rescaling. RQLayer (incl. L3 Sinkhorn), the Euclidean MLP interiors, the
rigid linear head and full-code Huber are the #488 path.

**Stage2** `stage2_55321b1e67904a9db7752f2019ea794a`: collision 0.076295, audit_loss
0.044817, `l1_hard_er` 12.0283.
- `c_enc = [0.0132, -0.0147, -0.0365, -0.0315]` — still collapsed.
- `c_dec = [0.1102, -0.0998, -0.0559, 0.0091]` — the decoder group stayed alive.
- Both ends: radius RMS 1.0, energy ratio 1.0; decoder part norm max 1.578; export
  `differing_items=0`. Gate: collision 0.0763, quant_error 0.0598.

**Stage3** `Dec-03-2026_14-07-43`: R@10 **0.09345228483772** (2,315 hits), R@5
0.07573066. Paired: graphm3 −153, #538 −68, gyrocurv2 −3, r2_163 −235, r2_123 −251.

**Decomposition**: L1 11,828, L2 8,828, L3 1,056, 4th-code **745** (best of any arm,
below graphm3's 768); L2|L1 0.3180 (worst recent), L3|L2 0.7434. The dual end buys the
fourth code but pays L2; the encoder curvature still collapses, so the single-ended
mismatch is not the only suppressor.

**Conclusion**: H1/H2 refuted; H3/H4 supported. Generation 15 closed.

**Stage4** PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T031847Z.json`).
**R2** `r2:genrec/239/` (49 files, ledger 254). Evidence under `results/research/issue539/`.
