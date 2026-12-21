# Round 152 diagnosis: residual attention constraint anchored at uniform

## Observation from round 151
G3 warm-started adaptive attention from the exact trained uniform projections with zero initial scorers, verified bitwise identical initial target coords, and froze projections. It improved over earlier random-init adaptive G (R@10 0.096359 -> 0.097974) but remained significantly below native dynamic G_uniform (0.101122, delta -0.3149pp, p=0.00998). G3 lowered continuous relation loss (0.55829 -> 0.55510) and improved validation paired top10 (+0.1617pp, p=0.00117), yet reduced SID L1 prefix sharing (fine 0.1648 vs 0.1820) and final T5 R@10.

## Competing hypotheses
- H1 (attention deviation amplitude): unconstrained per-item softmax attention moves fused targets away from the uniform geometry that produced strong SID/T5 transfer; limiting the attention deviation while preserving the exact uniform initialization should recover SID/T5 performance.
- H2 (supervision/quantization alignment): even residual-constrained attention cannot fix the global continuous correlation / SID misalignment; the continuous loss-based attention signal itself is the bottleneck.

## Round 152 intervention
Build `G4` as a one-variable extension of G3:
- identical G_uniform deterministic projection inheritance and equal attention initialization (verified against frozen G_uniform target);
- identical frozen projections and 500 epochs x 13 updates continuous full-pair JSD Pearson supervision;
- change only attention weights to the pre-existing residual form `w_i^(m) = 0.5 / |M_i| + 0.5 * softmax(s_i^(m))` (fixed alpha=0.5 from issue #1206 design, no tuning), initialized at exact uniform weights.
- Verify initial adaptive coordinates equal G_uniform (max_abs_diff 0 / exact), projections unchanged after training; compare structure, SID, Stage4 T5 R@10 and validation-paired metrics against frozen G_uniform and G3.

Prediction: if uncontrolled attention drift is the bottleneck, G4 should retain more coarse SID prefix sharing and improve over G3, potentially approaching or exceeding G_uniform. If G4 remains below uniform, the issue is the supervision/quantization alignment rather than attention deviation magnitude.
