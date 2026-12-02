# Issue #527 diagnosis — #525 wins every prefix, then loses the fourth level

## Evidence (single frozen protocol)
#525: L1 12,555 (+54 vs graphm3), L2 4,728 (+331, L2|L1 0.3766), L3 3,408 (+172),
audit_loss 0.043760 (best), yet 4th-level collision loss 1,127 vs 768 and raw collision
0.0869. Measured latent energy ratio drifted to 2.4221 (frozen radius ~0.070 vs encoder
~0.11 at epoch 1000 under c≈+0.46), and L3 was still quantized inside the curved chart.

## Competing hypotheses
H1: freezing L3 in Euclidean space and re-calibrating the latent scale every 25 epochs
returns collisions to the Euclidean level and lifts recall above graphm3 (prediction
> 2,468).
H2: the prefix gains are real but the collision mechanism is dominated by code capacity,
so the fix still stays <= 2,468.
H3: only the energy drift matters; the L3-Euclidean change is neutral (prediction: the
ratio returns to ~1 but collision stays high).

## Six questions
1. Root cause: frozen-scale drift under positive curvature inflates the latent; L3 is
   quantized in the same compressed chart space.
2. Why now: #525 is fully audited and its layer/collision decomposition isolates exactly
   these two couplings.
3. Mechanism: leaf-Euclidean L3 pullback + periodic latent recalibration (525..975),
   target frozen, chart registration/alpha group unchanged.
4. Prediction: actual_energy_ratio_h ~1, collision <= ~0.075, recall > 2,468 (H1).
5. Refutation: ratio stays 1 but collision/recall unchanged (H3), or prefix gains vanish.
6. Knowledge: separates the energy-drift effect from the L3 geometry effect.
