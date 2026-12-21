# Round 153 diagnosis: G5 uniform-initialized joint co-adaptation

## Evidence from Round 152
- G4 residual alpha=0.5 uniform anchoring scored R@10 `0.095592`, below G3 `0.097974` and below G_uniform `0.101122`.
- G3/G4 improve target-level global continuous JSD correlation (Pearson `0.4159` vs uniform `0.4131`) and Stage5 validation target top-10 hits (`+0.1617 pp`, p=`0.00137`), but SID L1 hard ER and L3 collision worsen and T5 test R@10 drops.
- G3 froze projections inherited from G_uniform while training only attention scorers; G4 residual weighting did not reduce effective attention deviation (P4 mean `0.3626` vs G3 `0.3517`, uniform `0.3333`).

## Hypothesis for Round 153
The frozen projection mismatch is the bottleneck: when attention weights move away from uniform, frozen per-view projections cannot re-adapt their view geometry, so the fused coordinates fit continuous JSD better while fragmenting coarse SID sharing. Enabling projection co-adaptation from the exact uniform optimum (scorers zeroed) tests whether the uniform basin can be refined without losing coarse structure.

## One-variable change vs G3
- Keep views, projection dimensions, continuous full-pair JSD Pearson objective, AdamW lr=1e-3/wd=1e-4, 500 epochs, batch 2048, seed 42, clip 1.0, Euclidean-only, RQ-VAE/T5 configs, and dynamic vocabulary identical.
- Uniform replay phase 1 unchanged: bitwise reproduce G_uniform projections and verify exact initial coordinates.
- Phase 2: unfreeze projections together with attention scorers (`freeze_projections=False`), scorer weights zero-initialized; no residual alpha.

## Falsifiable prediction
If joint co-adaptation from uniform initialization resolves the frozen-projection mismatch, G5 should preserve coarse SID sharing better than G3 and improve test R@10 over G3 (0.097974), potentially approaching or exceeding G_uniform (0.101122). If G5 also loses to uniform, unfreezing projections or continuous relation fitting itself is misaligned with SID/T5.
