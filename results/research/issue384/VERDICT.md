# Issue #384 VERDICT

- Target `W=S^2-S` (16-d, seed 42) built and verified; final 32-d GraphCoord target retained.
- Stage2 `stage2_d1c2c87876c94a1aa1e3b2c64cc0a99b`: four-card, global batch 4096, collision 0.041826, occupancy 249/256/256, max 211/194/116; both heads reload-verified PASS.
- Stage3 `Dec-01-2026_16-56-32`: test_R@10 **0.09647989665751655**, R@5 0.07839496205393186, n=24,772; actual-beam trace rank_mismatches 0; R2 **166**.
- Acceptance: target recomputation PASS; real forward hard vector/public indices PASS; diff-target swap isolation PASS; both heads/encoder gradients PASS; zero-weight public path PASS; reload verification PASS.
- Conclusion: the signed one-step/two-step difference target did **not** improve over GraphCoord (0.102939) or the #382 two-level target (0.101728); it is above base (0.084491) and hop2diff (0.079525), below beh (0.103585). Recorded as a negative result; no post-hoc tuning.
