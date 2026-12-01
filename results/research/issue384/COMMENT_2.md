## Final four-card Stage3 — R@10 0.096480, R2 166

- Generation `Dec-01-2026_16-56-32`: 150 epochs, seed 42, four ranks, batch 1024/rank, global 4096.
- `test_R@10 = 0.09647989665751655`, `test_R@5 = 0.07839496205393186`, n=24,772; trace rank_mismatches 0.
- Stage2 `stage2_d1c2c87876c94a1aa1e3b2c64cc0a99b`: SID `5aa66cab…`, collision 0.041826, occupancy 249/256/256; both heads reload-verified.
- R2 **166** has the five required pieces.
- Comparison: GraphCoord 0.102939, two-level #382 0.101728, beh 0.103585, base 0.084491, hop2diff 0.079525. The diffusion-difference target did not improve over GraphCoord; implementation acceptance passes, and this is recorded as a negative result without tuning.
