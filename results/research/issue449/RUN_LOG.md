# Issue #449 run log

- 2026-12-02: read issue; mode FROZEN (candidate-side).
- Reconstructed old target at `results/research/issue378/graph_coords.npz`
  (sha256 `a386926a...`, digest `3b77e7b0...`); confirmed it is the truncated target.
- Built/pruned target identity `37f1241c...` / `f033e08d...` with rule
  `curvature_gain.quartile_prune.v1`.
- Patched both candidate loaders/trainers and metrics scripts; old target fallback
  now raises, metrics binding checks hash/digest/rule.
- Added direct two-product distinction test: equal 1-hop row entries but unequal
  target rows (`test_two_products_with_equal_one_hop_are_distinct`).
- Tests: graphpos full 34 passed; graphprune full 29 passed.
- `results/research/curvature_gain/IDENTITY_INVALID.json` marks old SIDs/metrics
  invalid; old Stage2 metrics are not modified.
- Commits `9136b823` (fix), `bf20cfd5` (tests/evidence), `60396086` (withdrawn attribution).
