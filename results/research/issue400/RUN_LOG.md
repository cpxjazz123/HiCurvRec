# Issue #400 - transition-weight neighbour mass

- `build_supports` now normalises the selected top-8 neighbours by their frozen edge weights:
  self 1/2, neighbours share 1/2 proportionally. Unequal 3:1 -> [0.5, 0.375, 0.125];
  equal weights -> [0.5, 0.25, 0.25]; total mass 1; item_id tie rule unchanged.
- Real frozen graph check: `assets/behavior_graph_2018/undirected.npz` data has unique values `[1.]`,
  so the weighted rule coincides with uniform mass on the real graph; rebuilt target has the same
  SHA-256 `b25b625b...` as before, now with `support_rule` recorded in metadata.
- Hand W1: unequal 3:1 star edge W1=0.25 (kappa=0.75); path edge W1=0.5.
- The old uniform target is preserved byte-for-byte as
  `results/research/issue397/curvature_targets_uniform_b25b.npz`; formal #397/R2 170 is retained.
- Tests: 7 builder tests (mass vector, equal degeneration, total mass, tie/order, truncation,
  symmetry/cap, hand W1).
