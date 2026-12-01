# Issue #407 - restore GraphCoord 0.02 coordinate weight

- Baseline trainer `99f3bece...`; `GRAPH_WEIGHT_MAX` restored from 0.015 to 0.02, ramp unchanged.
- `ROLE_WEIGHT_MAX=0.005` retained; role head on q2 unchanged.
- Actual logged weights: epoch 500 `(0.0, 0.0)`, epoch 750 `(0.01, 0.0025)`,
  epoch 1000 `(0.02, 0.005)`.
- Rerun Stage2 `stage2_3b23eca7167c491bbd30e17c9679a414`, collision 0.036585.
- Stage3 `Dec-01-2026_23-42-03`: R@10 0.0991038269, R2 183, trace 0 mismatches.
- #406's 0.015 run is retained historically but is not the corrected-contract result.
