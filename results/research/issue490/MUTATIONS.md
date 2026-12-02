# Issue #490 mutations

| mutation | expected detection | catching assertion |
|---|---|---|
| drop the mean-one normalisation | valid-mean gate drifts from 1 | `test_the_gate_is_normalised_clipped_and_monotone` |
| flip the sign of alpha | high-fragmentation items gain weight | `test_the_gate_is_normalised_clipped_and_monotone` (monotone order) |
| skip the clip | weights leave `[0.25, 2.0]` | `test_the_gate_is_normalised_clipped_and_monotone` |
| weight invalid rows instead of neutral 1.0 | invalid rows stop being 1.0 | `test_the_real_gate_is_hash_bound_and_normalised` / `gating_weights` |
| replace the weighted mean by a weighted sum | loss scale changes and unit weights no longer equal the baseline | `test_unit_weights_reduce_to_the_unweighted_huber` |
| use `sigmoid(+alpha*y)` (bridge up-weighting) | monotonicity flips | same monotone test |
| drop the gate from the audit path | reload audit differs from the training path | `test_checkpoint_reload_reproduces_the_gated_audit` |
