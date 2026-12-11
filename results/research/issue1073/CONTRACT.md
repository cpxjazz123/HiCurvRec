# Issue #1073 contract - v32 full-SID trigram discriminability

## Frozen base

- v26 tree (L1/L2 path, Phase-1 target `49c1d01c...`); no post-hoc token remap.
- `model/*.py` 4/4 unchanged; SID export protocol unchanged.
- `strength=0` returns an exact zero tensor and leaves the v26 objective unchanged.

## Training-time regularizer

For a batch, let `(L1,L2)` be the detached hard prefix and `p_i(k)` the soft L3
assignment from the detached L3 residual `z_i` (temperature `0.03`). Group by
prefix; let `q_b(k)` be the mean soft L3 usage in prefix `b` (K=256):

- `collision_gap = mean_b( sum_k q_b(k)^2 ) - 1/K`
- `max_gap = mean_b( (max_k q_b(k) - 1/K)^2 )`
- `L_trigram = 0.1 * (collision_gap + max_gap)`

Only the L3 code embedding receives this gradient. The L1/L2 hard prefixes and
the L3 residual are detached; the encoder is never in the loss graph.
