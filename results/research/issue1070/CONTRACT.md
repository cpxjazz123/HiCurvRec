# Issue #1070 contract - v30 stop-gradient L3 usage

## Frozen base

- v26 tree (L1/L2 path, Phase-1 target `49c1d01c...`); no post-hoc SID remap.
- `model/*.py` 4/4 unchanged.
- `strength=0` returns an exact zero tensor; the v26 objective is unchanged.

## Training-time regularizer

For the residual `z` entering the **third** quantizer:

- `z` is detached before the usage term; no gradient reaches encoder/L1/L2.
- `p = softmax(-||z - C3||^2 / 0.1)`, `u = mean_b p`.
- `L_usage = 0.1 * ( KL(uniform || u) + (max(u) - 1/256)^2 )`.
- Only `C3` (the L3 code embedding) receives this gradient.
- Sinkhorn, codebook sizes, SID export and target are untouched.

The strength `0.1` is a fixed pre-registered constant, not a per-motif value.
