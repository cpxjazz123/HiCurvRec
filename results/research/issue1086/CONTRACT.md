# Issue #1086 contract - m4 v1 implementation (no training)

## Inputs (frozen)

| input | value |
|---|---|
| Phase-1 m4 target | `results/research/issue495/motif_sq_coords.npz` |
| target sha256 | `adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007` |
| target digest | `b361d94050469a1a3c74860bda78302e36c0af842d488e0c1bdea3ff3e167616` |
| m4 calibration | `results/research/issue553/motif_m4_curvdiff_coords.npz` |
| calibration sha256 | `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd` |
| graph | `assets/behavior_graph_2018/undirected.npz` |
| graph sha256 | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |

## Mechanism

For item `i` and level-`j` code `c_j`:

```
T_on = SVD32_kernel(W' = W_m4 ⊙ K_geo)       # m4 issue553 calibration
ctx_i = Σ_{j∈N(i)} W'_ij T_on[j] / Σ_{j∈N(i)} W'_ij
bias_ij = -λ3 * ||ctx_i - c_j||² / mean_k ||ctx_i - c_k||²
L3 distance = base_distance + gate * bias
```

`λ3 = 0.1`, `gate ∈ {0,1}`, and `gate=0` when `g=0` or all curvatures are zero.
The L1 additive bias is the v26 two-scale prior at strength `0.1`:
mutual top-64 edges get weight 1, long-range edges get
`exp(0.2345894517 * tanh(cos(target_i,target_j)))`.

## Invariants

- `model/*.py` stays 4/4 identical to the source tree.
- No L3 residual loss, no token/usage/trigram regulariser, no post-hoc.
- No per-motif branch in the mechanism; m4 is the tree's frozen target.
- `g=0`/zero curvature: Phase-1 target, L1/L2/L3 bitwise; no wrappers installed.
- L1 wrapper only layer 0; L3 wrapper only layer 2; no context buffers in the
  exported state dict (L1 context stripped by the existing export patch,
  L3 buffers are non-persistent).
- No Stage2/SID/Stage3/Stage4/R2 in this issue.

## Falsifiable predictions (for the later pilot, not this issue)

- `g=0` target and SID path are Phase-1 bitwise.
- `g=0.1` kernel is strictly positive and changes only L3 context.
- If the pilot is negative, the recipe is not transferable; stop m4 and
  diagnose layers rather than implementing other motifs.
