# Issue #1062 contract — v26 L1 graph bias (Phase 1 target frozen)

## Root cause input

#1061: v25 full hits 2,028 vs Phase 1 2,136; L1 10,309 vs 11,604. v25 changed
99.70% of L1 prefixes vs Phase 1 (same as v24); local-edge preservation only
recovered 21.4% of v24's L1 deficit. The next implementation must remove the
target-builder substitution before testing any L1 signal.

## Fixed target

`results/research/issue956/graphrecip_k64_base_coords.npz`, digest
`49c1d01c69f3eae544dd35c2f3a0760d9333f1f855856be0674c94fb11ee7130`.
The v26 trainer uses `GraphTarget(MOTIF_TARGET)` unchanged; no target builder,
SVD, edge-weight target, or frozen-target rewrite is added.

## L1 signal

Let `W` be the canonical undirected 2018 training graph, `t_i` the frozen Phase 1
target coordinate, `e_c` the L1 codebook embedding, and `N(i)` the weighted
neighbours of item `i`.

1. **Two-scale weights** (same local budget as v25, but used only in the L1 cost):
   - local = mutual top-64 by graph weight; `W_ij = 1`;
   - long-range = `exp(gamma * tanh(cos(t_i,t_j)))`, bounded in
     `[exp(-gamma), exp(gamma)]`, positive, symmetric, zero diagonal;
   - invalid target rows use neutral weight 1.
2. **Neighbour context**:
   `n_i = sum_{j in N(i)} W_ij t_j / sum_{j in N(i)} W_ij`.
3. **Bias**:
   `b_{i,c} = -lambda * ||n_i - e_c||^2 / mean_c ||n_i - e_c||^2`,
   zero when `n_i` is undefined. Bounded to `[-lambda, 0]`.
4. **L1 cost**: `D'_{i,c} = ||z_i - e_c||^2 + b_{i,c}`; the base
   `VQLayer._indices` (argmin at L1) and the last-level Sinkhorn path are
   unchanged. The wrapper only overrides `_distances`.
5. **g=0**: `install(strength=0)` does not replace the layer; the base L1 path is
   bitwise. `lambda=0.1`, `k=64`, `gamma=0.23458945171891962` are constants.

## Falsifiable checks

- target npz digest equals the frozen Phase 1 identity;
- g=0 wrapper output equals base `VQLayer` output bitwise;
- weights positive/bounded/symmetric/zero-diagonal, local exactly 1, long-range
  active;
- bias changes the L1 cost, not the L2/L3 modules or Sinkhorn;
- 5 mutation checks killed;
- candidate tests all pass; `model/*.py` 4/4 byte-identical.

No Stage2/SID/Stage3/Stage4/R2 training is authorized by this issue.
