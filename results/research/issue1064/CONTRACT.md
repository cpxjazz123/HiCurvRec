# Issue #1064 contract — v27 gated L3 refinement

## Scope

One implementation only: `stage2_RQ-VAE/TIGER_2018_graphrecip_v27_l3refine_rq`.
No Stage2/SID/Stage3/Stage4/R2 training; only recip pilot source/tests.

## Frozen v26 base

- Copy of the v26 recip tree; `v26_l1assign.py` L1 signal retained unchanged.
- Phase 1 target remains `results/research/issue956/graphrecip_k64_base_coords.npz`
  with digest `49c1d01c...`.
- L1 and L2 modules are not replaced by v27.

## L3 signal

1. Use the v26 canonical graph weights and Phase 1 target context `n_i`.
2. Gate: `g_i = clip((||n_i|| - median(||n||)) / (scale*median), 0, 1)`;
   items with ordinary context get zero bias.
3. L3 bias: `b_i,c = -lambda3 * g_i * ||n_i - e_c||^2 / mean_c(...)`,
   `lambda3 = 0.08`.
4. Add the bias only to the last-level `VQLayer._distances`; the base Sinkhorn
   `_indices` remains unchanged.
5. `strength=0` does not replace the L3 layer; v26 L3 path is bitwise.

## Falsifiable checks

- target digest unchanged; L1/L2 layer objects unchanged;
- gate in [0,1] with at least one positive entry;
- g=0 L3 wrapper equals base `VQLayer` bitwise;
- g>0 changes L3 cost, L1 cost and layers unchanged;
- 5 mutation checks killed; 86 candidate tests pass; model 4/4;
- no training or public runtime change.
