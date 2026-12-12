# Issue #1126 implementation

## Targets

`nestedgate.py` keeps the v51b component heat gate and adds:

- `nested_targets`: `Z1=G(GZ)`, `Z2=GZ`, `Z3=Z`; records P0 errors,
  Dirichlet energies, `G²` vs `exp(-2tL)` deltas.
- `NestedGraphTarget`: hash-bound three-target loader; validates arrays,
  masks, Phase 1 hashes, digest and recomputability.
- `build_target`: writes `raw1/coords1/mu1/sd1` ... `raw3/coords3/mu3/sd3`,
  `valid`, `beta_mask`, `item_ids`.

## Loss wiring

`train_rqvae.py` now:

- loads `NestedGraphTarget`;
- calls `prefix_quantized(model, tokens)` to build Q1/Q2 from hard tokens;
- calls `nested_graph_loss(head, Q1, Q2, Q3, target, ids)`;
- uses the shared `head`, no new parameters;
- keeps graph ramp 501-1000 and final weight 0.02;
- audit uses Q3 and the nested target's `Z3`/valid mask (no old single-target
  `GraphTarget` path).

`model/*.py` remains byte-identical to the frozen base.

## Regression

`test_nestedgate.py` checks components, P0, `G²=G(GZ)`, beta=0, zero gate,
ratio smoothness, target rank/masks, Q prefix sum, hierarchical masks/equal
weights, shared head and source/training boundaries.
