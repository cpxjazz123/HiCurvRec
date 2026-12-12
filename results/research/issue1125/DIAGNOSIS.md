# Issue #1125 pre-run diagnosis

## Target problem

v50 used a global nonzero heat target and fell to full 1,643 / L1 8,153.
#1123/#1124 replaced the uniform component mean with the actual symmetric zero
mode `P0`; v51b preserves `P0 Z` while filtering nonzero modes inside 12
curvature-bearing components. This run tests whether that target recovers L1/full.

## Hypotheses

- H1: v51b target is numerically correct and `P0`-preserving — supported by
  #1124 (`P0` error `2.44e-14`, `beta=0` bitwise).
- H2: v51b improves full/L1 over Phase 1 — to be tested here.
- H3: if negative, the active target still lacks a useful layer-specific signal —
  to be diagnosed from L1/L2/L3.

## Six admission questions

1. Problem: v50 L1/full regression; does the symmetric zero-mode component target
   recover it?
2. Evidence: v50 negative, v51b P0-preserving target with 223 beta=0 components.
3. Mechanism: P0-preserving component heat plus component-wise beta.
4. Difference: no uniform mean, no global top-64; beta=0 is Phase 1.
5. Metric: full/L1 and layer hits; main `full > 2,136`.
6. If negative: inspect layer-specific/zero-hit distribution; next hypothesis is
   a layer-specific target, not parameter tuning.

No tuning, no second seed, no Stage4/R2.
