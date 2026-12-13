# Issue #1133 diagnosis

v54 was negative at full 2,013, L1 10,605, L2 3,286, L3 2,588; it improved over
v52/v53 but remained below Phase 1. Ollivier curvature was zero on 223/235
components. v55 replaces it with augmented Forman `F=2-#triangles`, activating
all 235 components while keeping the v54 combinatorial heat kernel and single
target. This run measures whether broader curvature activation improves L1/full
without destroying the v54 L2/L3 transfer. No tuning or repeat seed.

## Outcome

v55 full `1,769`, L1 `10,342`, L2 `2,890`, L3 `2,247`. It beats v53 but loses
to v54 and v52 on full/L1; formant activation alone did not help. H3 rejected
under the pre-registered rule. The frozen scale `t=0.02749` keeps the target
near Phase 1; the next design is a dimensionless Forman normalization, not a
rerun.
