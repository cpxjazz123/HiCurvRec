# Issue #648 contract - gate B

## Mechanism
`OverlapDampedCurvKernelRQ v2` on the m3 triangle-motif graph, unchanged from #647:
`K = K_hyp(D_full) * [1 + beta_+ (1-phi) g_two_scale(D_+)]`,
`phi = |N(u)∩N(v)| / |N(u)∪N(v)|`, self-loops cleared.

## Zero-curvature equivalence
`_build_arrays_baseline` mirrors `graphm3.build_arrays`; with `beta_minus=beta_plus=0` the kernel returns the triangle adjacency and the target arrays are identical to the frozen m3 builder.

## Predictions
- `phi=0` exactly equals the m3 two-scale kernel.
- `phi>0` strictly damps toward 1.
- Real kernel min/max/mean/weight mean do not exceed the m3 base kernel.
- Stage2 collision <0.40 and frozen Stage3 R@10 >= 2,468 (gate B).
