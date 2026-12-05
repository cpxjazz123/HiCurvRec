# Issue #650 diagnosis

#648 showed that on m3 all four block curvatures are positive and a global `beta_plus` cannot separate bridge edges from closed edges; Jaccard damping is too weak (mean 0.035) and the m3 run lost 167 hits. The new mechanism therefore gates the spherical gain by a per-edge enhanced Forman curvature `F=4-d_u-d_v+3t`: closed triangles (F>0) stay Euclidean, bridge-like edges (F<=0) keep the #647 two-scale gain. `c=0` still gives `beta=0` and `K=1`; an all-closed graph gives `K_sph=1` exactly.

## Real graph audit
- Forman on the frozen binary Wedge graph: Q10/Q50/Q90/mean = `-503/-109/-26/-184.255`; bridge share `0.9999827` (the Wedge graph is extremely tree-like, so almost every edge is gated on; only the few closed edges with `F>0` are strictly Euclidean).
- Spherical kernel: min `1.0`, max `1.2670807`, mean `1.1522387`; weight mean `0.6718894`, just below #579 `0.6718922`.

## Expected effect
The kernel is almost exactly #579 plus an exact Euclidean gate on the few `F>0` edges; Stage3 should stay near #579 (2,610) rather than collapse.

## Uncertainty
The bridge share is so high that the mechanism is a small perturbation on `graphwedge`. Gate A will tell whether the exact closed-edge gating changes anything measurable.
