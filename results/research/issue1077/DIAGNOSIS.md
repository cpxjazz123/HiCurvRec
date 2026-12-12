# Issue #1077 diagnosis and repair

The white-box audit of #1075/#1076 found six blocking defects.  Each is
addressed below; nothing is re-labelled or hidden.

| id | defect in v33 (#1075) | repair in v33fix |
|---|---|---|
| F1 | `forman_node_curvature` used graph degrees | deleted; `K_geo` uses only the issue729 calibrated manifold curvatures and block distances |
| F2 | signed 32x32 matrix was not PSD while the contract said positive | no matrix is claimed; the ON object is a positive edge kernel `K_geo` and a residual vector `r` |
| F3 | v26 L1 bias was still installed | new tree copied from the Euclidean k64 baseline; no `V26` import/path; L3-only loss is the only added term |
| F4 | no `W' = W o K_geo` and no weighted diffusion | `edge_kernel` builds `W'`; `T_on` is the diffusion target of `W'` |
| F5 | bitwise flag was hard-coded | `l1_l2_bitwise_phase1` is computed with `np.array_equal` against the committed NPZ; digest uses real arrays |
| F6 | copied from v26 | copied from `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`; source hashes recorded |

## Root cause

The v33 target mixed two incompatible objects: a signed target-space matrix
claimed to be positive, and a graph-only curvature that had no manifold
content.  The repair separates the positive object (edge kernel) from the
derived training signal (L3 residual), and makes the frozen Phase-1 path the
actual OFF implementation instead of an assertion.

## Numeric result (no training)

- Edge count 7,156; `K_geo` range `[0.9048374, 1.1050937]`, mean `1.0071958`; all entries positive.
- `g=0`: residual exactly zero; `on_coords == phase1 coords` bitwise; kernel all one.
- ON: L1/L2 bitwise true; residual peak before scale `29.9951`, fixed scale `0.0333388`, norm after scale `10.4925`.
- Curvatures: `[-0.9943333, -0.9941499, 0.4974428, 0.1854707]`.

The prior #1076 Stage3 number (full 2,021) was produced by the defective
Forman code.  It is not evidence for this repaired mechanism.
