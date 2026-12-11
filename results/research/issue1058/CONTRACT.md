# Issue #1058 contract — v24 pilot-first pure-manifold edge-weight curvature

## Scope

Pilot-first (2026-12-11): only the first pilot motif is implemented now, using
the existing order default: **recip**. The other four motifs are not
implemented and no further active trees are created.

Source boundary: the pilot tree is copied file-by-file from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`. No
`_archive`, `graphcoord`, `graphcoord_curvature`, or `curvature_5motif` file is
used as a copy source.

## Mechanism

For the frozen Phase 1 target chart, define a per-node pure-manifold scalar

```text
x_i   = frozen.coords[i]
r_i   = ||x_i|| / sqrt(dim)
c_i   = r_i^2 - median_valid(r^2)
g     = 1 / (1 + std_valid(c))
```

For an undirected diffusion edge `(i, j)` with original weight `w_ij`:

```text
K(c_i, c_j, g) = exp(g * tanh(c_i * c_j))
w'_ij = w_ij * K(c_i, c_j, g)
```

The adjacency is symmetrised, diagonal entries are zeroed, and all resulting
weights must remain positive and finite. No graph curvature, degree, triangle
closure, Jaccard, SID, or behavior frequency enters `c` or `g`; there is no
per-motif branch or lookup.

## Degeneration

`c = 0` for all nodes, or `g = 0`, returns the frozen Phase 1 target arrays and
digest without running the edge builder. The zero path is bitwise, not an
`epsilon` approximation.

## Outputs

- `target_identity.json` records the branch, `gain`, `kernel_active`,
  `kernel_weight_all_one=false`, edge-weight fingerprint, curvature statistics,
  and a target digest different from the frozen Phase 1 digest.
- The trainer stores the edge identity in `graphcoord_summary.json`; model and
  frozen targets are untouched.

## Budget

Forbidden: formal Stage2, SID export/admission, Stage3, Stage4, and formal
2x520 graph-regime probes. No additional motif is implemented until the pilot
passes whitebox audit and the next-segment gate.
