# Issue #1141 implementation

## Tree

`stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq`, copied from the Euclidean
k64 base. `ARM_NAME` and the guard are updated; no Phase 1 evidence is written.

## Module

`l1curv.py` implements:

- `load_reciprocal_graph`: canonical forward graph -> `B⊙B^T`.
- `forman_edges`: `F=4-d_i-d_j+3T`, degree-stratum residual `F_orth`,
  normalization, signed clipped cut cost, and the degree-confound `rho`.
- `assert_degree_orthogonal`: fails if `|rho|>0.3`.
- `derive_eta`, `cut_value`, `assign_l1`, `diagnose`.
- `same_code_jaccard`, `occupancy`, `component_stats`.

## Trainer wiring

`train_rqvae.apply_l1_curvature` runs after `get_indices` and before
`_extend_collisions`:

1. build the reciprocal graph and edge costs;
2. obtain encoder latents and L1 centers;
3. refine only column 0 of `raw_tokens` with `gate=True`;
4. record `eta`, `rho`, cut reduction, reassigned fraction, fallback, Jaccard,
   occupancy and component statistics in `graphcoord_summary.json`.

Isolated items (`degree=0`) are inactive: they cannot move and do not dilute
the `eta` scale. L2/L3 columns are not touched.

## Determinism fix

`model/utils.py:kmeans()` now passes `random_state = 42`; the file keeps its
original CRLF line endings and differs from the copy source by exactly that
inserted line.

## Tests

`tests/test_l1curv.py` covers the exact small-graph curvature, zero flow,
`eta=0`, cut reduction, capacity, gates, determinism, Jaccard/occupancy, the
model contract, and a host Phase 1 SID bitwise check.
