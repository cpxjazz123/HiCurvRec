# Issue #1144 implementation

## Tree

`stage2_RQ-VAE/TIGER_2018_graphrecip_v59c_alignswap_rq`, copied from the v59b
tree. Only the mechanism module, trainer wiring, tests and arm identity changed.

## D1/D2/D3 changes

- `forman_edges` now emits the signed dimensionless cost
  `c=exp(clip(z,-3,3))`, not `1-exp(-|Fhat|)`; `assert_degree_orthogonal`
  enforces `|rho|<=0.3`.
- `align_centers` matches independent KMeans centers to Phase 1 L1 codebook
  centers by Hungarian assignment on the 256x256 center-distance matrix.
- `derive_eta` uses the median nonzero `delta_dist` / median nonzero
  `delta_cut` from crossing eval edges, not the fit nearest-distance scale.
- `replace_l1` changes only column 0; a unit test asserts columns 1.. are
  bitwise unchanged.
- `pair_swap` remains one pass, strict decrease, each item at most once, no
  capacity/ICM.

## Trainer wiring

`apply_l1_pairswap` fits independent centers on the first-occurrence fit split,
aligns them to the model's L1 codebook, derives eta on eval crossing edges,
asserts degree orthogonality, runs the pair swap with `gate=True`, and records
the permutation, center hashes, eta samples and split hash in the summary.

## Tests

`tests/test_pairswap.py`: 11 passed, including exact signed cost, zero flow,
single-pass strictness, gate fallback, early split, fit-only centers, Hungarian
recovery, marginal eta, L2/L3 bitwise preservation, model contract, and host
degree gate. Full tree: 75 passed.
