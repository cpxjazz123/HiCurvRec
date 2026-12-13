# Issue #1143 implementation

## Tree

`stage2_RQ-VAE/TIGER_2018_graphrecip_v59b_pairswap_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Module

`pairswap.py` provides:

- `load_reciprocal_graph`: canonical forward graph -> `B⊙B^T`.
- `forman_edges`: `F`, degree-stratum residual `F_orth`, `Fhat`,
  `w=exp(-|Fhat|)`, `c=1-w`, degree-confound `rho`.
- `fit_centers`: KMeans on the **fit** encoder latents only.
- `early_split`: first-occurrence split, disjoint fit/eval.
- `derive_eta`, `cut_value`, `pair_swap`, `diagnose`, `first_seen_from_frame`.
- `pair_swap` is one lexicographic pass, strict decrease, each item at most
  once, no capacity or multi-sweep loop.

## Trainer wiring

`train_rqvae.apply_l1_pairswap` runs after `get_indices` and before
`_extend_collisions`:

1. build reciprocal graph and edge costs;
2. derive the first-occurrence split from `train_frame`;
3. fit independent KMeans centers on fit latents;
4. run the exact pair-swap on eval items with `gate=True`;
5. replace only column 0; record split/center/edge identity in
   `graphcoord_summary.json`.

The production gate falls back to Phase 1 when reassignment is outside
`[0.03,0.10]`. The offline pre-check applies the full gate.

## Model contract

`model/layers.py`, `model/model.py`, `model/__init__.py` are byte-identical to
the copy source; `model/utils.py` adds only `random_state = 42` and preserves
CRLF. `CODEBOOK_SIZE=(256,256,256)`.

## Tests

`tests/test_pairswap.py` covers exact small-graph curvature/cut cost, zero-flow,
`eta=0`, single-pass strictness, determinism, gate fallback, early-split
disjointness, independent fit-only centers, and model/trainer wiring. Full tree:
71 passed.
