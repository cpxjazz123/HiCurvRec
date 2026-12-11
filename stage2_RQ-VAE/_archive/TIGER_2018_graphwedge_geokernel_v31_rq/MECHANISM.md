# K_geo v31 — v28 unified kernel with a diagnosed (unchanged) target construction

Issue #918 phase 1. Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
`model/*.py` byte-identical; only `train_rqvae.py` rewired.

## Diagnosis (see results/research/issue918/TARGET_DIFF.md)

- The v28 target pipeline reproduces the #579 target to `3e-11` when fed #579's
  weights → no construction step deviates.
- v28 vs #579 target gap (`0.5719` sign-aligned, `0.5638` Procrustes) is fully
  attributable to #579's forbidden double kernel (`K_- * K_+`).
- #749's `0.281` (v4 vs #579) is stock-`svds` degenerate-subspace rotation for
  near-identical weights; canonicalising the subspace moves away from #579
  (`0.280 → 0.316`), so it is not an alignment fix.

## Mechanism

`score/caps/amplitude/kernel_value/weighted_adjacency` are byte-identical to
graphwedge v28: `1-r` non-negative magnitude weighting, median-neutral caps
`cp = 2.0 + 0.5*tanh(aniso)`, `cn = 2.0 + 1.5*nm`, `K = exp(clip(gain*amp,-50,50))`,
`K ≡ 1` for `sum|c|=0` or `gain=0`. Target construction: motif adjacency → kernel
weights → explicit zero-diagonal diffusion → rank-32 SVD → standardise (same as v28).

## Tests

- `tests/test_geokernel_v31_wedge.py`: formula, zero-curvature bitwise, positive/
  mixed, self-loop/symmetry, same-degree topology, unsorted CSR, gradcheck,
  zero-weight, active entry, model byte identity.
- `tests/test_v31_mutations.py`: 5 mechanism mutations, all detected.
- `scripts/ddp_smoke.py`: CPU gloo DDP with `world_size=4`.
- `scripts/cuda_smoke.py`: single-card CUDA forward/backward finite.
