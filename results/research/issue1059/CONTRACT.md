# Issue #1059 execution contract

## Scope

This issue executes the already-implemented v24 pure-manifold edge-weight
pilot; it does not implement a new mechanism and does not modify the candidate.

- candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq`
- locked mechanism commit: `25943592f`
- frozen Phase 1 target: `results/research/issue956/graphrecip_k64_base_coords.npz`
- target sha256: `e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23`

## Mechanism under test

The v24 scalar and edge transform are frozen in the candidate:

```text
r_i = ||x_i|| / sqrt(dim)
c_i = r_i^2 - median_valid(r^2)
g   = 1 / (1 + std_valid(c))
K_ij = exp(g * tanh(c_i * c_j))
w'_ij = w_ij * K_ij
```

The ON identity from `target_identity.json` is:

```text
gain = 0.23458945171891962
kernel_active = true
kernel_weight_all_one = false
edge_weight_fingerprint = 406585373ee66b3155582e40
target_digest = 7ec0952a441dea40a48e7bd26da4c0a2bd408641ad9e6c8b45abf1c9eeb1ee07
```

`c=0`/`g=0` returns the frozen target bitwise; this is covered by the #1058
tests and is not reimplemented here.

## Execution protocol

- Stage2: one card, `world_size=1`, micro-batch 1024, gradient accumulation 4,
  global batch 4096, 1000 epochs, seed 42, KMeans random_state 42.
- Before formal Stage2: two 10-epoch deterministic probes and two 520-epoch
  graph-regime probes, compared on ordered losses/SID/checkpoint hashes.
- Stage3: one card, per-rank 1024, 150 epochs, seed 42, beam 20; decode trace is
  produced by the same final test run, never replayed.
- Comparison: Phase 1 recip hits@10 = 2,136.
- Positive: hits > 2,136 and complete L1/L2/L3 analysis.
- Negative: stop, diagnose L1/L2/L3, do not implement later motifs.

## Forbidden

No Stage4, R2, multi-seed run, repeat run, replay, other motif tree, or change to
`model/*.py`, frozen targets, public runtime, or the Stage3 entry.
