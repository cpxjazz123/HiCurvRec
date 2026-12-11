# Issue #1063 contract — v26 recip pilot

## Scope

One formal v26 recip pilot only: `stage2_RQ-VAE/TIGER_2018_graphrecip_v26_l1assign_rq`.
No other motif, Stage4, R2, replay, second seed, or repeated run.

## Frozen protocol

- Stage2: single card, micro 1024 + accumulation 4 = global 4096, 1000 epochs, seed 42.
- Stage3: single card, per-rank 1024, infer 512, 150 epochs, seed 42, beam 20,
  same-run decode trace; no replay.
- Frozen target: `results/research/issue956/graphrecip_k64_base_coords.npz`,
  digest `49c1d01c...`; v26 only changes the L1 cost (local top-64 weights 1,
  long-range bounded `exp(gamma*tanh(cos))`, bias `-lambda*d2/mean`).
- Evaluation: 24,772 users; full hits@10, R@10, L1/L2/L3 hits and conditionals.

## Decision

Positive iff full hits > 2,136 and L1 recovers toward/above 11,604, with L2/L3
not significantly degraded. Otherwise negative: stop, diagnose layers, and
create the next implementation issue citing the diagnosis.
