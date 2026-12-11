# Issue #1065 contract — v27 recip pilot

## Scope

One formal v27 recip pilot only: `stage2_RQ-VAE/TIGER_2018_graphrecip_v27_l3refine_rq`.
No other motif, Stage4/R2, replay, second seed, or repeated run.

## Frozen protocol

- Stage2: single card, micro 1024 + accumulation 4 = global 4096, 1000 epochs, seed 42.
- Stage3: single card, per-rank 1024, infer 512, 150 epochs, seed 42, beam 20,
  same-run decode trace, no replay.
- v26 L1 path and Phase 1 target (`49c1d01c...`) retained; v27 adds only a gated
  L3 cost bias (`lambda3=0.08`); base L3 Sinkhorn unchanged.
- Evaluation: 24,772 users; full hits@10, R@10, L1/L2/L3 and conditionals.

## Decision

Positive iff full hits > 2,136 and L3|L2 recovers significantly toward/above
0.7471, with L1/L2 not significantly degraded. Otherwise negative: stop,
diagnose layers, and create the next implementation issue citing the diagnosis.
