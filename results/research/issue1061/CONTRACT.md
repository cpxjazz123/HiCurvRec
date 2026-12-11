# Issue #1061 execution contract

## Scope

One formal v25 recip pilot only: `stage2_RQ-VAE/TIGER_2018_graphrecip_v25_l1preserve_active_rq`.
No other motif, Stage4, R2, replay, second seed, or repeated run.

## Frozen protocol

- Stage2: single card, micro-batch 1024, gradient accumulation 4, global 4096,
  1000 epochs, seed 42, KMeans random_state=42.
- Stage3: single card, per-rank 1024, infer batch 512, 150 epochs, seed 42,
  beam 20, same-run decode trace; no replay.
- Frozen evaluation set: 24,772 users; `test_R@10` plus L1/L2/L3/full hits.

## Decision rule (from the issue)

Positive iff full hits@10 > 2,136 and L1 clearly recovers (priority >= 11,604),
with L2|L1 and L3|L2 not significantly degraded. Otherwise negative; stop and
record the layer diagnosis.
