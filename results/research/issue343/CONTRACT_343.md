# Issue #343 — mechanism contract

## The single intervention (frozen before the run)

The new tree is a copy of the #342 real-target candidate (`TIGER_2018_midpoint_rq`) with:

- `BEHAVIOR_WEIGHT_MAX = 0.15` (0.75 × 0.20) and `behavior_weight(epoch) ≡ 0.15` for every epoch
  (the original 0→0.20 ramp from epoch 500 removed: "从训练开始固定到结束");
- `ARM_NAME = TIGER_2018_midpt75_rq`; the midpoint target file
  `target_TIGER_2018_midpt75_rq.npy` is a byte-copy of the #342 real-target file (sha256 equal).

Everything else is byte-identical to #342: `midpoint.py`, the quadruples, the normalization scales,
the aux coefficient (1.0), the 10 % real-time gradient cap, the near-zero fallback, the model,
the init, the data, the 1000 epochs, the codebook, the Sinkhorn assignment cost.

## Pre-training assertions

1. `behavior_weight(epoch) == 0.15` for epochs 1..1000; `0.15 / 0.20 == 0.75` (the fixed-batch
   behavior contribution ratio).
2. The native loss, the sampling (the item batches + the transition pairs) and the auxiliary
   constants are byte-identical to #342 (a source diff check).
3. The auxiliary gradient cap and the fallback tested as in #342 (the tests re-run on the new tree).

## The comparator (frozen, reused)

The frozen beh_rq/dcb baseline: R2 123, SID `a4aae887…`, Stage2 run `stage2_dcb68899…`,
Stage3 `Nov-29-2026_19-23-18`, R@10 0.103585, with its predictions and decode trace. Its protocol
(2018, seed 42, 1000/150 epochs, beam 20) is checked against the candidate's before the comparison;
any difference is recorded. No baseline retraining.

## The metric

The user-paired test Recall@10 difference (candidate − baseline), the user-block bootstrap 95 % CI;
the pre-registered rule: the lower bound > 0. The stepwise reconciliation on the same rows. The
attribution to the behavior reduction vs the graph auxiliary is not separable (by design).
