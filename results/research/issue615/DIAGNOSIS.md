# Issue #615 diagnosis (E5, gamma = 1.00)

## Result
- `graphwedge` Stage2 collision `0.040415`; SID gate pass.
- Stage3 `2,520 / 24,772` hits (`R@10=0.101728`), above gate A `2,481`.
- vs E1 `#579` gamma=0 `2,610`: -90 hits.
- vs `#604` `2,611`: -91 hits.

## Hypothesis decision
**H_asym supported, H_sym rejected.** Using `D_full` in the spherical enhancement
kernel lowers R@10 by 90 versus the pure positive-subspace E1. The negative
distance mass (`94.86%` of the blended enhance distance) dilutes the local
cluster cohesion. The symmetric "both kernels on D_full" design is not supported.
First loss: L1 `11,737`, L2 `8,218`, L3 `1,457`, full SID `840`.

No graphm3 run: all-positive curvature makes gamma mathematically inactive.
