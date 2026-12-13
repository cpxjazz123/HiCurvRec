# Issue #1142 - v59 methodological corrections (M1 / M2 / m1)

This note is intentionally adversarial to the v59 result. It does not change
the recorded `UNSTABLE` verdict for the code that actually ran, but it changes
what that verdict may be used to claim.

## M1 - protocol fidelity

`results/research/issue1141/PREREGISTRATION.md` says:

> One deterministic pass over graph edges in lexicographic order. A swap of
> items in different L1 buckets is accepted only if it strictly decreases `J`;
> each item moves at most once. No random restarts, no tuning.

The implemented `stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq/l1curv.py`
does **not** do that:

- it uses single-item Gauss-Seidel ICM, not paired swaps;
- it runs up to `MAX_SWEEPS=20` sweeps (the diagnostic observed `sweeps=4`);
- it enforces a capacity of `172` (the largest Phase 1 L1 bucket) and never
  empties a non-empty bucket;
- the `eta` is derived from `mean_i min_k dist^2 / mean cut`, not from the
  paired-swap objective stated in the protocol.

Consequence: the `51.5107%` reassignment is not a clean test of the
pre-registered pair-swap mechanism. It includes unanchored ICM re-partitioning
under a large capacity. The correct label for the executed result is
`UNSTABLE (ICM; M1)`, not `the preregistered mechanism failed`.

Correction for any reopening: either implement the preregistered pair-swap
solver exactly, or amend the protocol **before** running and record the code
hash. Do not reinterpret this result as evidence for the other solver.

## M2 - proxy closure

`results/research/issue1141/l1curv_diagnostic.py` constructs the cost centers
from the Phase 1 L1 buckets themselves:

```python
active_buckets = np.unique(base_l1[active])
for bucket in active_buckets:
    idx = np.flatnonzero(base_l1 == bucket)
    centers[int(bucket)] = pca[idx].mean(axis=0)
```

This is circular for testing "does curvature explain the L1 partition?":
the center of a bucket is defined by the items already in that bucket in the
Phase 1 partition. An item is therefore always cheap to keep in its own bucket,
and the test can hide a curvature signal that would appear under an independent
codebook. It can also manufacture a false negative.

Consequence: v59 cannot support the strong claim "curvature has no information
for L1". It supports only "this proxy construction produced no separated
signal under the pre-registered gates".

Correction for any reopening: freeze an **independent** cost model/codebook
(e.g., encode early-split items, fit the codebook on the early split, evaluate
on disjoint items), or use fixed anchors not derived from the Phase 1 L1
partition. Record the split, the encoder/codebook hashes, and the evaluation
items before running.

## m1 - percentile wording

`active_fhat_q75=0.0` is not a normal top-quartile boundary. On the frozen
graph:

- 1,733/3,578 edges have `Fhat=0` (`48.43%`);
- 59.70% of active nodes have an incident-mean `Fhat` exactly `0`;
- the active distribution has `q25=-0.097103`, `q50=0`, `q75=0`,
  `q90=0.225495`.

Therefore `moved_top_quartile_fraction=0.696310` is a share above a threshold
of zero, effectively the nonnegative half, **not** the top 25%. It is
descriptive only. A corrected statistic must use a rank split among nonzero
values or report the zero share alongside the percentile.

## Summary

| code | defect | effect on v59 claim |
|---|---|---|
| M1 | pair-swap protocol vs ICM/capacity implementation | `UNSTABLE` is not a clean test of the preregistered solver |
| M2 | centers derived from Phase 1 L1 buckets | negative cannot exclude a proxy-induced false negative |
| m1 | `q75=0` because of zero mass | `69.63%` is not a top-quartile share |

No v59 number is changed; only its interpretation is narrowed.
