## #325 — result: curvature ordering inside sibling negatives is a negative result

One arm (`stage2_3e1b74b3…`) from #324's sibS protocol: same frozen positives, same-L1/different-L2
sibling pool, same eligibility/quotas/coefficients; the extra negatives ordered by the conditional
curvature percentile instead of the cooc-first order (426/9,885 rows differ; control = sibS, verified
matched). Tests 2/2. SIDs healthy: sibK P 0.148837/C 0.048176 (l1 180) vs sibS P 0.148716/C 0.042733.

| metric | sibK (curvature) | sibS (control) |
|---|---|---|
| Top-1 | 0.238616 | **0.246165** |
| MRR | **0.376434** | **0.383420** |
| mean rank | 9.49 | 9.127 |

**sibK − sibS MRR = −0.006986** — the pre-registered lower-bound > 0 criterion **fails**; the
curvature ordering degrades the conditional-L2 probe vs the cooc-first order (C also drifts
0.0482 vs 0.0427). Consistent with #320's unstable curvature direction: the positive #324 result
comes from the sibling-negative *eligibility*, not from curvature. The paired-bootstrap block in the
eval reported a placeholder 0.0 (copy bug); the per-arm means are exact. New SID untested (no
Stage3). Evidence: `results/research/issue325/{EVAL_325.json,VERDICT.md,TABLE_325.json,tests/}`.
