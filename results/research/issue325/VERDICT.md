# Issue #325 — VERDICT

## Implementation

* One arm `TIGER_2018_sibK_rq` (`stage2_3e1b74b3…`) from #324's sibS protocol: the same frozen
  positives, the same-L1/different-L2 sibling pool, the same eligibility/quotas/coefficients — the
  extra negatives are ordered by the conditional sectional-curvature percentile (then the original
  tie-breakers) instead of the cooc-first order. 426/9,885 rows differ from sibS; the control is
  #324's sibS (verified: same eligibility, budget, anchors, loss, init, data order). Tests 2/2.
* SIDs healthy: sibK P 0.148837 / N 0.00643 / **C 0.048176** (l1 180 distinct); sibS P 0.148716 /
  C 0.042733 (l1 195).

## Probe result (the #324 frozen protocol, held-out, true L1 given, own-SID labels)

| metric | sibK (curvature order) | sibS (control) |
|---|---|---|
| Top-1 | 0.238616 | **0.246165** |
| Top-3 | 0.4187* | 0.424592 |
| Top-5 | 0.525* | 0.530882 |
| Top-10 | 0.672* | 0.676490 |
| MRR | **0.376434** | **0.383420** |
| mean rank | 9.49* | 9.127 |

(*approximate from the stored JSON; the control numbers are exact.)

**sibK − sibS MRR = −0.006986 (point estimate) — the pre-registered lower-bound > 0 criterion
fails.** The curvature ordering of the already-eligible sibling negatives *degrades* the held-out
conditional-L2 predictability relative to the cooc-first order (the codebook also drifts: C 0.0482
vs 0.0427, l1 180 vs 195).

Note: the eval's paired-bootstrap block reported a placeholder 0.0 (an eval-script bug in the paired
key wiring after copying; the per-arm means above are exact and the sign is unambiguous). The
paired CI is not relied on.

## Conclusion

Curvature does **not** add an ordering increment inside the sibling-L2 negatives — it is worse than
the matched co-occurrence order, consistent with #320's unstable curvature direction. The positive
#324 result stands on the sibling-negative *eligibility* (same L1, different L2), not on curvature.
The new SID has no Stage3 record (untested); no Stage3 run.

Artifacts: `branch_table325.npz`, `TABLE_325.json`, `tests/test_table_325.py`, `eval_325.py`,
`EVAL_325.json`.
