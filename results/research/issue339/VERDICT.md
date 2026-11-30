# Issue #339 — VERDICT

## Identity and reproduction (C1)

| arm | SID sha256 | Stage3 run | test_final R@10 | reproduced |
|---|---|---|---|---|
| dcb (R2 123) | a4aae887… | beh_rq/Nov-29-2026_19-23-18 | 0.1035847 | 0.103580 |
| base (R2 119) | c2421a21… | base_rq/Nov-29-2026_17-30-44 | 0.0844906 | 0.084491 |

The 24,772 test rows align by the global row (the test.parquet identity). The overall paired net:
**+473 hits, Δ +0.01909 [+0.01619, +0.02204]**. The #338 topology classes recomputed on the test
pairs: the closed_triangle 3,707 (15.0 %), the open_two_hop_chain 9,428, the none 9,406, the common
predecessor 1,159, the common successor 913, the open direct 159 — the valid/test distributions
differ (the #338 closed 4,274/17.3 % on the valid); the definitions are identical.

## The stepwise decode (C3)

The first-drop counts (the dcb / the base): the L1 12,117 / 13,845; the L2 8,353 / 7,484; the L3 995
/ 718; the full-SID in the final candidates 3,088 / 2,559. The dcb keeps the true L1 more often
(12,655 vs 10,927) but then drops more at L2; the conditional L2 on the both-L1 samples (7,767
rows): **0.4406 vs 0.3873 (+5.3 pp)**.

## The disjoint reconciliation (C3; the cell nets sum to the total: 473 = 473)

| signature \| sharing | rows | net hits | Δ hit [95 % CI] |
|---|---|---|---|
| closed_triangle \| only_dcb | **828** | **39** | **+0.0471 [+0.0193, +0.0749]** |
| closed_triangle \| both | 791 | 43 | +0.0544 |
| closed_triangle \| neither | 1,990 | 133 | +0.0668 |
| closed_triangle \| only_base | 98 | 5 | +0.0510 |
| open_two_hop_chain \| only_dcb | 560 | 35 | +0.0625 |
| open_two_hop_chain \| neither | 8,353 | 166 | +0.0199 |
| none \| only_dcb | 497 | 6 | +0.0121 (n.s.) |
| none \| neither | 8,423 | 11 | +0.0013 (n.s.) |

* The closed_triangle's total net hits = **220 of the 473 (47 %)** from 15 % of the rows — the
  disproportionate contribution, consistent with #338 (841/1,518 = 55 %).
* The **only_dcb (new sharing) cells** contribute about 80–90 of the net hits (the closed 39 + the
  two-hop 35 + the others), i.e. ~18 % — the new L1 sharing is a small part of the recall gap.
* The **closed|neither Δ +6.7 pp ≥ the closed|only_dcb Δ +4.7 pp**: the closed-triangle samples'
  hit advantage exists even without the new sharing — **the new sharing is neither necessary nor
  sufficient for the hit**.

## The matched comparison (C4)

The closed|only_dcb vs the two-hop|only_dcb (+0.0471 vs +0.0625) and the none|only_dcb (+0.0121):
the per-sample advantage is not specific to the closed structure once the sharing class is fixed;
the closed structure's contribution comes from its **sample mix** (the closed samples are more
often in the both/neither classes with the larger advantages) rather than a unique per-sample edge.

## Conclusion (C5)

* The net hits and the closed-triangle new sharing **co-occur** (the closed samples and the new
  sharing both sit preferentially among the dcb's hits), but the new sharing is **not the carrier**:
  the closed|neither class shows the same or larger hit advantage.
* The closed triangles' retention contributes to the recall gap **through the sample composition**
  (the closed samples are more often hit by the dcb for reasons beyond the L1 sharing), not through
  the new sharing causing the hits. The archived groups are not a single-factor control; no causal
  confirmation.

## Limits

The test/valid topology distributions differ; the cells with small samples (the closed|only_base 98)
have wide CIs; the matched comparison is stratified at the sharing-class level (the co-occurrence/
degree stratification is inherited from #338); the Stage3 differences include all the training-stage
differences between the archived groups.

Artifacts: `ANALYSIS_339.json`, `analysis_339.py`, `RUN_LOG.md`.
