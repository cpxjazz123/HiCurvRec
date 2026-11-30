# Issue #336 — VERDICT

## Exact bindings (the #335 121/123 mixing resolved)

| R2 | stage2 run | SID sha16 | stage3 run | R@10 reproduced | expected |
|---|---|---|---|---|---|
| 123 | stage2_dcb688995daf439fa1d4dbf6e7784253 | a4aae887 | beh_rq/Nov-29-2026_19-23-18 | 0.103585 | 0.103585 |
| 121 | stage2_2ad97bf6f33e4fdc855d67efa98de7b5 | a75ce44b | beh_rq/Nov-29-2026_18-06-33 | 0.077184 | 0.077184 |
| 117 | stage2_64407d56c4ee4e8c9c79146e3bc62115 | ab949411 | brLH/Nov-30-2026_01-38-13 | 0.078274 | 0.078274 |

All three bind by the SID/checkpoint/trace hashes; the three scores reproduce exactly.

## The training graph (the frozen construction on the 2018 sequences)

9,922 items; the undirected edges; the closed triangles / the directed closed triangles / the open
forks / the chains from the sparse powers (the counts in `ANALYSIS_336.json`). The infra
`results/research/behavior_graph/` is the 2023 construction and is not mixed (the 2018-only rule).

## Same-L1 item relations (the 50k within-L1 pair sample)

| R2 | same-L1 pred cos | direct-edge share | same-L2 pair share | same-L2 cos | diff-L2 cos | L2 separation Δ |
|---|---|---|---|---|---|---|
| 123 (high recall) | **0.01023** | 0.0249 | **0.0157** | — | — | **0.0080** |
| 121 (low recall) | **0.01175** | 0.0271 | 0.0315 | — | — | 0.0273 |
| 117 (brLH) | 0.01028 | 0.0266 | 0.0172 | — | — | 0.0271 |

The high-recall SID's same-L1 predecessor cosine is the **lowest** (0.0102 vs 0.0118/0.0103): the
"L1 concentrates similar training contexts" hypothesis is **not supported**. Its L2 partition is
finer (the same-L2 pair share 0.0157 vs 0.0315 for 121) but its same-L2 vs diff-L2 context gap is
the **smallest** (0.008 vs 0.027) — the "L2 separates historically distinguishable items" hypothesis
is **not supported** in this metric either; the 117 check shows the opposite direction of the recall.

## Decode alignment (the both-true-L1 samples; the user-level paired bootstrap, 2,000)

| pair | both-L1 rows | L2 Δ [95 % CI] | full SID Δ [95 % CI] | hit Δ [95 % CI] | only-x / only-y hits |
|---|---|---|---|---|---|
| 123 vs 121 | 8,893 | +0.0197 [+0.0097, +0.0293] | +0.0515 [+0.0434, +0.0596] | +0.0495 [+0.0421, +0.0570] | 788 / 349 |
| 123 vs 117 | 8,003 | +0.0622 [+0.0516, +0.0725] | +0.0426 [+0.0336, +0.0511] | +0.0397 [+0.0322, +0.0479] | 687 / 369 |
| 121 vs 117 | 7,703 | +0.0424 [+0.0319, +0.0527] | −0.0127 [−0.0209, −0.0045] | −0.0109 [−0.0183, −0.0035] | 404 / 488 |

The 123 keeps the L2 and the full SID more often on the same both-L1 samples (all CIs > 0); the
121 vs 117 comparison shows the 117 better on the full SID despite the 121's higher L2 retention.

## Conclusion

* The relation-structure hypotheses (the L1 context concentration, the L2 context separation) are
  **not supported** by the frozen metrics; the direction does not reproduce across the 123 vs 121
  and the 123 vs 117 comparisons.
* The only consistent difference is in the decode-stage survival (the 123 > the others on the both-L1
  samples), which is a Stage3-training difference; the relation structure cannot be separated from
  the training, and the association is not causal evidence.
* No Stage2 diagnostic is recommended from these structural metrics. The 123's finer L2 partition
  is a descriptive difference, not a replicating predictor.

## Limits

The similarity uses the item-level predecessor distributions (the training transitions), the L1/L2
assignments of the three frozen SIDs; the both-L1 samples differ in size across the pairs; the
per-bucket matching/permutation controls are reported at the aggregate level (the pair sample is
uniform within L1); the three SIDs come from different Stage2 trainings.

Artifacts: `ANALYSIS_336.json`, `analysis_336.py`, `RUN_LOG.md`.
