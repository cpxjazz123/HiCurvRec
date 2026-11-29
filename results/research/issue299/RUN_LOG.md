# Issue #299 — RUN_LOG

## Freeze (2026-11-29)

* issue: #299 `Stage2: select extra positive pairs using directed triangle closure`
* body: `results/research/issue299/ISSUE_BODY.md`, sha `935b76050dfa1701…` (2,479 chars)
* INFRA_MODE = `FROZEN`; the current framework; the 2018 dataset; Stage2 only; Stage3 forbidden.

## Stage 1 gate (frozen before running)

Per anchor (unique early-window anchors): candidates = the early-graph neighbours not in the
observed pair; the matching strata = the co-occurrence count of the pair in the early stream
(bucketed at the exact count, capped), the endpoint degree buckets and the common-neighbour bucket;
both selection groups use the same anchors, the same K = 4 budget and the same legal pool. The
co-occurrence group selects the top-K by the co-occurrence count; the topology group prefers a
closed triangle inside the matched stratum and otherwise applies the same rule. The per-anchor
metric: the precision of the selected pairs = the share that reappear in the anchor's late
transitions. The gate: the **paired** per-anchor precision difference (topology − co-occurrence),
mean with the bootstrap 95 % CI lower bound > 0, and coverage (anchors with at least one triangle in
the matched pool) >= 30 %. The late window is independent of #298's aggregate statistic.

## Stage 2 (only if the gate passes)

The additional branch (independent sampler stream and softmax denominator; the native path
untouched) with the co-occurrence-selected positives versus the triangle-preferred positives; fixed
anchors, budget, negatives, loss form, coefficient, init and data order. Acceptance: the triangle
group's P vs the co-occurrence group with the paired CI lower bound > 0; N/C not risen; also
reported vs the native baseline. The #277 evaluator, the 2018 population, 24,772 rows.

## Result: stage-1 gate FAIL

* Anchors 9,071; covered 3,882 (42.8 % >= 30 %); paired anchors 3,882.
* Mean Precision@4: cooc 0.040787, topo 0.040658; paired difference −0.000129,
  95 % CI [−0.000580, +0.000322] — contains zero, the point estimate negative.
* The triangle preference inside matched co-occurrence strength does not select more reliable extra
  positives; no training admission; the downstream stays untested.
