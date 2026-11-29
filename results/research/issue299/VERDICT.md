# Issue #299 — VERDICT (stage-1 gate failed; the training admission is not taken)

## What was tested

Stage 1 asked the selection question #298 left open: *given the same anchor, the same legal pool and
the same per-anchor budget K = 4, do closed triangles pick more reliable extra positives than the raw
co-occurrence order once the co-occurrence strength is matched?* Both groups use the same pool and
differ only inside the co-occurrence level: the co-occurrence order = (count desc, degree closeness,
CN closeness); the topology order = (count desc, triangle flag desc, degree closeness, CN closeness).
The per-anchor precision = the share of the selected pairs that reappear in the anchor's independent
late window. The gate (frozen): the paired mean difference with the bootstrap 95 % CI lower bound > 0
and coverage >= 30 %.

## Results (`STUDY_299.json`)

| quantity | value |
|---|---|
| anchors / covered | 9,071 / 3,882 (**42.8 %** coverage, >= 30 % ✓) |
| paired anchors | 3,882 |
| mean Precision@4, co-occurrence | 0.040787 |
| mean Precision@4, triangle-preferred | 0.040658 |
| **paired difference (topo − cooc)** | **−0.000129** |
| 95 % bootstrap CI | **[−0.000580, +0.000322]** |

The paired interval contains zero (the point estimate is slightly negative): within matched
co-occurrence strength, preferring closed triangles does **not** select more reliable extra
positives. The gate fails.

## Interpretation

#298's aggregate role persistence (triangle 7.91 % vs chain 1.44 %) was largely a *co-occurrence
strength* effect: once the candidates are matched on the pair's co-occurrence count, the degree and
the common neighbours, the triangle flag carries no selection value. The structure signal that
survives in the aggregate does not transfer to the per-anchor choice that the branch would consume.

## Consequences

* **Specification report**: the two-stage design is complete; the stage-1 statistic is the paired
  per-anchor precision, not the aggregate persistence (#298's statistic is not reused, per the
  issue).
* **Activation report**: not run — no training admission.
* **Downstream report**: not tested (the branch's P/N/C is not produced; the native baseline remains
  the reference).
* **Uncertainty**: K = 4 and the pool/matching definitions are the pre-registered ones; a different K
  or a different matching granularity could change the result, and the greedy triangle-first order
  inside the co-occurrence level is one of several legal instantiations. The measured effect here is
  indistinguishable from zero at the pre-registered design.

## Status

Stage-1 gate **FAIL** → offline negative result recorded; the training and the downstream are left
untested (issue's own rule). Closed accordingly.
