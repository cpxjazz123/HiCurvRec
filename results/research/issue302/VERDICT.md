# Issue #302 — VERDICT

## Mechanism

The #300 independent co-occurrence branch over the **missed-positive pool**: the training-graph
positive edges whose endpoints' L1 prefixes differ under the frozen B SID (5d232671…). Two arms
share the pool, the anchors, the per-anchor budget K = 4, the extra negatives item by item, the #300
branch coefficient/init/seed/data order; the only difference is the extra-positive order: M1 the
co-occurrence count; M2 the conditional BFS curvature percentile inside the matched
co-occurrence/degree/CN stratum (HIGHER; the #290/#291 direction). Pool: 7,768 covered anchors of
9,885; 33,808 candidates without a curvature percentile fall back to the co-occurrence order.

## Results

| arm | P | N | C |
|---|---|---|---|
| M1 co-occurrence | 0.154327 | 0.007420 | 0.050191 |
| M2 curvature | 0.152793 | 0.007170 | 0.054626 |

| comparison (M2 vs M1) | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| | −0.001534 | [−0.004481, +0.001574] | −0.000250 | [−0.000296, −0.000206] | +0.004435 |

**Missed-retention repair rate** (the frozen-B missed edges; diagnostic only):

| arm | training edges (112,314) | independent validation edges (20,913) |
|---|---|---|
| M1 | 2.955 % | 2.716 % |
| M2 | **3.316 %** | **3.170 %** |

## Verdict

* **S1/S2**: PASS — the table integrity (7,768 covered; the shared negatives; K) and the branch's
  real path (finite loss; the encoder-only gradient) verified.
* **S3 downstream**: **FAIL** on the acceptance: ΔP = −0.001534 with the CI containing zero (no P
  gain) and **C rises by +0.004435** (the N objective passes: −0.000250, CI entirely negative).

## Knowledge increment

**The first measurable positive curvature effect in the series**: on the frozen-B missed-retention
subset the curvature-ordered selection repairs **more** missing edges than the co-occurrence order —
+0.36 pp on the training edges and **+0.45 pp on the independent validation edges** (a ~12 %/17 %
relative improvement). But the edge-level repair does not translate into the population-level P
(which is dominated by the L1 partition) and it costs the collision rate (+0.0044). The curvature
signal *can* identify which missed positives are worth additional training — at the edge level, on
independent validation edges — yet the auxiliary branch's training does not convert that into a
better SID partition. This refines the series' conclusion: the curvature is informative about
*specific edge repair*, not about the partition-level sharing metrics.

## Status

S3 FAIL (P/C; N passes). Closed as a **negative result for the acceptance** with the positive
edge-level repair diagnostic recorded.
