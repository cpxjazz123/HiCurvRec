## #299 — stage-1 gate FAIL: triangle preference adds nothing once co-occurrence strength is matched

The paired per-anchor study (same anchors, same legal pool, K = 4; the two groups differ only inside
the co-occurrence level):

| quantity | value |
|---|---|
| anchors / covered | 9,071 / 3,882 (**42.8 %** coverage, gate >= 30 % ✓) |
| mean Precision@4, co-occurrence | 0.040787 |
| mean Precision@4, triangle-preferred | 0.040658 |
| **paired difference** | **−0.000129** |
| 95 % CI | **[−0.000580, +0.000322]** |

The interval contains zero (the point estimate slightly negative). #298's aggregate 7.9 % vs 1.4 %
persistence was largely a co-occurrence-strength effect; within matched co-occurrence, degree and
common neighbours, the triangle flag carries no selection value.

**Consequence**: stage-1 gate fails → the offline negative result is recorded; the training and the
downstream are left untested per the issue's rule. Evidence: `results/research/issue299/`
(`RUN_LOG.md`, `STUDY_299.json`, `VERDICT.md`).
