## #302 — result: the curvature order repairs more missed edges (incl. independent validation edges) but the SID-level acceptance fails

The branch over the missed-positive pool (the training-graph positive edges whose endpoints' L1
prefixes differ under the frozen B SID). Both arms share the pool, K = 4, the extra negatives item by
item, the coefficient/init/seed/data order; only the extra-positive order differs.

| arm | P | N | C |
|---|---|---|---|
| M1 co-occurrence | 0.154327 | 0.007420 | 0.050191 |
| M2 curvature | 0.152793 | 0.007170 | 0.054626 |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| M2 vs M1 | −0.001534 | [−0.004481, +0.001574] | −0.000250 | [−0.000296, −0.000206] | +0.004435 |

**Missed-retention repair rate** (diagnostic): M1 2.955 % / 2.716 % (train 112,314 edges /
validation 20,913 edges); **M2 3.316 % / 3.170 %** — the curvature order repairs ~12 %/17 % more of
the frozen-B missed edges, on the independent validation edges as well.

**S3 FAIL**: no population-level ΔP (CI contains zero) and C rises (+0.0044); the N objective passes.

**Interpretation**: the first measurable positive curvature effect in the series — at the *edge
repair* level — does not convert into a better SID partition. The curvature is informative about
which specific missed positives deserve repair, not about the partition-level sharing metrics.

Evidence: `results/research/issue302/{RUN_LOG,VERDICT,TABLES_302}.md/json`, `branch_table302.npz`,
`EVAL_302.json`, `tests/`; trees `TIGER_2018_brM1_rq` / `TIGER_2018_brM2_rq`.
