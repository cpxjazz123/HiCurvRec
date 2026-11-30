## #333 — result: the weighted advantage does not survive the second random table

Only the random table's seed changed (20261131 vs #332's 20261130); the 880/925 matched positions,
eligibility, strata quotas, anchors and negatives are frozen. The new table differs from the old in
562/39,540 slots.

| seed | weighted | old random | **new random** | weighted vs new random Δ | 95 % CI | p |
|---|---|---|---|---|---|---|
| 42 | 0.089496 | 0.080292 | **0.086025** | +0.003472 | [+0.000484, +0.006741] | 0.014 |
| 43 | 0.077507 | 0.100719 | **0.088406** | **−0.010899** | **[−0.013887, −0.007912]** | 1.0 |

**The pre-registered primary (seed 43: the weighted's advantage over the new random table, 95 % CI
lower > 0) FAILS.** The weighted-vs-random direction still flips across seeds (+0.0035 at seed 42,
−0.0109 at seed 43): no robust curvature-specific benefit (consistent with #332).

Random-table variance: old vs new random **+0.005732** [+0.002704, +0.008639] (seed 42) and
**−0.012312** [−0.015260, −0.009123] (seed 43) — the table's seed contributes up to 0.012 to recall;
#332's seed-43 0.100719 was partly table-specific (the second table 0.0884, still above the
weighted). The correct L1-in-beam tracks the recall ranking in every arm (seed 43: new random
0.2471, weighted 0.2196, old random 0.2775). R2: r2:genrec/130-131/, traces mismatches 0.
Evidence: `results/research/issue333/`.
