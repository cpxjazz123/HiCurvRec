## #305 — result: the low-stratum-only hybrid gives the best N/C but loses S2's P gain (V3_P fails)

| arm | P | N | C | low-stratum repair | broken shared |
|---|---|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 | 8.708 % | 18.45 % |
| S2 curvature (all strata) | **0.156104** | 0.007397 | 0.045757 | 8.880 % | **15.86 %** |
| H hybrid (low only) | 0.152874 | **0.006952** | **0.045354** | **8.908 %** | 18.01 % |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| H vs S1 (primary) | +0.001130 | [−0.001736, +0.004039] | **−0.000440** | [−0.000476, −0.000405] | **−0.002923** |
| H vs S2 | −0.003229 | [−0.005974, −0.000484] | −0.000445 | [−0.000486, −0.000403] | −0.000403 |

**Verdict**: V3_P **FAIL** (CI contains zero), V3_N **PASS** (the best N of the three arms), V3_C
**PASS** (the best C).

**Strata decomposition**: the low stratum alone reproduces S2's low-stratum repair (8.908 % vs
8.880 %) and delivers the best N/C; S2's significant P gain (+0.004360) and its broken-share
reduction (15.86 % vs 18.45 %) — and its N cost (the #304 failure) — all come from the mid/high
strata's curvature choices.

Evidence: `results/research/issue305/{RUN_LOG,VERDICT,TABLES_305}.md/json`, `branch_table305.npz`,
`EVAL_305.json`, `tests/`; tree `TIGER_2018_brH_rq` (SID 025e1181…).
