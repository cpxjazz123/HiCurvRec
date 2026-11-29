## #304 — result: the first significant positive P from the curvature signal (+0.004360, CI [+0.001494, +0.007226]) — but N fails by 4.4e-6

The difficulty-stratified comparison (the frozen L1 soft assignments from the B checkpoint; T =
0.00553899; tercile cuts 0.8635 / 0.9780; the pool and budget shared; only the in-stratum order
differs; the signal changes 23,192/31,072 slots).

| arm | P | N | C |
|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 |
| **S2 curvature-in-strata** | **0.156104** | 0.007397 | **0.045757** |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| S2 vs S1 | **+0.004360** | **[+0.001494, +0.007226]** | +0.0000044 | [−0.0000386, +0.0000509] | **−0.002520** |

**Difficulty strata** (the independent validation positives): low 8.880 % vs 8.708 % (S2 vs S1); mid
~0.0 %; high 0 % — the repair is concentrated in the low-difficulty stratum. The originally L1-shared
positives broken apart: **15.86 % vs 18.45 %** (S2 preserves 100 more shared edges).

**Acceptance**: U3_P **PASS** (the first statistically significant P gain from the curvature signal
in the entire series), U3_C **PASS**, U3_N **FAIL** — the point estimate rises by 4.4e-6 (the CI
straddles zero). The combined criterion therefore fails by the thinnest possible margin, while the
primary P test passes and C improves.

**Interpretation**: separating model difficulty from the sampling signal (CONGREGATE's idea) is what
unlocks the curvature signal: within the frozen difficulty strata it produces a significant P gain
and 100 fewer broken L1 positives; the N cost is practically zero.

Evidence: `results/research/issue304/{RUN_LOG,VERDICT,TABLES_304}.md/json`, `branch_table304.npz`,
`EVAL_304.json`, `tests/`; trees `TIGER_2018_brS1_rq` / `TIGER_2018_brS2_rq`.
