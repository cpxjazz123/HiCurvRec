## #306 — result: the P gain is localized to the high-difficulty stratum; the mid stratum hurts P

| arm | P | N | C | low repair | broken shared |
|---|---|---|---|---|---|
| S1 co-occurrence | 0.151744 | 0.007392 | 0.048277 | 8.708 % | 18.45 % |
| S2 curvature (all) | 0.156104 | 0.007397 | 0.045757 | 8.880 % | 15.86 % |
| H low-only | 0.152874 | 0.006952 | 0.045354 | 8.908 % | 18.01 % |
| **LM low+mid** | 0.146900 | **0.006343** | 0.043741 | 7.316 % | 18.92 % |
| **LH low+high** | **0.158041** | 0.007450 | **0.043237** | **9.841 %** | 16.35 % |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| LM vs H | −0.005974 | [−0.008963, −0.003149] | −0.000609 | [−0.000643, −0.000575] | −0.001613 |
| LH vs H | **+0.005167** | [+0.002341, +0.007832] | +0.000498 | [+0.000462, +0.000534] | −0.002117 |
| LM vs S1 | −0.004844 | [−0.007670, −0.002140] | −0.001049 | [−0.001087, −0.001012] | −0.004535 |
| LH vs S1 | **+0.006297** | [+0.003512, +0.009244] | +0.000058 | [+0.000008, +0.000103] | **−0.005039** |
| LH vs S2 | +0.001938 | [−0.000888, +0.004805] | +0.000053 | [+0.000007, +0.000099] | −0.002520 |

Holm (pre-registered): **LH vs S1 P-up p = 0.0 → rejected**; LM vs S1 p = 1.0 → not rejected.

**Joint requirement FAIL for both arms**: LH passes P (significant) and C (falls) but **N rises**
(+0.000058, CI [+0.000008, +0.000103]); LM fails on P.

**Localization**: the #304 P gain resides in the **high-difficulty stratum** (LH vs H +0.005167,
LH the highest P of all five arms and the lowest C); the **mid stratum** curvature actively hurts P
(LM 0.146900, below S1); the **low stratum** contributes the best N (LM 0.006343) and the best repair
(LH's low-stratum 9.841 %). The N cost tracks the high stratum (LH N 0.007450).

Evidence: `results/research/issue306/{RUN_LOG,VERDICT,TABLES_306a,b,EVAL_306,tests}`; trees
`TIGER_2018_brLM_rq` (SID 470fbf39…) and `TIGER_2018_brLH_rq` (SID ab949411…).
