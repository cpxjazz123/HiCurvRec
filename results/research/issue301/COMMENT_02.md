## #301 — result: the hard-negative ordering is a real N mechanism (Holm-rejected) but the P margin fails; recency and coverage are inert

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| A native | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| B co-occurrence | 0.155781 | 0.007080 | 0.043540 | 6,826 |
| C recency | 0.153359 | 0.007247 | 0.043741 | 6,781 |
| D coverage | 0.154368 | 0.007440 | 0.055533 | 6,595 |
| E hard negatives | 0.152349 | 0.006898 | 0.041524 | 6,758 |

| comparison | ΔP | 95 % CI | ΔN | 95 % CI | ΔC |
|---|---|---|---|---|---|
| B vs A | +0.002341 | [−0.000607, +0.005370] | −0.000370 | [−0.000420, −0.000318] | −0.002822 |
| C vs B | −0.002422 | [−0.005331, +0.000323] | +0.000168 | [+0.000122, +0.000213] | +0.000202 |
| D vs B | −0.001413 | [−0.004198, +0.001494] | +0.000361 | [+0.000318, +0.000404] | +0.011994 |
| E vs B | −0.003431 | [−0.006297, −0.000727] | −0.000182 | [−0.000233, −0.000135] | −0.002016 |

**Holm (family α=0.05)**: E vs B N-down **p = 0.000 rejected**; D vs B P-up p = 0.828; C vs B P-up
p = 0.958 (not rejected).

* **C (recency)**: FAIL — no P gain, N up.
* **D (coverage)**: FAIL — no P gain, C up +0.012.
* **E (hard negatives)**: the N objective passes (the only Holm-rejected test; C also −0.002), but
  its P falls by −0.003431 (CI lower −0.0063) beyond the frozen −0.002 margin → the combined E
  test fails: a genuine P/N trade-off.
* **B vs A** now also shows significant N (−0.000370, CI entirely below zero) and C (−0.002822)
  improvements — the only multi-metric (non-P) gain in this series.

Evidence: `results/research/issue301/{RUN_LOG,VERDICT,TABLES_301}.md/json`,
`branch_table301.npz`, `EVAL_301.json`, `tests/`; trees `TIGER_2018_br{C,D,E}_rq`.
