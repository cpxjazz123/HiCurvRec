## #292 — result: near-tie L1 curvature resolution is negative and indistinguishable from a shuffled control

**Setup**: the frozen `TIGER_2018_beh_rq` checkpoint re-export (no training). Off switch reproduces
the frozen SID **bitwise**. tau = the 20th percentile of the training gap distribution = 0.00136257;
**1,985 eligible** items; the curvature rule changed **178**, the within-cell shuffled control 189,
the co-occurrence control 0 (it never prefers the alternative code).

**Evaluation** (2018 population, 24,772 rows, paired bootstrap 2,000):

| arm | P | N | C |
|---|---|---|---|
| native | **0.153439** | 0.007450 | 0.046362 |
| candidate (curvature) | 0.152026 | 0.007436 | 0.045757 |
| co-occurrence control | 0.153439 | 0.007450 | 0.046362 |
| shuffled curvature control | 0.152067 | 0.007457 | 0.045858 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.001413** | [−0.002706, −0.000040] | −0.000014 | −0.000605 |
| candidate vs shuffled | −0.000040 | [−0.001494, +0.001373] | −0.000021 | −0.000101 |

**K6 (primary) FAIL** — P significantly decreases. **K7 FAIL** — the curvature rule is statistically
indistinguishable from the shuffled control; the co-occurrence control never moves a code.

**Conclusion**: the BFS curvature signal (AUC 0.696 on persistence) is not actionable at the near-tie
L1 selection — its effect equals a random within-cell reshuffle. With #178 (contrast distance), #291
(positive weights), #293 (Sinkhorn cost) and this issue, the curvature signal has now been tested in
every lawful placement under the 2018 contract and never improves the measured objective; the
behaviour baseline (R@10 0.1036) remains the frontier.

Evidence: `results/research/issue292/{RUN_LOG,VERDICT}.md`, `EXPORT_292.json`, `EVAL_292.json`,
`sid_{native,candidate,cooc,shuffled}.json`, `rexport.py`, `eval292.py`.
