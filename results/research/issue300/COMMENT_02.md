## #300 — result: the triangle branch adds nothing over the co-occurrence branch (Q3 fail)

The additional independent branch (own sampler stream/denominator; K = 4 extra positives + 4 shared
negatives per anchor; coefficient 0.0011375 from the gradient budget; 3,543 of 9,885 anchors
covered). Three 1000-epoch arms; the off switch and the encoder-only gradient verified.

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| co-occurrence branch | 0.155781 | 0.007080 | 0.043540 | 6,826 |
| triangle branch | 0.156184 | 0.007436 | 0.049184 | 6,652 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| **triangle vs cooc (primary)** | **+0.000404** | [−0.002341, +0.003029] | +0.000356 | **+0.005644** |
| cooc vs native | +0.002341 | [−0.000607, +0.005370] | −0.000370 | −0.002822 |
| triangle vs native | +0.002745 | [−0.000323, +0.005572] | −0.000014 | +0.002822 |

**Q3 FAIL**: the triangle preference is indistinguishable from the co-occurrence rule (CI contains
zero) and raises C (+0.0056). The whole branch shows a small positive but insignificant P trend
(+0.0023 to +0.0027); the cooc arm is the only configuration in this series that moves P, N and C all
favourably (not significantly). Combined with #299, the triangle-closure selection carries no
reliable value.

Evidence: `results/research/issue300/{RUN_LOG,VERDICT}.md`, `CALIBRATION_300.json`,
`branch_table.npz`, `EVAL_300.json`, `tests/`; trees `TIGER_2018_brco_rq`/`TIGER_2018_brtri_rq`.
