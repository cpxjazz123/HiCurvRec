# Issue #397 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 独立候选 | 本地 GraphCoord 基线逐文件复制 | `TIGER_2018_graphcurv_rq` | PASS |
| 截断 W1 | 1/2 self + top-8 neighbours, distance cap 3, exact LP | 115,364 edges; range [-0.8125, 0.4167] | PASS |
| 小图手算 | path W1=0.5, support/tie/truncation | 4 tests | PASS |
| 目标 | 度桶标准化, 低方差置零, 孤立排除 | 9 isolated, 1 low-variance column | PASS |
| 双头 | coord 0.015 + curvature 0.005, same ramp | smoke `graph=0.003246 curv=0.002070` | PASS |
| 梯度 | target change finite nonzero gradient, real head audit | test + head swap delta 9.74e-5 | PASS |
| Stage2 | collision < 0.4 | 0.017033 | PASS |
| Stage3 | frozen protocol | R@10 0.088729 | PASS |
| 科学结论 | > GraphCoord 0.102939 | 低 0.0142 | NEGATIVE |

H3 refuted for this truncated support/aggregation: curvature supervision did not recover the L2 gap and
underperformed GraphCoord. Result is valid; no tuning, no seed change. R2 170, trace 0 mismatches.
The post-run `checks.py` infrastructure change is recorded and was re-certified with `--allow-binding-drift`.
