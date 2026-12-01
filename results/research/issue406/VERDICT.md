# Issue #406 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 基线复制 | 本地 GraphCoord 逐文件 | `TIGER_2018_graphrole5_rq` | PASS |
| 五维目标 | 列序/训练图/hash | 77d4e78f/f649f18f, 5 cols | PASS |
| q2 读出 | 只读第二层硬量化残差 | role head input `q2` | PASS |
| 权重 | role 0.005 + coord 0.015 | same ramp, saved metadata | PASS |
| 真实梯度 | q2 路径有限非零 | tests + Stage2 training | PASS |
| 重载 | 目标/配置/指纹 | role_head.pth/json + digest | PASS |
| Stage2 | 4-card, 4096, seed 42 | collision 0.039508 | PASS |
| Stage3 | frozen protocol | R@10 0.1027773292 | PASS |
| 科学结论 | > GraphCoord 0.1029388019 | 低 0.0001615 | NEGATIVE |

q2 role supervision is close but does not improve over GraphCoord. R2 182, trace 0 mismatches.
