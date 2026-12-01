# Issue #407 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 坐标权重 | 0.02 | `GRAPH_WEIGHT_MAX=0.02` | PASS |
| ramp | 500→1000 线性到 0.02 | logs 0/0.01/0.02 | PASS |
| role 权重 | 0.005 | logs 0/0.0025/0.005 | PASS |
| 其余机制 | 仅 role head | diff vs baseline + role monitor | PASS |
| Stage2/3 | 冻结协议 | collision 0.036585; R@10 0.099104 | PASS |
| 历史版本 | 保留 #406 | 0.015 run retained | PASS |

Corrected-contract result is R@10 0.0991038269 (R2 183), below GraphCoord 0.1029388019.
