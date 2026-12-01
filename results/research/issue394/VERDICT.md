# Issue #394 verdict

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 独立候选 | 本地 GraphCoord 基线逐文件复制 | `TIGER_2018_graphhyp_rq`,trainer `26704766b7...` | RUN_LOG.md | PASS |
| 固定 -1 Poincare 读出 | 替换欧氏坐标损失 | `graphcoord.py` scale/expmap/distance/Huber | `graphcoord.py` | PASS |
| 目标/权重/公开路径不变 | 目标、掩码、0.02 上限、Sinkhorn/SID | 未改 | RUN_LOG diff | PASS |
| 数学已知值 | 映射、距离、零/重合/边界 | 8 tests | `tests/test_hyperbolic.py` | PASS |
| 梯度与重载 | 真实 head/quantized 梯度、state reload | tests 37 passed | 同上 | PASS |
| 半径截断记录 | target/prediction fraction | 0.003833 / 0.0 | `graphcoord_head.json` | PASS |
| Stage2 碰撞 | < 0.4 | 0.033461 | metrics json | PASS |
| Stage3 | 冻结协议 | R@10 0.102535 | R2 169,trace 0 mismatch | PASS |
| 科学结论 | 与 GraphCoord 比较 | 低 0.000404,高于 role 0.091716 | 同上 | NEGATIVE |

根因 H4 被否定:固定曲率/尺度的 Poincare 读出没有超过 GraphCoord;它恢复了角色读出损失的大部分,
说明表示几何有影响但不足以解释全部差距。Stage3 结果有效,不调参、不换种子。
