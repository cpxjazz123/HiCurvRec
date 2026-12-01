# Issue #404 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 归一分母 | 只用冻结训练目标集合 | 9892 rows | PASS |
| 缺曲率训练行 | 原始权重 1 纳入均值 | missing_curvature_train=0; unit-weight test | PASS |
| 非训练行 | 改变不影响权重 | invariance test | PASS |
| 训练均值 | 1 | 1.0000000000000002 | PASS |
| 指纹 | 目标集合+分母 | count/sha256/normalizer in stats | PASS |
| 四卡共享 | 同一常量 | computed before DDP from frozen artifacts | PASS |
| 历史版本 | 保留 R2 171 | no overwrite/retrain | PASS |

Normalizer matches the issue's independently computed 0.9984176438706885 exactly. The previous
formal result remains valid as the historical uniform-mask version; no Stage3 rerun is claimed.
