# Issue #402 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 基线复制 | 本地 GraphCoord 逐文件 | `TIGER_2018_graphrew_rq` | PASS |
| 单读出器 | 保留原 32-d 目标/头 | 无曲率预测头 | PASS |
| 权重 | `1-0.2tanh(c)`, 全局均值归一 | 0.8013–1.2019, mean 1.0, missing 0 | PASS |
| 常量权重 | 与基线语义一致 | test pass | PASS |
| 低曲率梯度 | 高有限梯度 | test pass | PASS |
| 四卡/边界/重载 | 共享权重、有效行、audit | smoke + head metadata | PASS |
| Stage2 | collision < 0.4 | 0.035981 | PASS |
| Stage3 | 冻结协议 | R@10 0.099467 | PASS |
| 科学结论 | > GraphCoord 0.102939 | 低 0.003472 | NEGATIVE |

H2 supported: removing the curvature head recovered 0.088729 → 0.099467 under reweighting.
H3 refuted: the curvature weight map still does not reach GraphCoord. Valid negative result; R2 171,
trace 0 mismatches; no tuning or seed change.
