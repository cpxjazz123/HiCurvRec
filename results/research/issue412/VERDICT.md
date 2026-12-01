# Issue #412 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 前向 | 等于选中 q2 硬码 | equality test | PASS |
| encoder 梯度 | 仅角色 backward 非零 | test pass | PASS |
| 选中第二码字 | 有限非零 | test pass | PASS |
| 未选/第一/第三码本 | 无直接角色梯度 | test pass | PASS |
| 掩码 | 元素不贡献 | mask tests | PASS |
| 权重 | coord .02 ramp; role .005 首轮 | source + smoke | PASS |
| 重载 | 目标/配置/指纹 | role_head metadata + receipt | PASS |
| 旧结果 | R2 183 保留 | untouched | PASS |

Implementation-only repair; no Stage3 claim.
