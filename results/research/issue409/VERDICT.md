# Issue #409 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| q2 前向 | 等于第二层硬码 | `hard_q2 + zero-forward aux` | PASS |
| encoder 梯度 | 仅角色 loss backward 有限非零 | test pass | PASS |
| 第二层码本 | 角色梯度有限非零 | test pass | PASS |
| 第一/第三码本 | 无直接角色梯度 | `grad is None` | PASS |
| 零方差列 | 不贡献 loss/gradient | masked-column test | PASS |
| 权重 | coord 0.02 ramp; role 0.005 常数 | source + smoke | PASS |
| 公共输出 | 量化/Sinkhorn/SID 不变 | forward unchanged, smoke export | PASS |
| 旧结果 | R2 182/183 不作修复验收 | historical only | PASS |
