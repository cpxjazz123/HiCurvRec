# Issue #410 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| 角色从首轮启用 | epoch 1 起 .005 | logs epoch1 role 0.002197 | PASS |
| 坐标 ramp | 500→1000 到 0.02 | 0/0/0.01/0.02 | PASS |
| 逐桶元素掩码 | bucket_sd+valid | mask tests | PASS |
| 空掩码 | 可微零、无 NaN | test pass | PASS |
| 梯度 | encoder+第二码本 | q2 gradient test | PASS |
| 审计 | 同一掩码 | code uses element_mask | PASS |
| 旧结果 | 保持历史 | R2 183 untouched | PASS |

Implementation-only repair; no Stage3 experiment. Four-rank Stage2 completed with role loss active
from the first epoch.

## Correction (Issue #411, appended)

The earlier PASS rows were based on an asynchronous dispatch record plus a transient metrics read.
Corrected evidence is the completion receipt of `stage2_96d311dfc9df41fab80ae8a6fa634b9e`
(`completed`, 4 ranks, global batch 4096, 1004 metric rows, last epoch 1000). No conclusion is
drawn from a missing log or a pre-completion state.
